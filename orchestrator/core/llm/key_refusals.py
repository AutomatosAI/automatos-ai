"""A call refused for the workspace's own key is checked once more, then the key's state is written
(PRD-287 R4). The twin of ``core.llm.model_refusals``, which remembers a model the provider refused.

``LLMManager`` hands every failed call here (``note_failed_call``). Something is done only when all of
these hold:

* the call ran on a workspace's own key (``is_byok`` on the manager, with its workspace);
* the provider refused the key itself: the SDK's typed error carries HTTP 401 or 403
  (``key_check.refusal_status``), on the error or on the one it was raised from. No message text is
  read, so a provider whose SDK carries no ``status_code`` (Google's, Bedrock's) is never noted here.

Then, best effort and never raised into the call that failed, on a thread of its own (the check is a
network call, so it neither runs on the event loop nor holds a best-effort writer thread), in its own
session: the row the call used (``key_resolver.own_key_row``, scoped to that workspace, never read under
an install model lock) is checked once more with the check Test runs (``key_check.validate_provider_key``).
Only a second refusal of the key writes ``refused``; a check that passes writes ``works``; anything else
writes nothing, so one odd error never marks a working key; so does a check that has not answered within
``KEY_CHECK_DEADLINE_SECONDS`` (the daily check shares this). A key already ``refused`` is not checked
again, and one workspace's key for one provider is checked by one thread at a time. The update names the
row and its workspace, so no other workspace's row is ever touched.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, Optional, Set, Tuple

from sqlalchemy import text

from core.llm import key_check

logger = logging.getLogger(__name__)

RECHECK_THREADS = 2
# A check nobody watches (the daily check, the second check after a refused call) has this long to answer,
# whatever its provider's client allows; past it, it could not run and nothing is written.
KEY_CHECK_DEADLINE_SECONDS = 60.0
# The threads those checks run on: one more than the callers that can wait at once (the daily check and
# RECHECK_THREADS), so one check left running past its deadline does not hold the next one up.
DEADLINE_THREADS = RECHECK_THREADS + 2

_lock = threading.Lock()
_in_flight: Set[Tuple[str, str]] = set()
_executor: Optional[ThreadPoolExecutor] = None
_deadline_executor: Optional[ThreadPoolExecutor] = None

_WRITE_STATE = text(
    "UPDATE user_api_keys SET check_status = :check_status, checked_at = :checked_at, "
    "check_message = :check_message WHERE id = :id AND workspace_id = CAST(:workspace_id AS uuid)"
)


def _call_key(manager: Any, exc: BaseException) -> Optional[Tuple[str, str]]:
    """(workspace, provider) when ``exc`` refused the key of the workspace whose own key the call ran on.
    The provider is named as a key is saved under it: the registry's slug (``bedrock``), not the call's
    ``LLMProvider`` value (``aws_bedrock``)."""
    from core.llm.providers import normalize_slug

    ctx = getattr(manager, "_tracking_ctx", None) or {}
    if not ctx.get("is_byok") or not ctx.get("workspace_id") or key_check.refusal_status(exc) is None:
        return None
    provider = getattr(getattr(getattr(manager, "config", None), "provider", None), "value", None)
    return (str(ctx["workspace_id"]), normalize_slug(provider) or str(provider)) if provider else None


def note_failed_call(manager: Any, exc: BaseException) -> None:
    """``manager``'s call failed with ``exc``: when it refused the workspace's own key, check that key once
    more on a thread of its own. Returns at once and never raises."""
    try:
        found = _call_key(manager, exc)
        if found is not None:
            _submit(*found)
    except Exception:  # noqa: BLE001 — never mask the call's own failure
        logger.exception("[key-refusal] a refused key could not be handed to its second check")


def _submit(workspace_id: str, provider: str) -> Optional[Future]:
    """Hand the second check to the recheck threads, unless one for this key is already running."""
    global _executor
    with _lock:
        if (workspace_id, provider) in _in_flight:
            return None
        _in_flight.add((workspace_id, provider))
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=RECHECK_THREADS, thread_name_prefix="key-recheck")
        return _executor.submit(_guarded_recheck, workspace_id, provider)


def _guarded_recheck(workspace_id: str, provider: str) -> Optional[str]:
    try:
        return recheck_key(workspace_id, provider)
    except Exception:  # noqa: BLE001 — best effort: logged, never raised into anyone's call
        logger.exception("[key-refusal] the second check of a workspace's %s key failed", provider)
        return None
    finally:
        with _lock:
            _in_flight.discard((workspace_id, provider))


def recheck_key(workspace_id: str, provider: str) -> Optional[str]:
    """Check the key the workspace's calls on ``provider`` use once more, and write what the check
    proves: ``refused`` only when the provider refused the key again. Returns the state written, or None."""
    from core.database.database import SessionLocal
    from core.llm.key_resolver import own_key_row
    from core.models.model_catalog_columns import KEY_REFUSED

    db = SessionLocal()
    try:
        row = own_key_row(db, provider, workspace_id)
        if row is None or row.check_status == KEY_REFUSED:
            return None
        state = check_and_record(db, row)
        if state is not None:
            logger.warning("[key-refusal] a workspace's %s key was checked again after a refused call: %s",
                           provider, state)
        return state
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def check_and_record(db: Any, row: Any) -> Optional[str]:
    """Check the saved key ``row`` once, as Test does, and write what a check nobody watches may prove
    (``key_state.state_after_a_background_check``), committed. Returns the state written, or None.
    Shared with the daily check (``core.llm.key_daily_check``); the update names the row and its workspace.
    A check that has not answered within ``KEY_CHECK_DEADLINE_SECONDS`` could not run: nothing is written.

    A refusal is first written only over ``works`` (``model_notice.claim_refusal``): when that statement
    changed the row, this check made the change, and the owners are told once it is committed (PRD-287
    US-406). Otherwise the state is written as before, and nobody is told again."""
    from core.credentials.encryption import get_encryption_service
    from core.llm import key_state  # at call time: it reads the model columns, which the manager must not import
    from core.llm import model_notice
    from core.models.model_catalog_columns import KEY_REFUSED

    workspace_id = str(row.workspace_id)
    raw_key = get_encryption_service().decrypt(row.encrypted_key)
    validation = _check_within_deadline(
        workspace_id, row.provider, raw_key, row.base_url, row.provider_workspace_id)
    state = None if validation is None else key_state.state_after_a_background_check(validation)
    if state is None:
        return None
    values = {**key_state.state_values(state, validation, raw_key), "id": row.id, "workspace_id": workspace_id}
    changed = state == KEY_REFUSED and model_notice.claim_refusal(db, values)
    if not changed:
        db.execute(_WRITE_STATE, values)
    db.commit()
    if changed:
        model_notice.tell_key_refused(db, row.id, workspace_id)
    return state


def _check_within_deadline(workspace_id: str, provider: str, raw_key: str, base_url: Optional[str],
                           provider_workspace_id: Optional[str]) -> Optional[Any]:
    """The key check, on a thread of the deadline pool, or None when it has not answered within
    ``KEY_CHECK_DEADLINE_SECONDS``. A check still waiting for a thread is cancelled; one already running
    is left to end on its client's own timeout, and its answer is dropped."""
    future = _deadline_pool().submit(_check, workspace_id, provider, raw_key, base_url, provider_workspace_id)
    try:
        return future.result(timeout=KEY_CHECK_DEADLINE_SECONDS)
    except FutureTimeout:
        future.cancel()
        logger.warning("[key-refusal] the check of a workspace's %s key did not answer within %ss: nothing "
                       "was written", provider, KEY_CHECK_DEADLINE_SECONDS)
        return None


def _check(workspace_id: str, provider: str, raw_key: str, base_url: Optional[str],
           provider_workspace_id: Optional[str]) -> Any:
    from core.llm.own_server_limits import checks_for

    with checks_for(workspace_id):  # a check of a saved address counts against this workspace's calls
        return asyncio.run(key_check.validate_provider_key(
            provider, raw_key, base_url, workspace_id=provider_workspace_id))


def _deadline_pool() -> ThreadPoolExecutor:
    global _deadline_executor
    with _lock:
        if _deadline_executor is None:
            _deadline_executor = ThreadPoolExecutor(max_workers=DEADLINE_THREADS, thread_name_prefix="key-check")
        return _deadline_executor


__all__ = ["DEADLINE_THREADS", "KEY_CHECK_DEADLINE_SECONDS", "RECHECK_THREADS", "check_and_record",
           "note_failed_call", "recheck_key"]
