"""PRD-299 US-202 (section 5.5): a server key's call that waits for a person, from its answer to its run.

- **The answer.** On a key's turn, an action that asks for confirmation, or one on ``WAITS_FOR_A_PERSON``,
  never runs on the call: the executor's gate raises its approval (``modules.tools.execution.key_asks``) and
  the route answers "waiting on a person", naming the approval (``waiting_on_a_person``). The answer is not
  an error, and carries none of the card's internals: no card data, no grant token, no parameters.
- **The run.** A person decides in Studio, as today (``api/approval_grants.py``). When they grant a key's
  approval, its resume (``runs_for_its_key``, around ``_resume_tool_call``) reads the install and the key's
  row as they stand now: with the MCP route switched off (``MCP_SERVER_ENABLED``), or for a key that is
  gone, revoked, expired or inactive, that no longer holds ``mcp:connect``, or whose scopes no longer open
  the action, nothing runs, and the approval's outcome says why. Otherwise the call runs on the key's turn
  (``runner.resume_for_key``), where the executor's gate consumes the yes under the key's own card, once.
  A call that did not succeed keeps none of its work, as on the key's own call (``_kept``): the session is
  rolled back before the outcome is recorded. The outcome lands on ``details.executed_result``, as every
  resumed call's does. A denied, revoked or expired approval runs nothing: those routes never resume a
  call.
- **No tool decides.** A key reads its approvals with ``list_approvals`` and ``get_approval``
  (``approval_reads``) and nothing else: granting, denying, answering and revoking stay a person's.
"""
from __future__ import annotations

import functools
import logging
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, NamedTuple, Optional

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

PENDING = "pending"
EXECUTED_RESULT = "executed_result"
WAITING = (
    "A person must approve this in Studio before it runs, so nothing has run yet; "
    "get_approval with this approval_id reads its outcome."
)
NOT_RAISED = "This action needs a person's approval, and the approval could not be raised. Try again later."
ROUTE_OFF = "Nothing ran: this install's MCP route is switched off."
KEY_GONE = "Nothing ran: the server key that asked for this no longer exists."
KEY_OFF = "Nothing ran: the server key that asked for this was revoked, has expired or is switched off."
NO_CONNECT = "Nothing ran: the server key that asked for this no longer holds mcp:connect."
NOT_OPENED = "Nothing ran: the scopes of the server key that asked for this no longer open {action}."
NOT_GRANTED = "Nothing ran: this approval is not granted."
DID_NOT_RUN = "Nothing ran: the action could not be started."


class StandingKey(NamedTuple):
    """A key as its row stands now: the caller its call runs as, or why nothing runs."""

    caller: Optional[Any]
    refusal: Optional[str]


def waiting_on_a_person(result: Any, action: str) -> Any:
    """The route's answer for ``result``: the executor's ask, as waiting on a person and naming its
    approval; an ask whose approval could not be raised, as a plain failure; anything else unchanged."""
    if not (isinstance(result, dict) and result.get("requires_confirmation") is True):
        return result
    approval_id = result.get("grant_id")
    if not isinstance(approval_id, int) or isinstance(approval_id, bool):
        logger.warning("[mcp-server] %s raised an ask with no approval; answered as not raised", action)
        return {"success": False, "error": NOT_RAISED, "tool": action}
    return {"success": True, "waiting_on_a_person": True, "approval_id": approval_id, "status": PENDING,
            "action": action, "message": WAITING}


def runs_for_its_key(resume: Callable[..., Awaitable[None]]) -> Callable[..., Awaitable[None]]:
    """Wrap ``api.approval_grants._resume_tool_call``: a key's approval resumes on the key's turn
    (``resume_the_keys_call``); any other runs as it did."""
    from modules.tools.execution.key_asks import asking_key_of

    @functools.wraps(resume)
    async def wrapped(db: Any, grant: Any) -> None:
        principal = asking_key_of(grant)
        if principal is None:
            return await resume(db, grant)
        return await resume_the_keys_call(db, grant, principal)
    return wrapped


async def resume_the_keys_call(db: Any, grant: Any, principal: str) -> None:
    """Run the granted call a key asked for, as that key as it stands now, and record the outcome on the
    grant (``details.executed_result``). A grant that no longer authorises runs nothing and keeps any
    outcome it already has."""
    from core.services.approval_grants import is_authorising
    from services.click_results import executed_summary, failed_summary

    details = dict(grant.details) if isinstance(grant.details, dict) else {}
    if not is_authorising(grant):
        if EXECUTED_RESULT not in details:
            grant.details = {**details, EXECUTED_RESULT: failed_summary(NOT_GRANTED)}
        return
    action = str(details.get("action") or grant.tool_name or "")
    params = details.get("params") if isinstance(details.get("params"), dict) else {}
    standing = await run_in_threadpool(key_as_it_stands, db, grant.workspace_id, principal, action)
    if standing.refusal is not None:
        logger.info("[mcp-server] approval %s of %s ran nothing: %s", grant.id, principal, standing.refusal)
        grant.details = {**details, EXECUTED_RESULT: failed_summary(standing.refusal)}
        return
    from services.mcp_server.runner import resume_for_key

    try:
        result = await resume_for_key(db, int(grant.id), standing.caller, action, params)
        summary = executed_summary(await _kept(db, result))
    except Exception:  # noqa: BLE001 — logged; the approval records that nothing ran
        logger.exception("[mcp-server] the resume of approval %s for %s failed", grant.id, principal)
        await run_in_threadpool(db.rollback)
        summary = failed_summary(DID_NOT_RUN)
    grant.details = {**details, EXECUTED_RESULT: summary}


async def _kept(db: Any, result: Any) -> Any:
    """``result``, with the session rolled back first when the call did not succeed: the approval route
    commits its session after the resume, and a call that failed part-way keeps none of what it wrote, as
    on the key's own call (``runner._keeps_its_work``). The person's yes was committed before the resume."""
    if not (isinstance(result, dict) and result.get("success") is True):
        await run_in_threadpool(db.rollback)
    return result


def key_as_it_stands(db: Any, workspace_id: Any, principal: str, action: str) -> StandingKey:
    """The key that asked, read fresh from its row in ``workspace_id``: the caller its granted call runs as,
    or why nothing runs (the route's own switch, the checks the route's gate makes of a key, then
    ``mcp:connect``, then the action)."""
    from config import config
    from core.auth.scopes import MCP_CONNECT
    from core.models.sdk_api_keys import SdkApiKey
    from core.security.server_key_scopes import server_key_may_call
    from modules.tools.execution.key_asks import key_id_of
    from services.mcp_server.caller import KeyCaller

    if not config.MCP_SERVER_ENABLED:
        return StandingKey(None, ROUTE_OFF)
    key_id = key_id_of(principal)
    row = None if key_id is None else (
        db.query(SdkApiKey).filter(SdkApiKey.id == key_id, SdkApiKey.workspace_id == workspace_id).first())
    if row is None or not _a_server_key(row):
        return StandingKey(None, KEY_GONE)
    if not _usable(db, row):
        return StandingKey(None, KEY_OFF)
    scopes = tuple(scope for scope in (row.permissions or ()) if isinstance(scope, str))
    if MCP_CONNECT not in scopes:
        return StandingKey(None, NO_CONNECT)
    if not server_key_may_call(action, scopes):
        return StandingKey(None, NOT_OPENED.format(action=action or "the action"))
    return StandingKey(KeyCaller(workspace_id=row.workspace_id, scopes=scopes, principal=principal), None)


def _a_server_key(row: Any) -> bool:
    from core.services.api_key_service import PUBLIC_KEY_TYPE

    return row.key_type != PUBLIC_KEY_TYPE


def _usable(db: Any, row: Any) -> bool:
    """Whether the key would pass the route's gate now: active, not expired, in a workspace not closed
    (``ApiKeyService.validate_api_key``'s checks)."""
    from core.services.api_key_service import _workspace_open

    expires = row.expires_at
    if expires is not None and expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    lapsed = expires is not None and expires < datetime.now(timezone.utc)
    return bool(row.is_active) and not lapsed and _workspace_open(db, row.workspace_id)


__all__ = ["NOT_RAISED", "WAITING", "StandingKey", "key_as_it_stands", "resume_the_keys_call", "runs_for_its_key",
           "waiting_on_a_person"]
