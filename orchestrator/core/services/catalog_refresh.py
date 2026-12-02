"""A provider's model list refreshes itself (PRD-287 R3 and R9, US-103).

Two callers run the catalogue syncs (``core.services.provider_catalog_sync``) without a person pressing
Sync:

* **A Save that passes.** ``POST /api/keys`` hands a key that passed its check here
  (``refresh_after_save``). A provider with a list to refresh (``SYNCABLE_PROVIDERS``) is refreshed on a
  thread of its own, in its own session, so the Save never waits for it and never fails because of it.
  The refresh reads the list the way that provider's Sync does: Anthropic's, OpenAI's, Google's,
  DeepSeek's and xAI's with the key the workspace's calls use (its own, just saved), so it retires nothing
  (R9); OpenRouter's and NVIDIA's public lists; Bedrock's own list with the install's own AWS
  credentials, never the workspace's key (skipped where the install has none it may use).
  One refresh per provider runs at a time, and a Save starts one only when that provider's last completed
  sync is older than ``SAVE_REFRESH_INTERVAL``: the time is read from the sync's own record in the
  database (``ProviderCatalogSync.last_synced``, as ``GET /api/marketplace/llm/sync/status`` reads it), so
  it holds across processes, and it is read on the refresh's thread, so the Save never waits for it. A
  person who saves a key again and again cannot keep a provider's full fetch running.
* **The daily job** (``services.model_catalog_scheduler``), which refreshes every syncable provider
  the install can call (``refresh_install_catalogs``): one the install has a key for of its own, or for
  Bedrock the pod's own role, never a workspace's. It, and a system admin's Sync button, are never held
  to ``SAVE_REFRESH_INTERVAL``.

A sync that fails is recorded as a failed job by the sync itself, and logged here; it is never raised
into a Save. An unreachable, failing or empty answer changes no model's state (the syncs' own guards).
"""
from __future__ import annotations

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional, Set

logger = logging.getLogger(__name__)

REFRESH_THREADS = 1
SKIPPED = "skipped"
FAILED = "failed"
# A Save's refresh did not run: the provider's list was refreshed less than SAVE_REFRESH_INTERVAL ago.
FRESH = "fresh"
SAVE_REFRESH_INTERVAL = timedelta(minutes=10)
# What a log line calls a provider the registry does not hold.
NOT_IN_REGISTRY = "unknown"

_lock = threading.Lock()
_in_flight: Set[str] = set()
_executor: Optional[ThreadPoolExecutor] = None


def refresh_after_save(provider: str, workspace_id: Any) -> Optional[Future]:
    """A key for ``provider`` passed its check on Save: refresh that provider's list on a thread of its
    own when it has one, unless a refresh of it is already running. Returns at once and never raises."""
    try:
        from core.services.provider_catalog_sync import SYNCABLE_PROVIDERS

        if provider not in SYNCABLE_PROVIDERS:
            return None
        return _submit(provider, workspace_id)
    except Exception:  # noqa: BLE001 — never raised into the Save that asked
        # ``provider`` comes from the request that carried the key: the log names it as the registry does,
        # never as the request sent it (CodeQL py/clear-text-logging-sensitive-data).
        logger.exception("[catalog-refresh] the %s list could not be handed to its refresh", _registry_name(provider))
        return None


def _registry_name(provider: str) -> str:
    """``provider`` as the registry names it, for a log line; ``NOT_IN_REGISTRY`` for a name it does not hold."""
    from core.llm import providers as provider_registry

    spec = provider_registry.get_spec(provider)
    return spec.slug if spec else NOT_IN_REGISTRY


def _submit(provider: str, workspace_id: Any) -> Optional[Future]:
    """Hand ``provider``'s refresh to the pool, marked in flight until it ends. When it cannot be handed
    over, the mark is taken back and the error reaches the caller (``refresh_after_save`` logs it), so a
    later Save can still start one."""
    global _executor
    with _lock:
        if provider in _in_flight:
            return None
        _in_flight.add(provider)
        handed = None
        try:
            if _executor is None:
                _executor = ThreadPoolExecutor(max_workers=REFRESH_THREADS, thread_name_prefix="catalog-refresh")
            handed = _executor.submit(_guarded_refresh, provider, workspace_id)
            return handed
        finally:
            if handed is None:
                _in_flight.discard(provider)


def _guarded_refresh(provider: str, workspace_id: Any) -> str:
    try:
        if refreshed_lately(provider):
            logger.info("[catalog-refresh] the %s list was refreshed less than %s ago: a Save does not refresh it",
                        provider, SAVE_REFRESH_INTERVAL)
            return FRESH
        return refresh_catalog(provider, workspace_id)
    finally:
        with _lock:
            _in_flight.discard(provider)


def refreshed_lately(provider: str, now: Optional[datetime] = None) -> bool:
    """Did ``provider``'s last completed sync end less than ``SAVE_REFRESH_INTERVAL`` ago? Read from the
    sync's own record, in a session of its own. When that cannot be read, True: the Save's refresh waits
    for the daily one, and the failure is logged."""
    from core.database.database import SessionLocal
    from core.services.provider_catalog_sync import ProviderCatalogSync

    db = SessionLocal()
    try:
        last = ProviderCatalogSync(db).last_synced().get(provider)
    except Exception:  # noqa: BLE001 — logged; no refresh is started on a record that cannot be read
        logger.exception("[catalog-refresh] when the %s list was last refreshed could not be read", provider)
        return True
    finally:
        db.close()
    if not last:
        return False
    return (now or datetime.now(timezone.utc)) - datetime.fromisoformat(last) < SAVE_REFRESH_INTERVAL


def refresh_catalog(provider: str, workspace_id: Any = None) -> str:
    """Run ``provider``'s catalogue sync in a session of its own, with the key the workspace's calls use
    (the install's with no workspace). Answers the sync's status, or ``failed``; never raises."""
    from core.database.database import SessionLocal
    from core.services.provider_catalog_sync import ProviderCatalogSync

    db = SessionLocal()
    try:
        result = ProviderCatalogSync(db).sync(provider, workspace_id=workspace_id)
        return str(result.get("status") or "completed")
    except Exception:  # noqa: BLE001 — the sync recorded its failed job; logged, never raised
        logger.exception("[catalog-refresh] the %s list could not be refreshed", provider)
        return FAILED
    finally:
        db.close()


def install_can_refresh(provider: str) -> bool:
    """The install can call ``provider`` itself (never with a workspace's key): a key of its own, or, for
    Bedrock, the pod's own role (``key_resolver.carries_calls``, PRD-287 US-203). Presence only."""
    from core.database.database import SessionLocal
    from core.llm.key_resolver import carries_calls, resolve_provider_key

    db = SessionLocal()
    try:
        return carries_calls(resolve_provider_key(db, provider, agent_name="model catalogue refresh"))
    finally:
        db.close()


def refresh_install_catalogs() -> Dict[str, str]:
    """The daily refresh: every syncable provider the install can call, one after the other, each
    answering its status (``skipped`` for one the install has no key for). Blocking: off the loop."""
    from core.services.provider_catalog_sync import SYNCABLE_PROVIDERS

    outcomes: Dict[str, str] = {}
    for provider in SYNCABLE_PROVIDERS:
        try:
            can_call = install_can_refresh(provider)
        except Exception:  # noqa: BLE001 — logged; the other providers are still refreshed
            logger.exception("[catalog-refresh] could not tell whether the install can call %s", provider)
            outcomes = {**outcomes, provider: FAILED}
            continue
        outcomes = {**outcomes, provider: refresh_catalog(provider) if can_call else SKIPPED}
    logger.info("[catalog-refresh] the daily refresh of the model lists: %s", outcomes)
    return outcomes


__all__ = ["FAILED", "FRESH", "SAVE_REFRESH_INTERVAL", "SKIPPED", "install_can_refresh", "refresh_after_save",
           "refresh_catalog", "refresh_install_catalogs", "refreshed_lately"]
