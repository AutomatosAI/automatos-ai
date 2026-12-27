"""PRD-286 Wave 5 (US-502): an agent's Composio call that fails for want of a usable account.

``ComposioToolExecutor.execute`` hands every answer of Composio's execute to ``expiry_checked``.
A failure whose error could mean the account is no longer usable (a candidate, ``is_candidate``)
is checked once: ``expired_connections.mark_expired`` asks Composio whether a live account is
left and marks the row ``expired`` when none is. Because that function always asks first, a
candidate that is not an expiry costs one Composio call and changes nothing. A burst of failing
calls costs at most one check per workspace and app every ``CHECK_WINDOW_SECONDS`` (an
in-process memo). The check runs in a thread with its own session: the SDK is synchronous.

When the row is, or has just become, ``expired``, the agent's answer says so plainly
(``EXPIRED_SAID``, ``error_type`` ``composio_sign_in_expired``); any other failure reads as it did.
The executor's own check before a call (``connection_refusal``) says the same for an expired row.
"""
from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

from core.composio.pending_connections import EXPIRED

logger = logging.getLogger(__name__)

CHECK_WINDOW_SECONDS = 300  # at most one Composio check per workspace and app in this window
ERROR_TYPE = "composio_sign_in_expired"
NOT_CONNECTED_TYPE = "composio_not_connected"
INSUFFICIENT_SCOPE_TYPE = "composio_insufficient_scope"
# services/result_substance.py recognises this sentence (``_SIGN_IN_EXPIRED``) and says it plainly.
EXPIRED_SAID = ("'{app}' cannot be used by agent {agent_id}: its sign-in for this workspace has expired. "
                "Reconnect it on Tools & Integrations, then retry.")
NOT_CONNECTED_SAID = ("'{app}' is assigned to agent {agent_id} but is not connected for this workspace. "
                      "Connect it first, then retry.")
INSUFFICIENT_SCOPE_SAID = (
    "'{app}' cannot perform this action: its current sign-in is missing required "
    "permissions ({scopes}). Reconnect {app} with updated permissions, then retry."
)
_INSUFFICIENT_SCOPE_RE = re.compile(
    r"insufficient\s+(?:authentication\s+)?scopes?|access_token_scope_insufficient|"
    r"missing[_\s]+scopes?|insufficient\s+permissions?\s+for\s+this\s+(?:action|operation)|"
    r"request\s+had\s+insufficient\s+authentication\s+scopes",
    re.IGNORECASE,
)
_SCOPE_TOKEN_RE = re.compile(
    r"(?:https://www\.googleapis\.com/auth/[A-Za-z0-9._-]{1,80}"
    r"|\b(?:read|write):[a-z][a-z0-9_-]{1,30}:[a-z][a-z0-9_.-]{1,40}\b"
    r"|\b(?:gmail|calendar|drive|slack|channels|chat|users|files|im|groups|reactions|repo|workflow|issues|pull_requests)"
    r"[:.](?:read|write|send|modify|delete|history|compose|metadata|readonly|full|events|public|private)\b)",
    re.IGNORECASE,
)
# Composio's words for an account it cannot find or use (its ConnectedAccountNotFound, as
# services/harness_metrics.py's RECONNECT_PATTERNS reads it), beside the auth class read there.
_NO_USABLE_ACCOUNT = re.compile(
    r"connectedaccountnotfound|no connected account found|no active connection exists"
    r"|connected.?account[^.]{0,60}\b(?:not found|expired|inactive|not active|disabled|revoked)\b",
    re.IGNORECASE)

SessionFactory = Callable[[], Any]
_checked_at: Dict[Tuple[str, str], float] = {}
_memo_lock = threading.Lock()


def is_candidate(error: Any) -> bool:
    """Whether a failed call's error could mean the account is no longer usable: Composio or the
    provider refusing the credentials (401, 403, unauthorised, forbidden, an expired or invalid
    token: ``classify_tool_error``'s auth class) or an account Composio cannot find or use. A rate
    limit, a network failure or a bad request is not."""
    from services.harness_metrics import ERROR_CLASS_AUTH, classify_tool_error

    said = str(error or "")
    return bool(said) and (classify_tool_error(None, said) == ERROR_CLASS_AUTH or bool(_NO_USABLE_ACCOUNT.search(said)))


def _due(workspace_id: Any, app: str, now: Optional[float] = None) -> bool:
    """Whether this workspace's app may be checked now; records the check when it may, and drops
    the checks older than the window, so the memo holds only the last window's."""
    key, at = (str(workspace_id), app), time.monotonic() if now is None else now
    with _memo_lock:
        last = _checked_at.get(key)
        if last is not None and at - last < CHECK_WINDOW_SECONDS:
            return False
        for old in [k for k, then in _checked_at.items() if at - then >= CHECK_WINDOW_SECONDS]:
            del _checked_at[old]
        _checked_at[key] = at
        return True


def _row_status(manager: Any, entity: Dict[str, Any], app: str) -> Optional[str]:
    row = next((c for c in manager.get_entity_connections(str(entity["id"])) if c.get("app_name") == app), None)
    return (row.get("status") or "").lower() if row else None


def _default_session_factory() -> SessionFactory:
    from core.database.database import SessionLocal

    return SessionLocal


def _client() -> Any:
    from core.composio.client import composio_available, get_composio_client

    return get_composio_client() if composio_available() else None


def check_after_failure(workspace_id: Any, app_name: str, session_factory: Optional[SessionFactory] = None) -> bool:
    """After a candidate failure: check the app once (within the memo's window) and say whether
    the workspace's row is ``expired`` now. Its own session; never raises (False, logged)."""
    from core.composio.entity_manager import EntityManager
    from core.composio.expired_connections import mark_expired

    app = (app_name or "").upper().strip()
    try:
        db = (session_factory or _default_session_factory())()
    except Exception:
        logger.exception("[EXPIRED] No session to check %s after a failed call", app)
        return False
    try:
        manager = EntityManager(db)
        entity = manager.get_entity_by_workspace(workspace_id)
        if not entity or not app:
            return False
        if _due(workspace_id, app):
            mark_expired(db, _client(), entity, app)
        return _row_status(manager, entity, app) == EXPIRED
    except Exception:
        logger.exception("[EXPIRED] Could not check %s after a failed call in workspace %s", app, workspace_id)
        return False
    finally:
        db.close()


def detect_missing_scopes(error: Any) -> Optional[list[str]]:
    """Detect OAuth scope-mismatch errors (HTTP 403 insufficient authentication scopes) and extract safe scope hints."""
    from modules.tools.execution.key_card import looks_like_a_key

    said = str(error or "")
    if not said or not _INSUFFICIENT_SCOPE_RE.search(said):
        return None
    found = [
        tok for tok in dict.fromkeys(m.group(0) for m in _SCOPE_TOKEN_RE.finditer(said))
        if not looks_like_a_key(tok)
    ]
    return found[:8]


async def expiry_checked(answer: Dict[str, Any], workspace_id: Any, app_name: Optional[str],
                         agent_id: Any) -> Dict[str, Any]:
    """The executor's answer for one Composio call: detects OAuth scope mismatches AND expired tokens."""
    if answer.get("success") or not app_name:
        return answer
    missing_scopes = detect_missing_scopes(answer.get("error"))
    if missing_scopes is not None:
        scopes_label = ", ".join(missing_scopes) if missing_scopes else "updated OAuth scopes"
        return {
            **answer,
            "app_name": app_name.upper(),
            "error": INSUFFICIENT_SCOPE_SAID.format(app=app_name.upper(), scopes=scopes_label),
            "error_type": INSUFFICIENT_SCOPE_TYPE,
            "missing_scopes": missing_scopes,
        }
    if not is_candidate(answer.get("error")):
        return answer
    if not await asyncio.to_thread(check_after_failure, workspace_id, app_name):
        return answer
    return {**answer, "error": EXPIRED_SAID.format(app=app_name.upper(), agent_id=agent_id), "error_type": ERROR_TYPE}


def _is_expired_row(db: Any, workspace_id: Any, app_name: str) -> bool:
    """Whether the workspace's row for the app is ``expired``; False (logged) when it cannot be read."""
    from core.composio.entity_manager import EntityManager

    try:
        manager = EntityManager(db)
        entity = manager.get_entity_by_workspace(workspace_id)
        return bool(entity) and _row_status(manager, entity, (app_name or "").upper()) == EXPIRED
    except Exception:
        # The app's name is left out: it comes from the call's own action name, which the code
        # scanner treats as private data. The traceback says what failed.
        logger.exception("[EXPIRED] Could not read an app's connection row in workspace %s", workspace_id)
        return False


def connection_refusal(db: Any, workspace_id: Any, app_name: str, agent_id: Any) -> Dict[str, Any]:
    """The executor's refusal of an app that is not connected: an expired row says its sign-in has
    expired (``ERROR_TYPE``), anything else that it is not connected, as before. A row that cannot
    be read is said as not connected (logged): the refusal itself never fails."""
    expired = _is_expired_row(db, workspace_id, app_name)
    said, kind = (EXPIRED_SAID, ERROR_TYPE) if expired else (NOT_CONNECTED_SAID, NOT_CONNECTED_TYPE)
    return {"success": False, "error": said.format(app=app_name, agent_id=agent_id), "error_type": kind}


__all__ = [
    "CHECK_WINDOW_SECONDS", "ERROR_TYPE", "EXPIRED_SAID", "INSUFFICIENT_SCOPE_SAID", "INSUFFICIENT_SCOPE_TYPE",
    "check_after_failure", "connection_refusal", "detect_missing_scopes", "expiry_checked", "is_candidate",
]
