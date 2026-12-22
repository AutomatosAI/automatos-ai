"""PRD-299 Wave 4 (workspace): ``platform_get_readiness``, what Auto depends on and whether each part is ready.

The same report as ``GET /api/readiness`` and ``POST /api/readiness/check`` (``services.readiness.service``):
by default the workspace's last check while it is held, else a check now; with ``check_now`` a check now,
which spends the workspace's one allowance of checks (``services.readiness.limit``, the allowance Studio's
"Check again" spends). Over it the call is refused in the route's own sentence (``CHECKED_RECENTLY``) with the
seconds until another check may run, and nothing is checked. The probes run on sessions of their own, in
threads (the service's), so the call runs them in the threadpool, never on the event loop. Nothing is written
to the database: the check is held in memory.

``readiness_key_view`` reads the answer on a server key's turn (no probe's place or time, documented fields
only). ``workspace_id`` comes from the executor's context, never the params.
"""
from __future__ import annotations

import logging
from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.readiness_key_view import (CHECK_NOW_NOT_A_FLAG, LANGUAGE_UNKNOWN,
                                                        read_as_a_key_reads_it, show_where_on_this_turn)

logger = logging.getLogger(__name__)

CHECK_NOW = "check_now"
LANGUAGE = "language"
RETRY_AFTER = "retry_after_seconds"
READINESS_FAILED = "The readiness check could not be run just now. Try again later."


def _failed(error: str, **extra: Any) -> Dict[str, Any]:
    return {"success": False, "error": error, **extra}


def _language(params: Dict[str, Any]) -> Any:
    """The call's language, ``en`` when it names none; None when it names one the report is not written in."""
    from modules.proactive.locale import DEFAULT_LOCALE, LOCALES

    said = params.get(LANGUAGE)
    if said is None:
        return DEFAULT_LOCALE
    return said if said in LOCALES else None


@read_as_a_key_reads_it  # PRD-299: a server key reads no probe's place or time (readiness_key_view)
async def get_readiness(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's readiness report: the held check, or a check now when ``check_now`` is true (limited
    per workspace, as Studio's "Check again" is)."""
    from services.readiness import limit, service
    from services.readiness.strings import CHECKED_RECENTLY, say

    given = params or {}
    check_now = given.get(CHECK_NOW, False)
    if not isinstance(check_now, bool):
        return _failed(CHECK_NOW_NOT_A_FLAG)
    locale = _language(given)
    if locale is None:
        return _failed(LANGUAGE_UNKNOWN)
    workspace = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
    show_where = show_where_on_this_turn()
    try:
        if not check_now:
            return {"success": True, **await run_in_threadpool(service.current, workspace, locale, show_where)}
        retry_after = limit.spend_a_check(workspace)
        if retry_after is not None:
            return _failed(say(locale, CHECKED_RECENTLY), **{RETRY_AFTER: retry_after})
        return {"success": True, **await run_in_threadpool(service.check_now, workspace, locale, show_where)}
    except Exception:  # noqa: BLE001 — logged; the caller reads one plain sentence
        logger.exception("[readiness] the readiness report could not be made for workspace %s", workspace)
        return _failed(READINESS_FAILED)


__all__ = ["CHECK_NOW", "LANGUAGE", "READINESS_FAILED", "RETRY_AFTER", "get_readiness"]
