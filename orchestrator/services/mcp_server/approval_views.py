"""PRD-299 US-202: one approval as a server key reads it (``approval_reads``), and its states.

The table keeps ``pending``, ``granted``, ``denied``, ``expired`` and ``revoked``. A key reads them as a
person reads the card:

- ``pending``: waiting for a person, and not past its expiry;
- ``approved``: a person said yes. A yes that allowed one run is retired by that run (``revoked`` by
  ``tool_grants.GRANT_CONSUMED_BY``) and still reads as approved;
- ``denied``: a person said no;
- ``expired``: nobody decided in time (closed, or pending past its expiry);
- ``revoked``: a yes a person took back.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Dict, Optional

PENDING, APPROVED, DENIED, EXPIRED, REVOKED, ALL = "pending", "approved", "denied", "expired", "revoked", "all"
STATUSES = (PENDING, APPROVED, DENIED, EXPIRED, REVOKED, ALL)
KIND_API_KEY, KIND_AGENT, KIND_PERSON = "api_key", "agent", "person"
CHAT_LANE = "chat"
READ_SUFFIX = ":read"
SCOPE_SEPARATOR = ":"
EXECUTED_RESULT = "executed_result"
PERSON_KEYS = ("driving_user_id", "user_id")


def _filters(now: datetime) -> Dict[str, Callable[[Any], Any]]:
    """Each status a key may ask for, as a filter on the approvals' query."""
    from sqlalchemy import and_, not_, or_

    from core.models.approval_grants import ApprovalGrant as G, GrantStatus
    from modules.tools.execution.tool_grants import GRANT_CONSUMED_BY

    live = or_(G.expires_at.is_(None), G.expires_at > now)
    consumed = and_(G.status == GrantStatus.REVOKED.value, G.revoked_by == GRANT_CONSUMED_BY)
    return {
        PENDING: lambda q: q.filter(G.status == GrantStatus.PENDING.value, live),
        APPROVED: lambda q: q.filter(or_(G.status == GrantStatus.GRANTED.value, consumed)),
        DENIED: lambda q: q.filter(G.status == GrantStatus.DENIED.value),
        EXPIRED: lambda q: q.filter(or_(G.status == GrantStatus.EXPIRED.value,
                                        and_(G.status == GrantStatus.PENDING.value, not_(live)))),
        REVOKED: lambda q: q.filter(G.status == GrantStatus.REVOKED.value,
                                    or_(G.revoked_by.is_(None), G.revoked_by != GRANT_CONSUMED_BY)),
    }


def with_status(query: Any, status: str, now: datetime) -> Any:
    """``query`` narrowed to the approvals a key reads as ``status`` at ``now``; ``all`` narrows nothing."""
    narrow = _filters(now).get(status)
    return query if narrow is None else narrow(query)


def key_status(grant: Any, now: datetime) -> str:
    """The state a key reads for ``grant`` at ``now``."""
    from core.models.approval_grants import GrantStatus
    from core.services.approval_grants import is_lapsed
    from modules.tools.execution.tool_grants import GRANT_CONSUMED_BY

    status = grant.status
    if status == GrantStatus.PENDING.value:
        return EXPIRED if is_lapsed(grant, now=now) else PENDING
    if status == GrantStatus.GRANTED.value:
        return APPROVED
    if status == GrantStatus.REVOKED.value:
        return APPROVED if grant.revoked_by == GRANT_CONSUMED_BY else REVOKED
    return {GrantStatus.DENIED.value: DENIED}.get(status, EXPIRED)


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if isinstance(value, datetime) else None


def _decided_at(grant: Any, status: str) -> Optional[str]:
    if status == PENDING:
        return None
    if status == APPROVED:
        return _iso(grant.granted_at)
    return _iso(grant.revoked_at)


def _level_of(action: Optional[str]) -> Optional[str]:
    from modules.tools.discovery.action_registry import get_action_registry

    definition = get_action_registry().get(action) if action else None
    return getattr(definition, "permission_level", None)


def _details(grant: Any) -> Dict[str, Any]:
    details = getattr(grant, "details", None)
    return details if isinstance(details, dict) else {}


def asker_kind(grant: Any) -> str:
    """Who asked for ``grant``, as a kind only: a server key, a person (a call made in a person's chat or
    for a person), or an agent."""
    from modules.tools.execution.key_asks import asking_key_of

    if asking_key_of(grant) is not None:
        return KIND_API_KEY
    details = _details(grant)
    context = details.get("caller_context") if isinstance(details.get("caller_context"), dict) else {}
    if details.get("lane") == CHAT_LANE or any(context.get(key) for key in PERSON_KEYS):
        return KIND_PERSON
    return KIND_AGENT


def reads_its_category(action: Optional[str], scopes: Any) -> bool:
    """Whether a key with ``scopes`` holds the read scope of ``action``'s category."""
    from core.security.server_key_actions import SCOPE_OF

    scope = SCOPE_OF.get(action or "")
    if not scope:
        return False
    return f"{scope.split(SCOPE_SEPARATOR, 1)[0]}{READ_SUFFIX}" in set(scopes or ())


def _what_was_asked(grant: Any) -> Dict[str, Any]:
    """The card's subject line and parameters, less the words that name the key that asked."""
    from modules.tools.execution.key_asks import ASKED_BY

    details = _details(grant)
    asker = details.get(ASKED_BY) if isinstance(details.get(ASKED_BY), dict) else {}
    subject = str(grant.question_md or grant.reason or "")
    said = str(asker.get("said") or "")
    if said and subject.startswith(said):
        subject = subject[len(said):]
    params = details.get("params")
    return {"subject": subject, "params": dict(params) if isinstance(params, dict) else {}}


def _outcome(grant: Any) -> Optional[Dict[str, Any]]:
    """What the approved call did, once it ran: whether it succeeded, the failure's plain words or what it
    made or changed; None before it ran."""
    from services.click_results import IDS
    from services.session_tools_rpc import _safe_error

    result = _details(grant).get(EXECUTED_RESULT)
    if not isinstance(result, dict) or "success" not in result:
        return None
    ok = bool(result.get("success"))
    outcome: Dict[str, Any] = {"success": ok, "ran_at": result.get("executed_at")}
    if ok:
        return {**outcome, "result": dict(result.get(IDS) or {})}
    return {**outcome, "message": _safe_error(result.get("error"))}


def key_view(grant: Any, caller: Any, *, in_a_room: bool, now: datetime) -> Dict[str, Any]:
    """``grant`` as the key ``caller`` reads it (``approval_reads``' rules). A room's card shows what the room
    shows anyone but its asker, and no more."""
    from modules.tools.execution.key_asks import asking_key_of

    status = key_status(grant, now)
    view: Dict[str, Any] = {
        "id": grant.id, "action": grant.tool_name, "permission_level": _level_of(grant.tool_name),
        "status": status, "asked_at": _iso(grant.requested_at), "decided_at": _decided_at(grant, status),
        "expires_at": _iso(grant.expires_at),
    }
    if in_a_room:
        return view
    yours = asking_key_of(grant) == caller.principal
    view = {**view, "asked_by": asker_kind(grant), "yours": yours}
    if yours or reads_its_category(grant.tool_name, caller.scopes):
        view = {**view, "asked": _what_was_asked(grant)}
    if yours:
        view = {**view, "outcome": _outcome(grant)}
    return view


__all__ = ["ALL", "APPROVED", "DENIED", "EXPIRED", "PENDING", "REVOKED", "STATUSES", "asker_kind", "key_status",
           "key_view", "reads_its_category", "with_status"]
