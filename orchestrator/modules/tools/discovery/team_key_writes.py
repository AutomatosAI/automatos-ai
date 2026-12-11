"""PRD-299 US-302 (team): what a server key holding ``team:write`` does with ``platform_remove_member``.

``platform_remove_member`` ends a membership of the workspace (``is_active`` false). It asks for confirmation
in the registry, so on a server key's turn it never runs on the key's call: a person is asked in Studio
(``modules.tools.execution.key_asks``), and the call runs once on their yes, on the key's turn again. On a
server key's turn:

- **Nobody is asked about a call the handler would refuse** (``key_rule``, which
  ``modules.tools.execution.key_pre_ask`` puts the call to before any approval): the call names a member by
  ``member_id`` (a whole number: an int, never a bool, or a text of digits; ``7.9`` or ``"7.0"`` is refused,
  never read as member 7), the member is an active member of the key's workspace, and the people service
  (``core.auth.people.member_to_remove``, the Team page's rule) lets the membership end: never the owner's.
  A refusal is answered in the handler's own sentences, and a member of another workspace, or one who has
  already left, answers exactly as one that does not exist. The handler keeps the same rule for the run after
  the yes (``removes_as_the_key``), since the world may have changed.
- **The card names the member** (``member_targets``): their name and role, never their email.
- **The removal is recorded as the key's**: the audit row (``recorded_as_the_key``) names the key
  (``server_key_principal``: ``sdk:<key id>``) as who asked, with no person as its user, where every other
  turn records the person the call is made for (the driving user the executor stamps), else the owner.
- **What it changes is this workspace's member list.** ``DELETE /api/workspaces/{id}/team/members/{id}`` also
  takes the person out of the sign-in provider's organisation, from the signed-in caller's organisation; a key
  has no such caller, and no shared function does it for a workspace, so the granted run does not: its answer
  says so (``REMOVED_HERE``).
- The answer gives the membership's id, never the platform's internal account id, and a failure the handler
  did not word reads as ``REMOVE_FAILED`` (the detail is in the log).

Every other turn runs the handler as before.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional
from uuid import UUID

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

Handler = Callable[[Session, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

REMOVE_MEMBER = "platform_remove_member"
MEMBER_PARAM = "member_id"
MEMBER_NOUN = "member"
# The handler's own sentences (handlers_members.remove_member), the rule's too. The people service's refusal
# (the owner's membership never ends) is answered in its own sentence (``removal_refusal``).
MEMBER_ID_REQUIRED = "member_id is required"
NOT_A_NUMBER = "member_id must be an integer, got {said!r}"
MEMBER_NOT_FOUND = "Member not found in this workspace"
RULE_UNREAD = "The member could not be looked up just now, so nobody was asked. Try again later."
REMOVE_FAILED = "The member could not be removed just now. Try again later."
REMOVED_HERE = ("The member was removed from this workspace's member list. Their sign-in account and any "
                "organisation membership with the sign-in provider are unchanged.")
# Who the audit row says acted: a server key (the kind key_asks records on a key's card).
KEY_ACTOR = "api_key"
AUDIT_ACTION = "member:removed"
AUDIT_VIA = "platform_tool"


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _workspace(workspace_id: Any) -> UUID:
    return workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))


def member_number(said: Any) -> Optional[int]:
    """The membership id ``said`` names: an int (never a bool) or a text of digits; None for anything else
    (a fraction, or a whole number written as one, is never read as a member)."""
    if isinstance(said, bool):
        return None
    if isinstance(said, int):
        return said
    if isinstance(said, str) and said.isascii() and said.isdigit():
        return int(said)
    return None


def active_member(db: Session, workspace_id: Any, member_id: int) -> Any:
    """The active membership ``member_id`` of ``workspace_id``, or None (another workspace's, one that has
    ended, or none)."""
    from core.workspaces.models import WorkspaceMember

    return db.query(WorkspaceMember).filter(
        WorkspaceMember.id == member_id,
        WorkspaceMember.workspace_id == _workspace(workspace_id),
        WorkspaceMember.is_active == True,  # noqa: E712
    ).first()


def removal_refusal(db: Session, workspace_id: Any, member_id: int) -> Optional[str]:
    """Why the people service would not end the membership ``member_id`` (``core.auth.people``, the rule the
    Team page's removal keeps: never the owner's, never another workspace's), in its sentence; None when it
    may end."""
    from core.auth import people

    try:
        people.member_to_remove(db, _workspace(workspace_id), member_id)
    except people.MemberNotFound:
        return MEMBER_NOT_FOUND
    except people.MembershipRefused as refused:
        return str(refused)
    return None


def member_refusal(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Optional[str]:
    """Why a key's removal is refused, in the handler's own sentences; None when it may go on."""
    said = params.get(MEMBER_PARAM)
    if said is None:
        return MEMBER_ID_REQUIRED
    number = member_number(said)
    if number is None:
        return NOT_A_NUMBER.format(said=said)
    if active_member(db, workspace_id, number) is None:
        return MEMBER_NOT_FOUND
    return removal_refusal(db, workspace_id, number)


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule ``key_pre_ask`` puts a key's ``platform_remove_member`` call to before anybody is asked:
    None when it may be asked about, else the refusal that is the call's answer. Fails closed."""
    from starlette.concurrency import run_in_threadpool

    try:
        said = await run_in_threadpool(member_refusal, db, workspace_id, params)
    except Exception:  # noqa: BLE001 — logged; fails closed: nobody is asked about a member not looked up
        logger.exception("[team] a key's removal could not look up the member it names")
        return _failed(RULE_UNREAD)
    return _failed(said) if said else None


def answer_as_a_key_reads(answer: Dict[str, Any]) -> Dict[str, Any]:
    """The handler's answer as a server key reads it: the membership's id and what changed, or the handler's
    own sentence, or ``REMOVE_FAILED``. A new dict."""
    if answer.get("success"):
        return {"success": True, "member_id": answer.get(MEMBER_PARAM), "message": REMOVED_HERE}
    error = answer.get("error")
    return _failed(error if error in handler_sentences() else REMOVE_FAILED)


def handler_sentences() -> frozenset:
    """The refusals the handler words itself, and so a key reads as they are."""
    from core.auth.people import OWNER_NOT_REMOVABLE_MESSAGE

    return frozenset({MEMBER_ID_REQUIRED, MEMBER_NOT_FOUND, OWNER_NOT_REMOVABLE_MESSAGE})


def removes_as_the_key(handler: Handler) -> Handler:
    """Wrap ``remove_member``: on a server key's turn the rule first (refused in its sentence, nothing changed),
    then the handler, its answer as ``answer_as_a_key_reads`` gives it. Every other turn passes through."""
    @functools.wraps(handler)
    async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        given = params or {}
        if not _server_key_turn():
            return await handler(db, workspace_id, given)
        try:
            refusal = member_refusal(db, workspace_id, given)
        except Exception:  # noqa: BLE001 — logged; fails closed: nothing is removed
            logger.exception("[team] a key's granted removal could not look up the member it names")
            return _failed(REMOVE_FAILED)
        if refusal:
            return _failed(refusal)
        return answer_as_a_key_reads(await handler(db, workspace_id, given))
    return wrapped


def recorded_as_the_key(db: Session, workspace_id: Any, member: Any) -> bool:
    """On a server key's turn, write the removal's audit row as the key's (no person as its user; the key's
    ``sdk:<key id>`` as who asked) and say True; on every other turn write nothing and say False."""
    from core.security.surface import server_key_principal

    principal = server_key_principal()
    if principal is None:
        return False
    from core.workspaces.audit import AuditService

    AuditService(db).log(
        workspace_id=str(workspace_id), user_id=None, action=AUDIT_ACTION, resource_type=MEMBER_NOUN,
        resource_id=str(member.id), actor_type=KEY_ACTOR,
        details={"removed_user_id": member.user_id, "via": AUDIT_VIA, "asked_by": principal},
    )
    return True


def _called(name: Optional[str], role: Optional[str]) -> str:
    """How the card names a member: their name and role (never their email)."""
    parts = [str(part) for part in (name, role) if part]
    return ", ".join(parts)


def member_targets(db: Session, workspace_id: Any, params: Any, action: Optional[str]) -> List[Any]:
    """On a server key's turn, the member a ``platform_remove_member`` card names (by name and role), as a
    found ``subject_targets.Target``; nothing on any other turn, for any other action, for a member the
    key's rule refuses, or when the lookup fails (logged: the card is still raised, naming no one)."""
    if action != REMOVE_MEMBER or not _server_key_turn() or not isinstance(params, dict):
        return []
    from core.models.core import User
    from modules.tools.execution.subject_targets import NAME_CHARS, Target

    number = member_number(params.get(MEMBER_PARAM))
    try:
        member = active_member(db, workspace_id, number) if number is not None else None
        user = db.query(User).filter(User.id == member.user_id).first() if member is not None else None
    except Exception:  # noqa: BLE001 — logged; the card names no one rather than failing the ask
        logger.exception("[team] the member a key's removal card names could not be looked up")
        return []
    if member is None:
        return []
    called = _called(getattr(user, "name", None), member.role)[:NAME_CHARS]
    return [Target(MEMBER_PARAM, member.id, MEMBER_NOUN, called or None)]


__all__ = ["KEY_ACTOR", "MEMBER_ID_REQUIRED", "MEMBER_NOT_FOUND", "NOT_A_NUMBER", "REMOVED_HERE", "REMOVE_FAILED",
           "RULE_UNREAD", "active_member", "answer_as_a_key_reads", "handler_sentences", "key_rule",
           "member_number", "member_refusal", "member_targets", "recorded_as_the_key", "removal_refusal",
           "removes_as_the_key"]
