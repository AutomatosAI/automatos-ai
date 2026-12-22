"""PRD-299 US-301 (team): what a server key holding ``team:read`` reads of the workspace's members.

``platform_list_members`` lists the workspace's active members, each with the platform's internal account id
(``user_id``), their email, their name, their role and when they joined. The owner decided (11 Dec 2026) that a
key holding ``team:read`` reads each member's ``member_id``, name, email, role and joining date: this action is
the one place a key is given a person's email. On a server key's turn:

- each member is read through ``MEMBER_FIELDS``, an allowlist: the internal account id (``user_id``) and
  anything a later change adds to the row is not given;
- a listing that fails reads as ``MEMBERS_UNREAD``, never the failure's own text (the detail is in the log).

Pure: a new answer, built from the one the handler gives. Every other turn reads the answer as it is.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, Mapping

from sqlalchemy.orm import Session

Handler = Callable[[Session, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

# What a key reads of each member, and nothing else.
MEMBER_FIELDS = ("member_id", "name", "email", "role", "joined_at")
MEMBERS_UNREAD = "The workspace's members could not be read just now. Try again later."


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def member_as_a_key_reads(member: Mapping[str, Any]) -> Dict[str, Any]:
    """One member as a server key reads it: the fields of ``MEMBER_FIELDS`` alone, in a new dict."""
    return {field: member.get(field) for field in MEMBER_FIELDS}


def members_as_a_key_reads(answer: Mapping[str, Any]) -> Dict[str, Any]:
    """``platform_list_members``' answer as a server key reads it (see the module), in a new dict."""
    if not answer.get("success"):
        return {"success": False, "error": MEMBERS_UNREAD}
    members = answer.get("members") if isinstance(answer.get("members"), list) else []
    seen = [member_as_a_key_reads(member) for member in members if isinstance(member, Mapping)]
    return {"success": True, "members": seen, "count": len(seen)}


def lists_as_a_key_reads(handler: Handler) -> Handler:
    """Wrap ``list_members``: on a server key's turn its answer as ``members_as_a_key_reads`` gives it; every
    other turn's answer as it is."""
    @functools.wraps(handler)
    async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        answer = await handler(db, workspace_id, params)
        return members_as_a_key_reads(answer) if _server_key_turn() else answer
    return wrapped


__all__ = ["MEMBERS_UNREAD", "MEMBER_FIELDS", "lists_as_a_key_reads", "member_as_a_key_reads",
           "members_as_a_key_reads"]
