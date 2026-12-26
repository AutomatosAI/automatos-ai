"""Making a room of any kind (PRD-289 §5.2; PRD-290 §5.4, US-201, D7).

``make_room`` is what ``POST /api/rooms`` calls. A room of core's kinds is made exactly as before
(``manage.create_room``). A room of a module's kind is made only while that module is on in the workspace
(``kinds.kind_of``, else ``KindRefused``), and with the agents the kind adds (``kinds.kind_agents``) besides the
first members the person listed:

* an agent the person listed already is not added twice;
* the kind's agents join within the room's limits, after the person's own first members, who are checked and
  counted as before: a kind's agent past ``ROOM_MAX_MEMBERS`` or ``ROOM_MAX_AGENT_MEMBERS`` is left out, with the
  limit as its reason, and the room is still made;
* every agent left out is in ``left_out``, by name, with its reason.

A person makes the room: the route refuses any caller that is no person, and nothing else calls this.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Set, Tuple

from config import config
from core.models.core import Chat
from core.models.rooms import MEMBER_ROLE_MEMBER, MENTION_AGENT
from services.rooms import manage
from services.rooms.kinds import KindAgent, LeftOut, is_core_kind, kind_agents, kind_of, resolve_agent_ids

ROOM_FULL = "The room holds at most {limit} {what}."


@dataclass(frozen=True)
class MadeRoom:
    """The room made, and any requested or kind-suggested agents that were left out."""

    room: Chat
    left_out: Tuple[LeftOut, ...] = ()


def make_room(
    db: Any,
    *,
    workspace_id: Any,
    creator_id: int,
    title: str,
    room_kind: str,
    members: Sequence[manage.NewMember],
    agent_ids: Optional[Sequence[int]] = None,
    include_auto: Optional[bool] = None,
) -> MadeRoom:
    """The room, made and committed (module docstring). ``KindRefused`` for a module's kind that cannot be made now;
    ``JoinRefused`` / ``MemberRefused`` / ``RoomNotSaved`` as ``manage.create_room``; nothing is written then.

    When ``agent_ids`` (or ``include_auto``) is provided for a module kind (PRD-297 §5.6, US-302), those agents
    override the kind's saved/suggested crew for this room alone without mutating ``workspace_room_kind_crews``.
    """
    if is_core_kind(room_kind):
        if agent_ids is None and not include_auto:
            return MadeRoom(room=manage.create_room(db, workspace_id=workspace_id, creator_id=creator_id, title=title,
                                                    room_kind=room_kind, members=members))
        found = resolve_agent_ids(db, workspace_id, agent_ids or (), include_auto=bool(include_auto))
        joining, full = _within_limits(found.agents, members, creator_id)
        added = [manage.NewMember(kind=MENTION_AGENT, id=agent.id, role=MEMBER_ROLE_MEMBER) for agent in joining]
        room = manage.create_room(db, workspace_id=workspace_id, creator_id=creator_id, title=title,
                                  room_kind=room_kind, members=[*members, *added])
        return MadeRoom(room=room, left_out=found.left_out + full)
    kind = kind_of(db, workspace_id, room_kind)
    if agent_ids is not None:
        if include_auto is None:
            from services.rooms.crews import crew_row

            saved = crew_row(db, workspace_id, kind.kind)
            effective_auto = bool(saved.include_auto) if saved is not None else bool(kind.auto)
        else:
            effective_auto = bool(include_auto)
        found = resolve_agent_ids(db, workspace_id, agent_ids, include_auto=effective_auto)
    elif include_auto is not None:
        found = kind_agents(db, workspace_id, kind, include_auto_override=include_auto)
    else:
        found = kind_agents(db, workspace_id, kind)
    joining, full = _within_limits(found.agents, members, creator_id)
    added = [manage.NewMember(kind=MENTION_AGENT, id=agent.id, role=MEMBER_ROLE_MEMBER) for agent in joining]
    room = manage.create_room(db, workspace_id=workspace_id, creator_id=creator_id, title=title,
                              room_kind=kind.kind, members=[*members, *added])
    _auto_link_incident_room(db, workspace_id, room, title)
    return MadeRoom(room=room, left_out=found.left_out + full)


def _is_incident_room_kind(room_kind: Optional[str]) -> bool:
    low = str(room_kind or "").strip().lower()
    return low.endswith("/incident") or low.endswith(":incident")


def _auto_link_incident_room(db: Any, workspace_id: Any, room: Chat, title: str) -> None:
    """Best-effort auto-link new incident rooms to recent PDLC releases (PRD-321 US-303)."""
    if not _is_incident_room_kind(getattr(room, "room_kind", None)):
        return
    try:
        from services.pdlc.incident_links import try_auto_link_incident

        created = try_auto_link_incident(db, workspace_id, incident_room_id=room.id, text_signals=(title,))
        if created:
            db.commit()
    except Exception:  # noqa: BLE001 — fail-safe hook must never break room creation
        try:
            db.rollback()
        except Exception:  # noqa: BLE001
            pass


def _within_limits(agents: Sequence[KindAgent], members: Sequence[manage.NewMember],
                   creator_id: int) -> Tuple[List[KindAgent], Tuple[LeftOut, ...]]:
    """The kind's agents that fit beside the person's first members (each once), and those past a limit."""
    listed: Set[Tuple[str, int]] = {(member.kind, int(member.id)) for member in members
                                     if not (member.kind != MENTION_AGENT and int(member.id) == creator_id)}
    total = 1 + len(listed)
    agent_count = sum(1 for kind, _id in listed if kind == MENTION_AGENT)
    joining: List[KindAgent] = []
    full: List[LeftOut] = []
    for agent in agents:
        if (MENTION_AGENT, agent.id) in listed:
            continue
        reason = _past_a_limit(total, agent_count)
        if reason is not None:
            full.append(LeftOut(name=agent.name, reason=reason))
            continue
        joining.append(agent)
        total, agent_count = total + 1, agent_count + 1
    return joining, tuple(full)


def _past_a_limit(total: int, agents: int) -> Any:
    """The limit one more agent would pass, as a sentence; None when it fits."""
    if total + 1 > config.ROOM_MAX_MEMBERS:
        return ROOM_FULL.format(limit=config.ROOM_MAX_MEMBERS, what="members")
    if agents + 1 > config.ROOM_MAX_AGENT_MEMBERS:
        return ROOM_FULL.format(limit=config.ROOM_MAX_AGENT_MEMBERS, what="agents")
    return None


__all__ = ["MadeRoom", "ROOM_FULL", "make_room"]
