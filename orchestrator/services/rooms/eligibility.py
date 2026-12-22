"""Who may join a room, and how many (PRD-289 Wave 1, §5.1, §5.10, §5.12).

* **A person** must be active in the room's workspace now (the gate's rule, ``services.rooms.roster``).
  On an edition with one person (``local``, D10) no person is added: the room holds its one person,
  who made it, and agents.
* **An agent** must be one of this workspace's own agents, Auto included, and active. A platform agent
  that is not this workspace's, another workspace's agent and a template are refused alike. A session
  agent (``runtime: cli``) talks in its terminal and cannot answer in chat, so it is refused too.
  An agent joins as ``member``.
* **Limits.** ``ROOM_MAX_MEMBERS`` counts every shown member, people and agents;
  ``ROOM_MAX_AGENT_MEMBERS`` the agents among them.

Each check raises ``JoinRefused`` with a message for the person asking; nothing here writes.
"""
from __future__ import annotations

import uuid
from typing import Any

from config import config
from core import editions
from core.models.core import Agent
from core.models.rooms import MEMBER_ROLE_MEMBER, MEMBER_ROLES, MENTION_AGENT
from services.rooms.roster import AGENT_ACTIVE, active_people, agent_can_answer, agent_is_session

ONE_PERSON_EDITION = "This install has one person, so a room holds them and agents: no one else can be added."
NOT_IN_WORKSPACE = "That person is not a member of this workspace."
NOT_AN_AGENT_HERE = "That agent is not an active agent of this workspace."
SESSION_AGENT = "That agent runs as a session in its terminal and cannot answer in a room."
AGENT_ROLE = "An agent joins a room as a member."
UNKNOWN_ROLE = "A member's room role is one of: " + ", ".join(MEMBER_ROLES) + "."


class JoinRefused(ValueError):
    """A person or an agent who may not join this room, or a room that is full."""


def _workspace_uuid(workspace_id: Any) -> uuid.UUID:
    return workspace_id if isinstance(workspace_id, uuid.UUID) else uuid.UUID(str(workspace_id))


def check_person(db: Any, workspace_id: Any, user_id: int) -> None:
    """``JoinRefused`` unless the person may join a room of this workspace."""
    if not editions.current().multi_person:
        raise JoinRefused(ONE_PERSON_EDITION)
    if int(user_id) not in active_people(db, workspace_id, [user_id]):
        raise JoinRefused(NOT_IN_WORKSPACE)


def check_agent(db: Any, workspace_id: Any, agent_id: int) -> None:
    """``JoinRefused`` unless the agent is an active, chat-answering agent of this workspace."""
    agent = db.query(Agent.status, Agent.configuration).filter(
        Agent.id == int(agent_id), Agent.workspace_id == _workspace_uuid(workspace_id)).first()
    if agent is None or agent_can_answer(agent.status, agent.configuration):
        if agent is None:
            raise JoinRefused(NOT_AN_AGENT_HERE)
        return
    if agent.status != AGENT_ACTIVE:
        raise JoinRefused(NOT_AN_AGENT_HERE)
    if agent_is_session(agent.configuration):
        raise JoinRefused(SESSION_AGENT)
    raise JoinRefused(NOT_AN_AGENT_HERE)


def check_role(kind: str, role: str) -> None:
    """``JoinRefused`` for a room role that does not exist, or an agent in any role but ``member``."""
    if role not in MEMBER_ROLES:
        raise JoinRefused(UNKNOWN_ROLE)
    if kind == MENTION_AGENT and role != MEMBER_ROLE_MEMBER:
        raise JoinRefused(AGENT_ROLE)


def check_member(db: Any, workspace_id: Any, kind: str, member_id: int, role: str) -> None:
    """``JoinRefused`` unless this person or agent may join a room of this workspace in ``role``."""
    check_role(kind, role)
    if kind == MENTION_AGENT:
        check_agent(db, workspace_id, member_id)
    else:
        check_person(db, workspace_id, member_id)


def check_limits(members: int, agents: int) -> None:
    """``JoinRefused`` when a room of ``members`` members, ``agents`` of them agents, is past a limit."""
    if members > config.ROOM_MAX_MEMBERS:
        raise JoinRefused(f"A room holds at most {config.ROOM_MAX_MEMBERS} members.")
    if agents > config.ROOM_MAX_AGENT_MEMBERS:
        raise JoinRefused(f"A room holds at most {config.ROOM_MAX_AGENT_MEMBERS} agents.")


__all__ = [
    "AGENT_ROLE",
    "JoinRefused",
    "NOT_AN_AGENT_HERE",
    "NOT_IN_WORKSPACE",
    "ONE_PERSON_EDITION",
    "SESSION_AGENT",
    "UNKNOWN_ROLE",
    "check_agent",
    "check_limits",
    "check_member",
    "check_person",
    "check_role",
]
