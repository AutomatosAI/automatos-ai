"""A post that mentions agents, and Stop (PRD-289 Wave 1, §5.3, US-105).

``POST /api/rooms/{room_id}/messages`` (``api/rooms.py``) keeps its answer for a message that mentions no
agent: the saved message (201 JSON). A message that mentions agents (as data: ``@name`` typed as text
starts nothing) is checked here before anything is saved:

* the caller may run agents (``agents:execute``), or 403 with a sentence that says so;
* it mentions at most ``ROOM_MAX_MENTIONS_PER_MESSAGE`` agents, each of which can answer now (an active
  agent of the workspace, not a session agent), or 422 (``services.rooms.mentions.agents_to_answer``);
  membership of the room is ``room_mentions``' check, made before these.

Then the message is saved and its room event committed, and the answer is the agents' turns as a stream
(``services.rooms.turns``), status 200, ``text/plain; charset=utf-8``, the frames ``POST /api/chat`` sends
(``services.chat_turns.run_detached_turn``), with ``X-Room-Message-Id`` naming the saved message. Before
each agent's frames comes a ``room-turn`` data frame, ``{agentId, agentName, replyTo}``. A post's turns run
under their own key in the turn registry (``services.rooms.in_flight.post_key``: the room's id and the
message's), so two posts in one room are stopped apart.

``POST /api/rooms/{room_id}/cancel`` (``stop_post``) stops one post's turns: the body names the person's
message, ``{"messageId"}``. The message must be this room's (404); the caller its author or the room's
owner (403 for anyone else who may post). It cancels only a post whose turns are in flight, so no cancel
marker is ever left to stop a later post; ``{"cancelled": <bool>}``.
"""
from __future__ import annotations

from typing import Any, AsyncIterator, Callable, Mapping, Optional, Sequence

import anyio
from fastapi import HTTPException, status
from fastapi.responses import StreamingResponse

from core.auth.workspace_permission import workspace_permission_granted
from core.models.core import Message
from core.models.rooms import MEMBER_ROLE_OWNER
from services.chat_turns import get_turn_registry, run_detached_turn
from services.rooms.in_flight import post_key, room_in_flight
from services.rooms.mentions import agents_to_answer, mentioned_agents
from services.rooms.roster import UNNAMED_AGENT, names_of
from services.rooms.turns import AgentCall, Progress, RoomTurnPlan, Shown, after_the_turns, produce

RUN_AGENTS = "agents:execute"
NO_AGENTS_FOR_YOU = "You can post here, but your role in this workspace can't ask agents to answer."
MESSAGE_ID_HEADER = "X-Room-Message-Id"
NO_SUCH_MESSAGE = "Message not found"
ONLY_ITS_ASKER_OR_OWNER = "Only the person who asked, or the room's owner, can stop these replies."
STREAM_MEDIA_TYPE = "text/plain; charset=utf-8"


def checked_agents(db: Any, ctx: Any, room: Any, mentions: Optional[Sequence[Mapping[str, Any]]]) -> list:
    """The agents that answer the message, in the order mentioned; [] when it mentions none. 403 for a
    caller who may not run agents; ``MentionRefused`` (422) over the limit or for one that can't answer."""
    if not mentioned_agents(mentions):
        return []
    if not workspace_permission_granted(db, ctx, RUN_AGENTS):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=NO_AGENTS_FOR_YOU)
    return agents_to_answer(db, room, mentions)


def is_super_admin(ctx: Any) -> bool:
    """The asker's super-admin flag, as ``POST /api/chat`` reads it (``system_role`` only)."""
    from api.chat import _is_super_admin

    return _is_super_admin(ctx)


def turn_plan(db: Any, ctx: Any, room: Any, saved: Any, asker_id: int, agent_ids: Sequence[int]) -> RoomTurnPlan:
    """The turns' plain values: the room, the saved message, the asker and the agents, by id and name."""
    agent_names = names_of(db, [], list(agent_ids))[1]
    calls = tuple(AgentCall(agent_id=int(a), name=agent_names.get(a) or UNNAMED_AGENT) for a in agent_ids)
    return RoomTurnPlan(workspace_id=str(room.workspace_id), room_id=str(room.id), message_id=str(saved.id),
                        asker_id=int(asker_id), asker_is_super_admin=is_super_admin(ctx), agents=calls)


def turns_stream(plan: RoomTurnPlan, shown: Optional[Callable[[Progress], Shown]] = None,
                 whole: Optional[Callable[[AsyncIterator[str]], AsyncIterator[str]]] = None) -> StreamingResponse:
    """The agents' turns, detached from the request (it may end first), as the chat stream. ``shown``: what each
    agent's frames become, given the post's progress; ``whole``: what all of them become, a failure of the turns
    included (PRD-303: a product's stream, ``services.rooms.product_stream``); every frame as sent when None."""
    progress = Progress()
    each = shown(progress) if shown is not None else None

    def _produce() -> AsyncIterator[str]:
        frames = produce(plan, progress, shown=each)
        return whole(frames) if whole is not None else frames

    return StreamingResponse(
        run_detached_turn(chat_id=post_key(plan.room_id, plan.message_id), produce=_produce,
                          on_complete=after_the_turns(plan, progress)),
        media_type=STREAM_MEDIA_TYPE,
        headers={MESSAGE_ID_HEADER: plan.message_id},
    )


async def _cancel_in_flight(key: str) -> bool:
    registry = get_turn_registry()
    if not await registry.is_in_flight(key):
        return False
    return bool(await registry.request_cancel(key))


def stop_turns(key: str) -> bool:
    """Stop the post's turns under ``key`` (from a route's thread), only when they are in flight; True when
    they were reachable. Nothing in flight: False, and no cancel marker is left."""
    return bool(anyio.from_thread.run(_cancel_in_flight, key))


def stop_post(db: Any, opened: Any, message_id: Any) -> bool:
    """Stop the turns of the post ``message_id`` names in ``opened.room``, for its author or the room's owner:
    404 for a message of no post in this room, 403 for anyone else."""
    message = db.get(Message, message_id)
    if message is None or str(message.chat_id) != str(opened.room.id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NO_SUCH_MESSAGE)
    if message.author_user_id != opened.member.user_id and opened.member.role != MEMBER_ROLE_OWNER:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=ONLY_ITS_ASKER_OR_OWNER)
    return stop_turns(post_key(opened.room.id, message.id))


def turn_in_flight(room_id: str) -> bool:
    """Whether a post holds the room for an agent's turn now, in this process or any (from a route's thread)."""
    return room_in_flight(room_id) or bool(anyio.from_thread.run(get_turn_registry().is_in_flight, room_id))


__all__ = ["MESSAGE_ID_HEADER", "NO_AGENTS_FOR_YOU", "NO_SUCH_MESSAGE", "ONLY_ITS_ASKER_OR_OWNER", "RUN_AGENTS",
           "checked_agents", "is_super_admin", "stop_post", "stop_turns", "turn_in_flight", "turn_plan",
           "turns_stream"]
