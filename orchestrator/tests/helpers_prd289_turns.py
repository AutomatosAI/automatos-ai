"""Shared stand-ins for the PRD-289 Wave 1 agent-turn tests (``test_prd289_w1_room_turns*.py``).

The turns run through the real route, producer and room write path (``api/rooms_turns.py``,
``services.rooms.turns``, ``services.rooms.messages``) on the ``world`` of ``tests/helpers_prd289_rooms.py``.
Two things stand in:

* the producer's own session is the test's (``Kept``: it cannot close it), so its writes stay in the
  test's transaction;
* the agent: ``FakeAgent`` is ``StreamingChatService`` for the turn, with the same entry point and the same
  reply-id wrapper (``consumers.chatbot.reply_id.says_its_replys_id``). It records each call (its
  arguments and the room mark it ran under) and answers by its agent's script: answer (the default),
  ``RAISE`` (a failure outside the service's own catch), ``NOTE`` (the service's own catch: its note), or
  a callable run with the session before it answers (a change made while the turn runs).
"""
from __future__ import annotations

import json
from types import SimpleNamespace as NS
from typing import Any, Callable, Dict, List, Mapping, Tuple

import pytest
from sqlalchemy import text

from consumers.chatbot.reply_id import says_its_replys_id
from consumers.chatbot.service import ChatService
from consumers.chatbot.streaming import get_streaming_handler
from consumers.chatbot.turn_errors import TurnError
from consumers.chatbot.turn_notes import save_turn_note
from core.security.room_turn import current_room_turn
from services.rooms import members
from tests.helpers_prd289_rooms import agent, settle

RAISE = "raise"
NOTE = "note"
SERVICE_NOTE = TurnError("turn_failed", "The model did not answer.")


class Kept:
    """The test's session, for the producer: everything but ``close``."""

    def __init__(self, db: Any) -> None:
        self._db = db

    def __getattr__(self, name: str) -> Any:
        return getattr(self._db, name)

    def close(self) -> None:
        return None


class FakeAgent:
    """``StreamingChatService`` for one turn: records the call, then follows its agent's script."""

    def __init__(self, db: Any, workspace_id: str, calls: List[Dict[str, Any]], script: Mapping[int, Any]) -> None:
        self.db, self.workspace_id = db, workspace_id
        self.chat_service = ChatService(db)
        self.streaming_handler = get_streaming_handler()
        self._calls, self._script = calls, script

    async def stream_response_with_agent(self, *, chat_id: str, messages: List[Dict[str, Any]], agent_id: int,
                                         user_id: int, is_super_admin: bool = False, **_: Any):
        self._calls.append({"chat_id": chat_id, "messages": messages, "agent_id": agent_id, "user_id": user_id,
                            "is_super_admin": is_super_admin, "mark": current_room_turn()})
        async for chunk in self._scoped(chat_id, agent_id):
            yield chunk

    @says_its_replys_id
    async def _scoped(self, chat_id: str, agent_id: int):
        step = self._script.get(agent_id)
        if callable(step):
            step(self.db)
        if step == RAISE:
            raise RuntimeError("the model is down")
        yield self.streaming_handler.format_aisdk_chat_id(chat_id)
        if step == NOTE:
            yield self.streaming_handler.format_aisdk_error(SERVICE_NOTE.message, code=SERVICE_NOTE.code)
            save_turn_note(self.chat_service, chat_id, self.workspace_id, SERVICE_NOTE)
            return
        yield self.streaming_handler.format_aisdk_text(f"answer from {agent_id}")
        yield self.streaming_handler.format_aisdk_finish()
        self.chat_service.save_message(chat_id=chat_id, role="assistant", workspace_id=self.workspace_id,
                                       parts=[{"type": "text", "text": f"answer from {agent_id}"}], context_trace={})


@pytest.fixture
def turns(world, monkeypatch) -> NS:
    """The turns' session is the test's; each agent is a ``FakeAgent``. ``.calls`` records every turn;
    ``.script`` (agent id: step) sets how each answers."""
    calls: List[Dict[str, Any]] = []
    script: Dict[int, Any] = {}
    monkeypatch.setattr("services.rooms.turns.SessionLocal", lambda: Kept(world.db))
    monkeypatch.setattr("services.rooms.turns.streaming_service",
                        lambda db, workspace_id: FakeAgent(db, workspace_id, calls, script))
    return NS(calls=calls, script=script)


def more_agents(world, *names: str) -> List[int]:
    """Agents of ``home`` added to ``world.room``, in order."""
    ids = [agent(world.db, world.home, name) for name in names]
    for agent_id in ids:
        members.add_member(world.db, world.room, agent_id=agent_id, added_by_user_id=world.ed.pk)
    settle(world.db)
    return ids


def mentions_of(*agent_ids: int) -> List[Dict[str, Any]]:
    return [{"type": "agent", "id": agent_id} for agent_id in agent_ids]


def frames(body: str) -> List[Tuple[str, Any]]:
    """The stream's frames as ``(prefix, payload)``, in order."""
    shown = []
    for line in body.splitlines():
        if line:
            prefix, _, payload = line.partition(":")
            shown.append((prefix, json.loads(payload)))
    return shown


def data_frames(body: str, kind: str) -> List[Mapping[str, Any]]:
    return [payload for prefix, payload in frames(body) if prefix == "d" and payload.get("type") == kind]


def agents_rows(world) -> List[Any]:
    """The agents' messages in the room, oldest first."""
    return world.db.execute(text(
        "SELECT id, author_agent_id, author_user_id, reply_to_message_id, role, parts, source FROM messages "
        "WHERE chat_id = :c AND author_agent_id IS NOT NULL ORDER BY created_at, id"), {"c": world.room.id}).all()


def persons_message_id(world) -> str:
    return str(world.db.execute(text("SELECT id FROM messages WHERE chat_id = :c AND author_user_id IS NOT NULL "
                                     "ORDER BY created_at DESC LIMIT 1"), {"c": world.room.id}).scalar_one())


def remove_agent(agent_id: int, room_id: Any) -> Callable[[Any], None]:
    """A step: ``agent_id`` leaves the room while an earlier agent's turn runs."""
    def _step(db: Any) -> None:
        members.mark_left(db, room_id, agent_id=agent_id)
        db.commit()
    return _step


__all__ = ["FakeAgent", "Kept", "NOTE", "RAISE", "SERVICE_NOTE", "agents_rows", "data_frames", "frames",
           "mentions_of", "more_agents", "persons_message_id", "remove_agent", "turns"]
