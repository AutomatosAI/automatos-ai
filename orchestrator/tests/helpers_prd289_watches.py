"""Shared fixtures for the PRD-289 room Watch tests (``test_prd289_room_watches_*``).

They run on the room ``world`` (``tests/helpers_prd289_rooms.py``): Ed (an editor) made the room ``Launch``,
Vic (a viewer) and the agent Scout are members of it. A ticket is a ``board_tasks`` row of a workspace; a Watch
is made as the service makes one (``WatchService.create_watch``), a room's as ``room_watches`` keeps it.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS
from typing import Any, Optional

import pytest
from sqlalchemy import text

TITLE = "Watch: Launch checklist"
CRITERIA = "The launch checklist is complete, signed off by legal."


def ticket(world, workspace=None, status: str = "assigned") -> int:
    """A board ticket on ``workspace``'s board (``world.home``); its id."""
    from core.models.core import BoardTask

    row = BoardTask(workspace_id=workspace or world.home, title="Launch checklist", status=status, priority="low",
                    description=CRITERIA)
    world.db.add(row)
    world.db.flush()
    return row.id


def a_watch(world, ticket_id: int, *, origin: Any = None, created_by: Optional[str] = None,
            agent: Optional[int] = None, rooms: bool = True, policy: str = "run_and_report") -> Any:
    """A Watch on ``ticket_id``; with ``rooms``, kept as a room's (``services.rooms.watches.kept_as_the_rooms``)."""
    from services.rooms.watches import kept_as_the_rooms
    from services.watch_service import WatchService

    watch = WatchService.create_watch(
        world.db, workspace_id=world.home, watch_type="board_task", target_type="board_task",
        target_id=str(ticket_id), title=TITLE, created_by=created_by or world.ed.clerk_id,
        owner_agent_id=agent or world.scout, origin_chat_id=origin, success_criteria=CRITERIA, policy=policy,
        action_budget=0 if rooms else 2)
    if rooms:
        kept_as_the_rooms(world.db, watch.id)
    return watch


def a_rooms_watch(world, ticket_id: Optional[int] = None, **kwargs: Any) -> Any:
    """A Watch set in ``world.room`` for Ed, kept by Scout."""
    return a_watch(world, ticket_id or ticket(world), origin=world.room.id, **kwargs)


@pytest.fixture
def heard(monkeypatch):
    """The bell (every ``NotificationDispatcher.dispatch``, which also sends push, Telegram and Slack), chat and
    room events and the owner's notice, recorded instead of sent; and each room post with the mark it was made
    under (the post itself is real)."""
    import services.board_events as board_events
    import services.notification_events.auto_message as auto_message
    import services.rooms.background as background
    from core.security.room_turn import current_room_turn
    from core.services.notification_dispatcher import NotificationDispatcher

    said = NS(bells=[], posts=[])

    async def _bell(self, **kwargs):
        said.bells.append(kwargs)

    real_post = background.post_into_room

    def _post(db, room, **kwargs):
        said.posts.append((room.id, kwargs.get("author_agent_id"), current_room_turn()))
        return real_post(db, room, **kwargs)

    monkeypatch.setattr(NotificationDispatcher, "dispatch", _bell)
    monkeypatch.setattr(background, "post_into_room", _post)
    monkeypatch.setattr(board_events, "notify_chat_event", lambda db, **kw: None)
    monkeypatch.setattr(board_events, "notify_room_event", lambda db, **kw: None)
    monkeypatch.setattr(auto_message, "announce", lambda message, source: None)
    return said


def room_lines(world, room=None) -> list:
    """The room's messages, oldest first: (author agent, text)."""
    world.db.expire_all()
    rows = world.db.execute(text("SELECT author_agent_id, parts FROM messages WHERE chat_id = :c ORDER BY id"),
                            {"c": (room or world.room).id}).fetchall()
    return [(row.author_agent_id, row.parts[0]["text"]) for row in rows]


def watches(world) -> int:
    return world.db.execute(text("SELECT count(*) FROM watches WHERE workspace_id = CAST(:w AS uuid)"),
                            {"w": str(world.home)}).scalar_one()


def no_clerk_person(world, role: str = "editor") -> NS:
    """A person with no Clerk id, as the local edition's: a ``role`` member of ``world.home``."""
    tag = uuid.uuid4().hex[:12]
    email = f"prd289-local-{tag}@example.invalid"
    pk = world.db.execute(text("INSERT INTO users (username, email, name, is_active) VALUES (:u, :e, 'Lo', true) "
                               "RETURNING id"), {"u": f"prd289-local-{tag}", "e": email}).scalar_one()
    world.db.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                          "VALUES (CAST(:ws AS uuid), :uid, :role, true)"),
                     {"ws": str(world.home), "uid": pk, "role": role})
    return NS(pk=pk, email=email, clerk_id=None, workspace_id=world.home)


__all__ = ["CRITERIA", "TITLE", "a_rooms_watch", "a_watch", "heard", "no_clerk_person", "room_lines", "ticket",
           "watches"]
