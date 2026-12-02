"""Rooms: a chat with members, people and agents (PRD-289).

- ``access``: the one place that decides who may open a chat, for the personal routes (``/api/chat``)
  and for the room routes (``/api/rooms``).
- ``members``: a room's members, read and written.
- ``messages``: the one write path for a message in a room, with its author.

A room's event on the workspace's stream is ``services.board_events.notify_room_event``.

The schema is ``core.models.rooms``. Nothing here checks a limit or a permission of the role table:
the routes do.
"""
