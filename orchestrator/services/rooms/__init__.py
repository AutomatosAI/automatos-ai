"""Rooms: a chat with members, people and agents (PRD-289).

- ``access``: the one place that decides who may open a chat, for the personal routes (``/api/chat``)
  and for the room routes (``/api/rooms``).
- ``members``: a room's members, read and written.
- ``messages``: the one write path for a message in a room, with its author.
- ``roster``: a room's members as shown and counted (people still active in the workspace, and agents).
- ``eligibility``: who may join a room, and the member limits.
- ``manage``: making a room, adding and removing members, leaving, renaming, deleting (``/api/rooms``).
- ``reads``, ``views``: what the room routes read, and the shapes they answer.
- ``mentions``: who a room message may mention (members only; a mention is data, never text).
- ``field``, ``field_turn``, ``field_erasure``: the room's shared field (Wave 3): its store and mark, what one
  turn may keep in it, and its clearing when a person is erased.

A room's event on the workspace's stream is ``services.board_events.notify_room_event``.

The schema is ``core.models.rooms``. Nothing here checks a limit or a permission of the role table:
the routes do.
"""
