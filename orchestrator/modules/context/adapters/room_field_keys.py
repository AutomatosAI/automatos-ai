"""PRD-289 Wave 3: how a room's field entry is told apart from a Mission's, in the one field collection.

A Mission's pattern carries ``field_id`` (its Mission's field) and, once its Mission ends, ``workspace_id``
(the workspace-wide recall, PRD-166 S1). A room's entry carries neither. It carries ``room_id`` (the room's
chat id: the field's owner) and ``room_workspace_id`` (the room's workspace, read only to erase, export or
move a whole workspace). So every read that names a field by its id, or spans a workspace by
``workspace_id`` (the tools outside a room, the Mission field's view and its inspector, workspace recall, the
promotion to durable memory, the field digest, scoped compaction, the orphan sweep, the archive), matches no
room's entry by construction: none of them can name it. Only a filter on ``room_id`` reads a room's field.

Kept apart from ``vector_field`` (which imports it for the workspace erase) so neither imports the other.
"""
from __future__ import annotations

from core.qdrant import FieldCondition, Filter, MatchValue

ROOM_KEY = "room_id"
ROOM_WORKSPACE_KEY = "room_workspace_id"
# The payload keys an entry's provenance adds; never ``field_id``, ``workspace_id`` or ``subject_id``.
KIND_KEY = "kind"
MESSAGE_KEY = "message_id"
# The person whose turn wrote the entry (the room mark's asker), read to erase that person's entries.
ASKER_KEY = "asker_id"


def room_filter(room_id: str) -> Filter:
    """Every entry of one room's field."""
    return Filter(must=[FieldCondition(key=ROOM_KEY, match=MatchValue(value=str(room_id)))])


def rooms_of_workspace_filter(workspace_id: str) -> Filter:
    """Every entry of every room's field in one workspace (its erase, export and move only)."""
    return Filter(must=[FieldCondition(key=ROOM_WORKSPACE_KEY, match=MatchValue(value=str(workspace_id)))])


def asked_by_filter(workspace_id: str, asker_id: int) -> Filter:
    """Every room entry of one workspace that one person's turns wrote (their erasure only)."""
    return Filter(must=[FieldCondition(key=ROOM_WORKSPACE_KEY, match=MatchValue(value=str(workspace_id))),
                        FieldCondition(key=ASKER_KEY, match=MatchValue(value=int(asker_id)))])


__all__ = ["ASKER_KEY", "KIND_KEY", "MESSAGE_KEY", "ROOM_KEY", "ROOM_WORKSPACE_KEY", "asked_by_filter", "room_filter",
           "rooms_of_workspace_filter"]
