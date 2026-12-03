"""A list of scheduled tasks or Watches, with the room rule in its query (PRD-289 §5.11).

The rule is ``services.rooms.later_work``'s, applied by the database so a page, its order and its ``total`` all
come from one predicate (a page filtered after its ``LIMIT`` came back short, and its ``total`` counted rows the
reader could not see):

* **in a room's turn**, live or later: that room's rows alone (``origin_chat_id`` is the turn's room);
* **anywhere else**: a row that is no room's, as before; and a room's row only when the reader is an active
  member of that room, in any room role, and still active in the workspace (its owner, an active member of it,
  or, on an edition with one person, that person). With no reader, no room's row.

A row is a room's when the server marked it so (a task's payload key ``origin_room``; a Watch's first lineage
entry carrying ``origin_room: true``) or when its origin chat is a room of its workspace.

The extra cost for a row that is no room's: a JSON key read, and one primary-key probe of ``chats`` when the row
names an origin chat; a row with no origin chat probes nothing.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from sqlalchemy import text

from core import editions
from core.models.rooms import CHAT_KIND_ROOM
from core.security.room_turn import current_room_turn

# The workspace's scheduled tasks as the reader may see them, newest first; the agent (creator or target) and the
# status filter only when given. PRD-268 K8: a follow-up (deliver_as :follow_up) is its person's own, so neither the
# list nor its total carries one.
TASKS_LIST_SQL = text("""
    SELECT t.*, ca.name AS creator_name, ta.name AS target_name
    FROM agent_scheduled_tasks t
    LEFT JOIN agents ca ON ca.id = t.created_by_agent_id
    LEFT JOIN agents ta ON ta.id = t.target_agent_id
    WHERE t.workspace_id = :ws_id AND t.deliver_as <> :follow_up
      AND (CAST(:agent_id AS INTEGER) IS NULL OR t.created_by_agent_id = :agent_id OR t.target_agent_id = :agent_id)
      AND (CAST(:status AS VARCHAR) IS NULL OR t.status = :status)
      AND ((CAST(:turn_room AS uuid) IS NOT NULL AND t.origin_chat_id = CAST(:turn_room AS uuid))
        OR (CAST(:turn_room AS uuid) IS NULL AND (
              ((t.payload -> 'origin_room') IS NULL
               AND NOT EXISTS (SELECT 1 FROM chats rc WHERE rc.id = t.origin_chat_id
                                 AND rc.workspace_id = t.workspace_id AND rc.kind = :room_kind))
              OR EXISTS (SELECT 1 FROM chats rc JOIN chat_members rm ON rm.chat_id = rc.id
                          WHERE rc.id = t.origin_chat_id AND rc.workspace_id = t.workspace_id
                            AND rc.kind = :room_kind AND rm.user_id = CAST(:reader AS INTEGER)
                            AND rm.left_at IS NULL
                            AND (CAST(:one_person AS BOOLEAN)
                                 OR EXISTS (SELECT 1 FROM workspaces w WHERE w.id = rc.workspace_id
                                              AND w.owner_id = CAST(:reader AS INTEGER))
                                 OR EXISTS (SELECT 1 FROM workspace_members wm
                                             WHERE wm.workspace_id = rc.workspace_id
                                               AND wm.user_id = CAST(:reader AS INTEGER)
                                               AND wm.is_active = true))))))
    ORDER BY t.created_at DESC
    LIMIT :limit OFFSET :offset
""")
TASKS_COUNT_SQL = text("""
    SELECT COUNT(*) FROM agent_scheduled_tasks t
    WHERE t.workspace_id = :ws_id AND t.deliver_as <> :follow_up
      AND (CAST(:agent_id AS INTEGER) IS NULL OR t.created_by_agent_id = :agent_id OR t.target_agent_id = :agent_id)
      AND (CAST(:status AS VARCHAR) IS NULL OR t.status = :status)
      AND ((CAST(:turn_room AS uuid) IS NOT NULL AND t.origin_chat_id = CAST(:turn_room AS uuid))
        OR (CAST(:turn_room AS uuid) IS NULL AND (
              ((t.payload -> 'origin_room') IS NULL
               AND NOT EXISTS (SELECT 1 FROM chats rc WHERE rc.id = t.origin_chat_id
                                 AND rc.workspace_id = t.workspace_id AND rc.kind = :room_kind))
              OR EXISTS (SELECT 1 FROM chats rc JOIN chat_members rm ON rm.chat_id = rc.id
                          WHERE rc.id = t.origin_chat_id AND rc.workspace_id = t.workspace_id
                            AND rc.kind = :room_kind AND rm.user_id = CAST(:reader AS INTEGER)
                            AND rm.left_at IS NULL
                            AND (CAST(:one_person AS BOOLEAN)
                                 OR EXISTS (SELECT 1 FROM workspaces w WHERE w.id = rc.workspace_id
                                              AND w.owner_id = CAST(:reader AS INTEGER))
                                 OR EXISTS (SELECT 1 FROM workspace_members wm
                                             WHERE wm.workspace_id = rc.workspace_id
                                               AND wm.user_id = CAST(:reader AS INTEGER)
                                               AND wm.is_active = true))))))
""")
# The same rule over the ``watches`` table, for ``WatchService.list_watches``.
_WATCHES_KEPT_SQL = """
    ((CAST(:turn_room AS uuid) IS NOT NULL AND watches.origin_chat_id = CAST(:turn_room AS uuid))
     OR (CAST(:turn_room AS uuid) IS NULL AND (
           ((CAST(watches.lineage AS jsonb) -> 0 -> 'origin_room') IS DISTINCT FROM CAST('true' AS jsonb)
            AND NOT EXISTS (SELECT 1 FROM chats rc WHERE rc.id = watches.origin_chat_id
                              AND rc.workspace_id = watches.workspace_id AND rc.kind = :room_kind))
           OR EXISTS (SELECT 1 FROM chats rc JOIN chat_members rm ON rm.chat_id = rc.id
                       WHERE rc.id = watches.origin_chat_id AND rc.workspace_id = watches.workspace_id
                         AND rc.kind = :room_kind AND rm.user_id = CAST(:reader AS INTEGER)
                         AND rm.left_at IS NULL
                         AND (CAST(:one_person AS BOOLEAN)
                              OR EXISTS (SELECT 1 FROM workspaces w WHERE w.id = rc.workspace_id
                                           AND w.owner_id = CAST(:reader AS INTEGER))
                              OR EXISTS (SELECT 1 FROM workspace_members wm
                                          WHERE wm.workspace_id = rc.workspace_id
                                            AND wm.user_id = CAST(:reader AS INTEGER)
                                            AND wm.is_active = true))))))
"""
# A Watch that is no room's, for every reader and on every turn (the first branch of the rule above): it carries no
# server room mark and its origin chat is no room of its workspace. Fleet state counts these alone
# (``services.fleet_state``).
_NO_ROOMS_WATCH_SQL = """
    ((CAST(watches.lineage AS jsonb) -> 0 -> 'origin_room') IS DISTINCT FROM CAST('true' AS jsonb)
     AND NOT EXISTS (SELECT 1 FROM chats rc WHERE rc.id = watches.origin_chat_id
                       AND rc.workspace_id = watches.workspace_id AND rc.kind = :room_kind))
"""


def kept_params(reader_id: Optional[int]) -> Dict[str, Any]:
    """The room rule's parameters for one list: the room of the turn running now (None outside a room's turn),
    the reader (None: no person), the edition."""
    turn = current_room_turn()
    return {"turn_room": str(turn.room_id) if turn is not None else None,
            "reader": int(reader_id) if reader_id else None,
            "one_person": not editions.current().multi_person, "room_kind": CHAT_KIND_ROOM}


def watches_kept(reader_id: Optional[int]) -> Any:
    """The room rule as a filter on ``watches`` (``WatchService.list_watches``'s ``kept``)."""
    return text(_WATCHES_KEPT_SQL).bindparams(**kept_params(reader_id))


def no_rooms_watch() -> Any:
    """A filter on ``watches`` that leaves out every room's Watch, whoever reads and on whatever turn."""
    return text(_NO_ROOMS_WATCH_SQL).bindparams(room_kind=CHAT_KIND_ROOM)


__all__ = ["TASKS_COUNT_SQL", "TASKS_LIST_SQL", "kept_params", "no_rooms_watch", "watches_kept"]
