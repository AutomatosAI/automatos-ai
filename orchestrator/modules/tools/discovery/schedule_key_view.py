"""PRD-299 US-301 (scheduling): what a server key's turn reads of the workspace's scheduled work.

``platform_list_scheduled_tasks`` and ``platform_get_schedule`` already answer a caller with no person without
a person's follow-ups (``deliver_as = 'follow_up'``, PRD-268 K8) and without a room's tasks
(``services.rooms.listed`` and ``services.rooms.later_work.kept_rows``: with no reader, no room's row). A key has
no person, so it reads them so too. On a server key's turn the two answers also leave out:

- **who made a scheduled task** (``created_by_user_id``): a person's id, which no key reads;
- **the text a failed run stored** (``last_error``): an exception's own words, which can carry what a store, a
  model provider or an outside service answered. A row that holds one says a run failed, in ``RUN_FAILED``, and
  no more. The column is written when a run fails and is not cleared by a later run, so the sentence says that
  a run failed, not that the last one did;
- **more than ``KEY_TASKS_PAGE`` tasks** to a page;
- on the calendar, **each kind of entry whose category the key does not read** (``ENTRY_SCOPE``): an agent's
  routine is the agents category's, a Playbook's timer the Playbooks', a Mission's deadline the Missions', a
  ticket's deadline the board's and a social post the Socials'. A scheduled task needs ``scheduling:read``
  alone. A kind the map does not name is left out.

What a task says it does (its description, its ticket's title, priority and tags, its agents' names and its
schedule) is the workspace's own record, read as stored, as every member reads it on the Command Centre.

Pure: each answer is a new one, built from the one given. Any other turn reads both answers as they are.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Mapping

from core.auth.scopes import AGENTS_READ, MISSIONS_READ, PLAYBOOKS_READ, SCHEDULING_READ, SOCIALS_READ, TASKS_READ

CREATOR_FIELD = "created_by_user_id"
ERROR_FIELD = "last_error"
RUN_FAILED = "A run of this scheduled task failed."
TASKS_FIELD = "tasks"
KEY_TASKS_PAGE = 20
KIND_FIELD = "type"
# Each kind of entry ``services.activity_service.ActivityService.get_schedule`` lists, by its ``type``, and the
# scope a key holds to read it.
ENTRY_SCOPE: Mapping[str, str] = MappingProxyType({
    "routine": AGENTS_READ,  # an agent's heartbeat routine
    "recipe": PLAYBOOKS_READ,  # a Playbook's timer
    "mission": MISSIONS_READ,  # a Mission's deadline
    "task_due": TASKS_READ,  # a ticket's deadline
    "social": SOCIALS_READ,  # a social post still to go out
    "task": SCHEDULING_READ,  # a scheduled task (services.activity_scheduled_task_items)
})


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def page_for_a_key() -> Dict[str, int]:
    """The list's page bound on a server key's turn (``KEY_TASKS_PAGE``); nothing on any other turn, which keeps
    the service's own."""
    return {"limit": KEY_TASKS_PAGE} if _server_key_turn() else {}


def _task_seen(task: Mapping[str, Any]) -> Dict[str, Any]:
    """One scheduled task as a key reads it: no creator, and a stored error as ``RUN_FAILED``."""
    seen = {key: value for key, value in task.items() if key != CREATOR_FIELD}
    return {**seen, ERROR_FIELD: RUN_FAILED} if task.get(ERROR_FIELD) else seen


def tasks_as_a_key_reads_them(answer: Any) -> Any:
    """``platform_list_scheduled_tasks``'s answer as a server key's turn reads it (see the module); any other
    turn's, as it is."""
    if not _server_key_turn() or not isinstance(answer, Mapping) or not isinstance(answer.get(TASKS_FIELD), list):
        return answer
    rows = [_task_seen(task) for task in answer[TASKS_FIELD] if isinstance(task, Mapping)]
    return {**answer, TASKS_FIELD: rows[:KEY_TASKS_PAGE]}


def a_key_reads_the_kind(kind: Any) -> bool:
    """Whether this server key's turn reads a calendar entry of ``kind``: its key holds the kind's scope
    (``ENTRY_SCOPE``). A kind the map does not name is never read."""
    from core.security.surface import key_reads

    scope = ENTRY_SCOPE.get(kind) if isinstance(kind, str) else None
    return scope is not None and key_reads(scope)


def schedule_as_a_key_reads_it(items: Iterable[Any]) -> List[Any]:
    """``platform_get_schedule``'s entries as a server key's turn reads them: each kind only under its scope; any
    other turn's, all of them, in their order."""
    found = list(items)
    if not _server_key_turn():
        return found
    return [item for item in found if isinstance(item, Mapping) and a_key_reads_the_kind(item.get(KIND_FIELD))]


__all__ = ["ENTRY_SCOPE", "KEY_TASKS_PAGE", "RUN_FAILED", "a_key_reads_the_kind", "page_for_a_key",
           "schedule_as_a_key_reads_it", "tasks_as_a_key_reads_them"]
