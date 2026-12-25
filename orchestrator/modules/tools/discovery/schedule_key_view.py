"""PRD-299 US-301 (scheduling): what a server key's turn reads of the workspace's scheduled work.

``platform_list_scheduled_tasks`` and ``platform_get_schedule`` already answer a caller with no person without
a person's follow-ups (``deliver_as = 'follow_up'``, PRD-268 K8) and without a room's tasks
(``services.rooms.listed`` and ``services.rooms.later_work.kept_rows``: with no reader, no room's row). A key has
no person, so it reads them so too. On a server key's turn the two answers also leave out:

- **who made a scheduled task** (``created_by_user_id``): a person's id, which no key reads;
- **the text a failed run stored** (``last_error``): an exception's own words, which can carry what a store, a
  model provider or an outside service answered. A row that holds one says a run failed, in ``RUN_FAILED``, and
  no more. The column is written when a run fails and is not cleared by a later run, so the sentence says that
  a run failed, not that the last one did. The calendar's note on a task that was skipped (``schedule_note``) is
  that column too, and reads the same;
- **an agent's name**, unless the key also holds ``agents:read``: an agent's name is the agents category's, as
  the agent ranking and the agent check give it (``analytics_key_reads``, ``governance_key_view``). A listed
  task is given without ``TASK_AGENT_NAMES`` and a calendar entry without ``ENTRY_AGENT_NAME``; an agent's id
  stays. The list's ``agent_name`` filter is refused with ``NAME_FILTER_NEEDS_AGENTS_READ`` before any agent is
  looked up, so the refusal is the same whether or not an agent carries the name;
- on the calendar, **each kind of entry whose category the key does not read** (``ENTRY_SCOPE``): an agent's
  routine is the agents category's, a Playbook's timer the Playbooks', a Mission's deadline the Missions', a
  ticket's deadline the board's and a social post the Socials'. A scheduled task needs ``scheduling:read``
  alone. A kind the map does not name is left out.

A key reads one page of tasks, the service's own (``ScheduledTaskService.list_tasks``), with the total that
counts them all. What a task says it does (its description, its ticket's title, priority and tags, and its
schedule) is the workspace's own record, read as stored, as every member reads it on the Command Center.

Pure: each answer is a new one, built from the one given. Any other turn reads both answers as they are.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Mapping, Optional

from core.auth.scopes import AGENTS_READ, MISSIONS_READ, PLAYBOOKS_READ, SCHEDULING_READ, SOCIALS_READ, TASKS_READ

CREATOR_FIELD = "created_by_user_id"
ERROR_FIELD = "last_error"
RUN_FAILED = "A run of this scheduled task failed."
TASKS_FIELD = "tasks"
TASK_AGENT_NAMES = ("creator_agent", "target_agent")  # a listed task's agents, by name
ENTRY_AGENT_NAME = "agent_name"  # a calendar entry's agent, by name
TASK_KIND, NOTE_FIELD = "task", "schedule_note"  # a calendar entry's kind, and why it did not run
NAME_FILTER = "agent_name"  # the list's filter by an agent's name
NAME_FILTER_NEEDS_AGENTS_READ = "Filtering scheduled tasks by an agent's name needs the agents:read scope."
KIND_FIELD = "type"
# Each kind of entry ``services.activity_service.ActivityService.get_schedule`` lists, by its ``type``, and the
# scope a key holds to read it.
ENTRY_SCOPE: Mapping[str, str] = MappingProxyType({
    "routine": AGENTS_READ,  # an agent's heartbeat routine
    "recipe": PLAYBOOKS_READ,  # a Playbook's timer
    "mission": MISSIONS_READ,  # a Mission's deadline
    "task_due": TASKS_READ,  # a ticket's deadline
    "social": SOCIALS_READ,  # a social post still to go out
    TASK_KIND: SCHEDULING_READ,  # a scheduled task (services.activity_scheduled_task_items)
})


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _names_agents() -> bool:
    """Whether this turn reads an agent's name: any turn but a server key's, and a server key's whose key
    also holds ``agents:read``."""
    from core.security.surface import key_reads

    return not _server_key_turn() or key_reads(AGENTS_READ)


def name_filter_refused(params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The list's answer when this turn may not filter by an agent's name (a server key's turn without
    ``agents:read`` that names one); None when it may, or names none."""
    if not params.get(NAME_FILTER) or _names_agents():
        return None
    return {"success": False, "error": NAME_FILTER_NEEDS_AGENTS_READ}


def _without(row: Mapping[str, Any], names: Iterable[str]) -> Dict[str, Any]:
    left_out = frozenset(names)
    return {key: value for key, value in row.items() if key not in left_out}


def _task_seen(task: Mapping[str, Any], named: bool) -> Dict[str, Any]:
    """One scheduled task as a key reads it: no creator, a stored error as ``RUN_FAILED``, and its agents'
    names only when ``named``."""
    seen = _without(task, (CREATOR_FIELD,) if named else (CREATOR_FIELD, *TASK_AGENT_NAMES))
    return {**seen, ERROR_FIELD: RUN_FAILED} if task.get(ERROR_FIELD) else seen


def tasks_as_a_key_reads_them(answer: Any) -> Any:
    """``platform_list_scheduled_tasks``'s answer as a server key's turn reads it (see the module); any other
    turn's, as it is."""
    if not _server_key_turn() or not isinstance(answer, Mapping) or not isinstance(answer.get(TASKS_FIELD), list):
        return answer
    named = _names_agents()
    return {**answer, TASKS_FIELD: [_task_seen(task, named) for task in answer[TASKS_FIELD]
                                    if isinstance(task, Mapping)]}


def a_key_reads_the_kind(kind: Any) -> bool:
    """Whether this server key's turn reads a calendar entry of ``kind``: its key holds the kind's scope
    (``ENTRY_SCOPE``). A kind the map does not name is never read."""
    from core.security.surface import key_reads

    scope = ENTRY_SCOPE.get(kind) if isinstance(kind, str) else None
    return scope is not None and key_reads(scope)


def _entry_seen(item: Mapping[str, Any], named: bool) -> Dict[str, Any]:
    """One calendar entry as a key reads it: a skipped task's stored reason as ``RUN_FAILED``, and an agent's name
    only when ``named``."""
    seen = dict(item) if named else _without(item, (ENTRY_AGENT_NAME,))
    return {**seen, NOTE_FIELD: RUN_FAILED} if item.get(KIND_FIELD) == TASK_KIND and item.get(NOTE_FIELD) else seen


def schedule_as_a_key_reads_it(items: Iterable[Any]) -> List[Any]:
    """``platform_get_schedule``'s entries as a server key's turn reads them: each kind only under its scope, a
    task's stored reason as one sentence and an agent's name only with ``agents:read``; any other turn's, all of
    them, in their order."""
    found = list(items)
    if not _server_key_turn():
        return found
    named = _names_agents()
    return [_entry_seen(item, named) for item in found
            if isinstance(item, Mapping) and a_key_reads_the_kind(item.get(KIND_FIELD))]


__all__ = ["ENTRY_AGENT_NAME", "ENTRY_SCOPE", "NAME_FILTER_NEEDS_AGENTS_READ", "RUN_FAILED", "TASK_AGENT_NAMES",
           "a_key_reads_the_kind", "name_filter_refused", "schedule_as_a_key_reads_it", "tasks_as_a_key_reads_them"]
