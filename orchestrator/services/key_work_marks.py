"""PRD-300 §5.9: which server keys worded the work an agent is given.

A server key may word a ticket somebody else filed, and change a Playbook somebody else made (PRD-299). What an agent
then does on that work is the key's asking as much as theirs, so the work itself keeps the keys' principals
(``sdk:<key id>``): a ticket in its ``planning_data``, a Playbook in its ``changelog``. ``keys_behind_ticket`` and
``keys_behind_playbook`` read them, with the key that filed or made it; ``dashboard_run_asker`` then asks each one for
its scope. Every writer returns or sets a new value, never an edit in place, and leaves the commit to its caller.

Since 23 Dec 2026 the people who worded the work are kept beside the keys, so ``dashboard_run_asker`` asks each one
to be an owner or admin as well: a ticket's in ``planning_data`` (``WORDED_BY_PEOPLE``), a Playbook's in its
``changelog`` as ``person:<name>`` (``mark_playbook_changed_by``). A person is named as their ``users.id``, or as
the principal the call carried; one the server could not name is ``UNKNOWN_PERSON``, who is no manager. What the
server wrote there is kept whatever a person's edit of the field sends (``with_server_entries``).
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, FrozenSet, Iterable, Mapping

from core.auth.server_key_gate import API_KEY_FILER

WORDED_BY_KEYS = "worded_by_keys"  # in a ticket's planning_data: server-managed, kept across a person's edits
WORDED_BY_PEOPLE = "worded_by_people"  # the same, for the people who worded it
TICKET_WORDS = ("title", "description", "note")
PLAYBOOK_WORDS = ("name", "description", "steps", "template_definition", "inputs")
BY, AT, CHANGE = "by", "at", "change"
KEY_PREFIX, PERSON_PREFIX = "sdk:", "person:"
UNKNOWN_PERSON = "?"  # a person's edit the server could not name: never a manager
PERSON_EDIT = "edited"
MOST_NAMED = 50  # people named on one ticket; past it, another is UNKNOWN_PERSON: the ticket names no manager


def _keys(names: Iterable[Any]) -> FrozenSet[str]:
    return frozenset(name for name in names if isinstance(name, str) and name.startswith(KEY_PREFIX))


def words_the_ticket(params: Mapping[str, Any]) -> bool:
    """Whether a call's edit gives the ticket new words for its agent to read."""
    return any(params.get(field) not in (None, "") for field in TICKET_WORDS)


def mark_ticket_worded(task: Any, principal: str) -> None:
    """Keep ``principal`` among the keys that worded ``task``."""
    planning = task.planning_data if isinstance(task.planning_data, dict) else {}
    listed = planning.get(WORDED_BY_KEYS)
    named = _keys([*(listed if isinstance(listed, list) else []), principal])
    task.planning_data = {**planning, WORDED_BY_KEYS: sorted(named)}


def mark_playbook_changed(playbook: Any, principal: str, change: str) -> None:
    """Add the key's change to the Playbook's ``changelog``: once for each key and kind of change."""
    kept = playbook.changelog if isinstance(playbook.changelog, list) else []
    if any(isinstance(entry, dict) and (entry.get(BY), entry.get(CHANGE)) == (principal, change) for entry in kept):
        return
    entry = {BY: principal, CHANGE: change, AT: datetime.now(timezone.utc).isoformat()}
    playbook.changelog = [*kept, entry]


def _person(name: Any) -> str:
    text = str(name or "").strip()
    return text if text else UNKNOWN_PERSON


def mark_ticket_worded_by(task: Any, person: Any) -> None:
    """Keep ``person`` among the people who worded ``task``."""
    planning = task.planning_data if isinstance(task.planning_data, dict) else {}
    listed = planning.get(WORDED_BY_PEOPLE)
    kept = [str(name) for name in listed] if isinstance(listed, list) else []
    name = _person(person)
    added = name if name in kept or len(kept) < MOST_NAMED else UNKNOWN_PERSON
    named = [*kept, added]
    task.planning_data = {**planning, WORDED_BY_PEOPLE: sorted(set(named))}


def people_behind_ticket(task: Any) -> FrozenSet[str]:
    """The people who worded ``task`` since it was filed."""
    planning = task.planning_data if isinstance(task.planning_data, dict) else {}
    listed = planning.get(WORDED_BY_PEOPLE)
    return frozenset(_person(name) for name in listed) if isinstance(listed, list) else frozenset()


def words_the_playbook(fields: Mapping[str, Any]) -> bool:
    """Whether an edit gives the Playbook new words or steps for its agents to read."""
    return any(field in fields for field in PLAYBOOK_WORDS)


def mark_playbook_changed_by(playbook: Any, person: Any, change: str = PERSON_EDIT) -> None:
    """Add a person's change to the Playbook's ``changelog``, as a key's is (``mark_playbook_changed``)."""
    mark_playbook_changed(playbook, PERSON_PREFIX + _person(person), change)


def people_behind_playbook(playbook: Any) -> FrozenSet[str]:
    """The people who changed ``playbook``'s words or steps."""
    changes = playbook.changelog if isinstance(playbook.changelog, list) else []
    named = (str(entry.get(BY) or "") for entry in changes if isinstance(entry, dict))
    return frozenset(_person(name[len(PERSON_PREFIX):]) for name in named if name.startswith(PERSON_PREFIX))


def _the_servers(entry: Any) -> bool:
    return isinstance(entry, dict) and str(entry.get(BY) or "").startswith((KEY_PREFIX, PERSON_PREFIX))


def with_server_entries(existing: Any, incoming: Any) -> Any:
    """A ``changelog`` a person's edit sends, with every entry the server wrote kept and none it did not write
    standing in for one; ``incoming`` as it came when it is no list."""
    kept = [entry for entry in (existing if isinstance(existing, list) else []) if _the_servers(entry)]
    if not isinstance(incoming, list):
        return incoming if not kept else kept
    return [*(entry for entry in incoming if not _the_servers(entry)), *kept]


def playbook_edited_by(playbook: Any, before: Any, fields: Mapping[str, Any], person: Any) -> None:
    """A person's edit of ``playbook`` through a route, its ``fields`` already set: the ``changelog`` it sends keeps
    every entry the server wrote (``before`` is the changelog the edit found), and the person is named in it when
    the edit gives the Playbook new words or steps."""
    if "changelog" in fields:
        playbook.changelog = with_server_entries(before, fields["changelog"])
    if words_the_playbook(fields):
        mark_playbook_changed_by(playbook, person)


def keys_behind_ticket(task: Any) -> FrozenSet[str]:
    """The keys that worded ``task`` since it was filed, and the one that filed it."""
    planning = task.planning_data if isinstance(task.planning_data, dict) else {}
    listed = planning.get(WORDED_BY_KEYS)
    filer = [task.created_by_id] if task.created_by_type == API_KEY_FILER else []
    return _keys([*(listed if isinstance(listed, list) else []), *filer])


def keys_behind_playbook(playbook: Any) -> FrozenSet[str]:
    """The key that made ``playbook`` and the keys that changed it."""
    changes = playbook.changelog if isinstance(playbook.changelog, list) else []
    return _keys([playbook.created_by, *(entry.get(BY) for entry in changes if isinstance(entry, dict))])


__all__ = ["UNKNOWN_PERSON", "WORDED_BY_KEYS", "WORDED_BY_PEOPLE", "keys_behind_playbook", "keys_behind_ticket",
           "mark_playbook_changed", "mark_playbook_changed_by", "mark_ticket_worded", "mark_ticket_worded_by",
           "people_behind_playbook", "playbook_edited_by", "people_behind_ticket", "with_server_entries", "words_the_playbook",
           "words_the_ticket"]
