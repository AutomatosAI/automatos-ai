"""PRD-300 §5.9: which server keys worded the work an agent is given.

A server key may word a ticket somebody else filed, and change a Playbook somebody else made (PRD-299). What an agent
then does on that work is the key's asking as much as theirs, so the work itself keeps the keys' principals
(``sdk:<key id>``): a ticket in its ``planning_data``, a Playbook in its ``changelog``. ``keys_behind_ticket`` and
``keys_behind_playbook`` read them, with the key that filed or made it; ``dashboard_run_asker`` then asks each one for
its scope. Every writer returns or sets a new value, never an edit in place, and leaves the commit to its caller.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, FrozenSet, Iterable, Mapping

from core.auth.server_key_gate import API_KEY_FILER

WORDED_BY_KEYS = "worded_by_keys"  # in a ticket's planning_data: server-managed, kept across a person's edits
TICKET_WORDS = ("title", "description", "note")
BY, AT, CHANGE = "by", "at", "change"
KEY_PREFIX = "sdk:"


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


__all__ = ["WORDED_BY_KEYS", "keys_behind_playbook", "keys_behind_ticket", "mark_playbook_changed",
           "mark_ticket_worded", "words_the_ticket"]
