"""PRD-300 §5.9 (since 23 Dec 2026): who wrote the lessons a run of an agent's work is given.

A run of an agent's ticket, Mission step or Playbook step is given lessons from the agent's other cards, and a
Playbook's step the standing notes from that Playbook's last runs' cards (``services.ticket_redo``): words that
whoever sent those cards back, or approved them with a note, wrote. ``lesson_writers`` names them, read from the
same cards the lessons are read from (``ticket_redo.agent_cards`` and ``playbook_cards``):

* the writer of each correction and of each approval note (``key_work_marks.actors_name``: a person's id, a server
  key's ``sdk:<key id>``, and ``UNKNOWN_PERSON`` for anyone the server cannot name);
* the people and keys who worded a card that has one of them, as its own marks keep them.

``dashboard_run_asker`` then asks each person to be a workspace owner or admin, and each key to hold
``dashboards:write``, as it asks those who worded the work itself. A card counts whichever of its notes a run
takes: a note given to one run and not another is still words its writer put before the agent.

Nothing here writes.
"""
from __future__ import annotations

from typing import Any, FrozenSet, Iterable, Mapping, Optional

from services.key_work_marks import KEY_PREFIX, WORDED_BY_KEYS, actors_name, people_behind_ticket

CORRECTIONS = "owner_corrections"  # a card's planning_data: the notes it was sent back with
SESSION_NOTES = "session_notes"    # a card's runtime_ref: its notes, an approval's among them


def _notes(planning_data: Any, runtime_ref: Any) -> list:
    """A card's corrections and approval notes, each with its writer (``by``)."""
    from services.ticket_verdict import APPROVAL_NOTE_PREFIX

    data = planning_data if isinstance(planning_data, Mapping) else {}
    corrections = [entry for entry in data.get(CORRECTIONS) or []
                   if isinstance(entry, Mapping) and str(entry.get("note") or "").strip()]
    ref = runtime_ref if isinstance(runtime_ref, Mapping) else {}
    approvals = [entry for entry in ref.get(SESSION_NOTES) or [] if isinstance(entry, Mapping)
                 and isinstance(entry.get("note"), str) and entry["note"].startswith(APPROVAL_NOTE_PREFIX)]
    return [*corrections, *approvals]


def card_writers(row: Any) -> FrozenSet[str]:
    """Whose words a card's lessons are: each note's writer, and the people and keys who worded the card; none for
    a card with no lesson."""
    notes = _notes(row.planning_data, row.runtime_ref)
    if not notes:
        return frozenset()
    data = row.planning_data if isinstance(row.planning_data, Mapping) else {}
    keys = [key for key in data.get(WORDED_BY_KEYS) or [] if isinstance(key, str) and key.startswith(KEY_PREFIX)]
    return frozenset({actors_name(note.get("by")) for note in notes} | set(people_behind_ticket(row)) | set(keys))


def _newest(query: Any) -> Iterable[Any]:
    from core.models.core import BoardTask
    from services.ticket_redo import STANDING_TICKETS_READ

    return query.order_by(BoardTask.updated_at.desc(), BoardTask.id.desc()).limit(STANDING_TICKETS_READ).all()


def lesson_writers(db: Any, workspace_id: Any, agent_id: Any, playbook_id: Optional[Any] = None) -> FrozenSet[str]:
    """Everyone whose words reach a run of ``agent_id``'s work as lessons, and a run of ``playbook_id`` as its
    standing notes (module docstring): people's ids, keys' ``sdk:<key id>``, ``UNKNOWN_PERSON``."""
    from services.ticket_redo import agent_cards, playbook_cards

    queries = [*([agent_cards(db, workspace_id, agent_id)] if agent_id else []),
               *([playbook_cards(db, workspace_id, playbook_id)] if playbook_id is not None else [])]
    return frozenset(name for query in queries for row in _newest(query) for name in card_writers(row))


__all__ = ["card_writers", "lesson_writers"]
