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
server wrote there is kept whatever a person's edit of the field sends (``with_server_entries``). A send-back's note,
a re-brief and an answer to the ticket's question name their writer by the actor they carry (``actors_name``): a
person, a key, or, for anyone else, ``UNKNOWN_PERSON``.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, FrozenSet, Iterable, Mapping

from core.auth.server_key_gate import API_KEY_FILER

WORDED_BY_KEYS = "worded_by_keys"  # in a ticket's planning_data: server-managed, kept across a person's edits
WORDED_BY_PEOPLE = "worded_by_people"  # the same, for the people who worded it
# What a run of a ticket reads into its agent's prompt (``board_dispatcher._claim_and_sweep`` and
# ``cli_host_service._ticket_prompt``, through ``ticket_redo.redo_block`` and ``ticket_owner_ask``): the ticket's own
# columns, and the keys of its planning_data. A test reads the builder's inputs against these two.
TICKET_PROMPT_FIELDS = ("title", "description", "raw_prompt", "review_feedback")
TICKET_PROMPT_PLANNING_KEYS = ("human_qa", "owner_corrections", "previous_briefs", "previous_runs")
# A ticket's result, which a send-back keeps in previous_runs as the draft its redo starts from.
TICKET_KEPT_FOR_A_REDO = ("result",)
# What an edit sends that gives the ticket new words: those columns, a note, and the board's send-back.
TICKET_WORDS = (*TICKET_PROMPT_FIELDS, *TICKET_KEPT_FOR_A_REDO, "note", "send_back")
# What a Playbook's run reads into its steps' prompts (``api.recipe_executor``): every field of every step, its name,
# and what its inputs say; its description and definition too, as a person reads them.
PLAYBOOK_WORDS = ("name", "description", "steps", "template_definition", "inputs")
ACTOR_PREFIX = "user:"  # how an actor names a person on a ticket (``services.board_consent``)
BY, AT, CHANGE = "by", "at", "change"
KEY_PREFIX, PERSON_PREFIX = "sdk:", "person:"
UNKNOWN_PERSON = "?"  # a person's edit the server could not name: never a manager
PERSON_EDIT = "edited"
MOST_NAMED = 50  # people named on one ticket; past it, another is UNKNOWN_PERSON: the ticket names no manager


def _keys(names: Iterable[Any]) -> FrozenSet[str]:
    return frozenset(name for name in names if isinstance(name, str) and name.startswith(KEY_PREFIX))


def words_the_ticket(params: Mapping[str, Any]) -> bool:
    """Whether a call's edit gives the ticket new words for its agent to read."""
    return any(params.get(field) not in (None, "") and params.get(field) is not False for field in TICKET_WORDS)


def prompt_planning_changed(before: Any, after: Any) -> bool:
    """Whether ``planning_data`` changed one of the keys a run reads into its agent's prompt."""
    old = before if isinstance(before, dict) else {}
    new = after if isinstance(after, dict) else {}
    return any(old.get(key) != new.get(key) for key in TICKET_PROMPT_PLANNING_KEYS)


def worded_by_key(planning_data: Any, principal: str) -> dict:
    """``planning_data`` with the key ``principal`` among the keys that worded the ticket (a new dict)."""
    planning = planning_data if isinstance(planning_data, dict) else {}
    listed = planning.get(WORDED_BY_KEYS)
    named = _keys([*(listed if isinstance(listed, list) else []), principal])
    return {**planning, WORDED_BY_KEYS: sorted(named)}


def mark_ticket_worded(task: Any, principal: str) -> None:
    """Keep ``principal`` among the keys that worded ``task``."""
    task.planning_data = worded_by_key(task.planning_data, principal)


def mark_playbook_changed(playbook: Any, principal: str, change: str) -> None:
    """Add the key's change to the Playbook's ``changelog``: once for each key and kind of change."""
    kept = playbook.changelog if isinstance(playbook.changelog, list) else []
    if any(isinstance(entry, dict) and (entry.get(BY), entry.get(CHANGE)) == (principal, change) for entry in kept):
        return
    entry = {BY: principal, CHANGE: change, AT: datetime.now(timezone.utc).isoformat()}
    playbook.changelog = [*kept, entry]


def _person(name: Any) -> str:
    text = str(name or "").strip()
    text = text[len(ACTOR_PREFIX):] if text.startswith(ACTOR_PREFIX) else text
    return text if text else UNKNOWN_PERSON


def worded_by(planning_data: Any, person: Any) -> dict:
    """``planning_data`` with ``person`` among the people who worded the ticket (a new dict)."""
    planning = planning_data if isinstance(planning_data, dict) else {}
    listed = planning.get(WORDED_BY_PEOPLE)
    kept = [str(name) for name in listed] if isinstance(listed, list) else []
    name = _person(person)
    added = name if name in kept or len(kept) < MOST_NAMED else UNKNOWN_PERSON
    return {**planning, WORDED_BY_PEOPLE: sorted({*kept, added})}


def actors_name(actor: Any) -> str:
    """Whom an actor (``services.board_consent.actor_ref``) names: a person's ``user:<id>`` as their id, a server
    key's as its ``sdk:<key id>``, and anything else (an agent's own tool, another channel's sender) as
    ``UNKNOWN_PERSON``: words always come from someone, so one the server cannot name is no manager."""
    text = str(actor or "").strip()
    if text.startswith(KEY_PREFIX) or text.startswith(ACTOR_PREFIX + KEY_PREFIX):
        return text[text.index(KEY_PREFIX):]
    return _person(text) if text.startswith(ACTOR_PREFIX) else UNKNOWN_PERSON


def worded_by_the_actor(planning_data: Any, actor: Any) -> dict:
    """``planning_data`` with whom the actor names (``actors_name``) among the keys or the people who worded the
    ticket (a new dict)."""
    name = actors_name(actor)
    return worded_by_key(planning_data, name) if name.startswith(KEY_PREFIX) else worded_by(planning_data, name)


def mark_ticket_worded_by(task: Any, person: Any) -> None:
    """Keep ``person`` among the people who worded ``task``."""
    task.planning_data = worded_by(task.planning_data, person)


def with_owners_answer(planning_data: Any, entry: Mapping[str, Any]) -> dict:
    """``planning_data`` with a person's answer to the ticket's question added to ``human_qa``, which its next run
    reads, and whom ``entry["answered_by"]`` names among those who worded it (``actors_name``: a sender another
    channel names, such as ``telegram:<id>``, is ``UNKNOWN_PERSON``) (a new dict)."""
    planning = planning_data if isinstance(planning_data, dict) else {}
    answers = [*(planning.get("human_qa") or []), dict(entry)]
    return worded_by_the_actor({**planning, "human_qa": answers}, entry.get("answered_by"))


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


__all__ = ["TICKET_KEPT_FOR_A_REDO", "TICKET_PROMPT_FIELDS", "TICKET_PROMPT_PLANNING_KEYS", "TICKET_WORDS",
           "UNKNOWN_PERSON", "WORDED_BY_KEYS", "WORDED_BY_PEOPLE", "keys_behind_playbook", "keys_behind_ticket",
           "mark_playbook_changed", "mark_playbook_changed_by", "mark_ticket_worded", "mark_ticket_worded_by",
           "people_behind_playbook", "people_behind_ticket", "playbook_edited_by", "prompt_planning_changed",
           "with_owners_answer", "with_server_entries", "words_the_playbook", "words_the_ticket", "worded_by",
           "worded_by_key", "worded_by_the_actor", "actors_name"]
