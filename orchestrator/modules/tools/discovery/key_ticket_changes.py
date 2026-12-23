"""What a server key holding tasks:write changes on its workspace's board (PRD-299 wave 2).

A key changes the cards of its own workspace: the cards it reads (wave 1: every ticket of the
workspace, ``tests/test_prd299_w1_key_reads_tasks.py``). Each card a key's call names is read once, in
the call's workspace (``key_ticket_refs.cards_named``): these rules judge that card, and the tool is
handed it as read, so both act on the same card. A reference that names no card of the workspace (a
card of another workspace among them) answers as a card that does not exist, the tool is not called,
and nothing is changed; in ``task_ids``, one such entry refuses the whole call.

With ``platform_assign_task``, ``platform_update_task`` and ``platform_update_task_status`` a key
words, re-prioritises, tags and notes a card, gives it to an agent, starts it, stops it (Blocked),
puts it back in the Inbox or Assigned, cancels it and closes it. What stands for a person's decision
is not a key's (W2), and is refused in a plain sentence, the card left as it was:

- **Done** is a person's approval of the work (the board's Approve), so a key never moves a card there;
- a card in **Review** waits for a person's verdict, and a card in **Done** is work a person accepted:
  neither is moved on, sent back, re-briefed or given to another agent; a key may cancel or close it;
- a **Blocked** card waits for a person (an approval, an answer to its question, the day's spend
  limit, or their stop), and a card someone else stopped on the board (``services.operator_stop``)
  is theirs to release: a key only cancels or closes it. A key releases only a stop it placed itself,
  on a card that was not waiting for a person: a stop is never placed again over a card that waits,
  so a key's own name never replaces a person's hold;
- a **cancelled** or **closed** card stays so: reopening one is a person's decision, whoever cancelled
  it. A key may cancel a card that waits for a person, and cannot bring it back, so a cancel is never
  a way round the wait;
- ``send_back``, and a new brief on a card its agent has worked on (the board's Reject and Re-brief),
  send the card back for a redo with the words recorded as the owner's correction: refused;
- ``review_mode``: a key adds a person's review (``human``), and never takes one away;
- a tag only the module host gives (``module:<id>``, ``module-install``) is not a key's to set
  (``key_ticket_fields``).

An edit is checked whole before anything changes: these rules, then every field the edit and its move
would refuse (``key_ticket_fields.edit_fields_refusal``). So an edit that also gives the card to an agent
(``agent_refs.gives_the_card_on_update``, which gives the card first) gives it only when the rest of the
call is one the tool takes. A refusal only the move itself can give (the board's own rules for a card,
read when it moves) comes after the card was given, and its answer says the card was given.

Every change is recorded as the key's where the board records who made it: its principal
(``sdk:<key id>``, ``core.security.surface.server_key_principal``), on the card's notes, a stop and
a run kept on record (``who_changes``). A key's note is the key's, never "an agent's" or the
owner's. A card a key gave new words to keeps the key's principal (``services.key_work_marks``). The work a move starts later runs as the workspace's own (``ticket_later_work``).
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, List, Optional

from sqlalchemy.orm import Session

from services.key_work_marks import mark_ticket_worded, mark_ticket_worded_by, words_the_ticket

Handler = Callable[[Session, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

DONE, REVIEW, BLOCKED = "done", "review", "blocked"
CLOSING = frozenset({"cancelled", "closed"})
HUMAN_REVIEW = "human"
NOTE, SEND_BACK, STATUS, REVIEW_MODE = "note", "send_back", "status", "review_mode"
AGENT_KEYS = ("agent_id", "agent_name")
STOP_BY = "by"

DONE_IS_A_PERSONS = ("{label} was not moved to Done: Done is a person's approval of the work, so a key does not "
                     "move a card there. Nothing was changed; a key may cancel or close it.")
IN_REVIEW = ("{label} waits in Review for a person's verdict, so a key does not move it on, send it back or give "
             "it to another agent. Nothing was changed; a key may cancel or close it.")
ACCEPTED = ("{label} is Done: work a person accepted is not reopened or given to another agent by a key. Nothing "
            "was changed; a key may close it.")
WAITS = ("{label} is blocked and waits for a person (an approval, an answer, the day's spend limit or their stop), "
         "so a key does not release it. Nothing was changed; a key may cancel or close it.")
STOPPED = ("{label} was stopped on the board by someone other than this key, so only they move it on. Nothing was "
           "changed; a key may cancel or close it.")
REOPENING = ("{label} is cancelled or closed, and reopening a card is a person's decision, so a key does not move it "
             "on or give it to an agent. Nothing was changed; a key may file a new ticket.")
NO_SEND_BACK = ("Sending a card back for a redo is a person's review decision, so a key does not do it. Nothing "
                "was changed.")
NO_REBRIEF = ("{label} has its agent's work on it, so a new brief would send it back for a redo, which is a "
              "person's decision. Nothing was changed; a key may change its title, priority, tags or note.")
NO_LESS_REVIEW = ("A key may add a person's review to a card (review_mode 'human'), never take one away. Nothing "
                  "was changed.")


def the_key() -> Optional[str]:
    """The server key the turn is made by (``sdk:<key id>``); None on any other turn."""
    from core.security.surface import server_key_principal

    return server_key_principal()


def who_changes(default: str) -> str:
    """Who a change to a card is recorded as made by: the key on a server key's turn, ``default`` on any other."""
    return the_key() or default


def held_for_a_person(task: Any, key: Optional[str]) -> Optional[str]:
    """Why ``task`` waits for a person and is not the key's to move on or give away; None when it does not."""
    from services.operator_stop import operator_stop
    from services.ticket_numbers import ticket_label

    label = ticket_label(task, capital=True)
    if task.status in CLOSING:
        return REOPENING.format(label=label)
    stop = operator_stop(task)
    if stop is not None and stop.get(STOP_BY) != key:
        return STOPPED.format(label=label)
    if task.status == REVIEW:
        return IN_REVIEW.format(label=label)
    if task.status == DONE:
        return ACCEPTED.format(label=label)
    if task.status == BLOCKED and stop is None:
        return WAITS.format(label=label)
    return None


def move_refusal(task: Any, new_status: Any, key: Optional[str]) -> Optional[str]:
    """Why a key does not move ``task`` to ``new_status``; None when the move is the key's (the board's own
    rules still apply after it). A move to the status a card already has is judged as any other: stopping a
    card that waits for a person again would put the key's name on the wait."""
    from services.ticket_numbers import ticket_label

    if not isinstance(new_status, str) or new_status in CLOSING:
        return None
    if new_status == DONE:
        return DONE_IS_A_PERSONS.format(label=ticket_label(task, capital=True))
    return held_for_a_person(task, key)


def said_status(value: Any) -> Any:
    """A status as the board means it: "approved" is Done, "send back" Assigned (``STATUS_WORDS``)."""
    from modules.tools.execution.call_effects import STATUS_WORDS

    if not isinstance(value, str):
        return value
    said = value.strip().lower()
    return STATUS_WORDS.get(said, said)


def edit_refusal(task: Any, params: Dict[str, Any], key: Optional[str]) -> Optional[str]:
    """Why a key's platform_update_task does not change ``task``; None when every part of it is the key's."""
    from modules.tools.discovery.ticket_edits import WORKED, new_brief
    from services.ticket_numbers import ticket_label

    if params.get(SEND_BACK):
        return NO_SEND_BACK
    if new_brief(params) and task.status in WORKED:
        return NO_REBRIEF.format(label=ticket_label(task, capital=True))
    if _takes_review_away(task, params.get(REVIEW_MODE)):
        return NO_LESS_REVIEW
    if any(params.get(name) not in (None, "") for name in AGENT_KEYS):
        held = held_for_a_person(task, key)
        if held:
            return held
    return move_refusal(task, said_status(params.get(STATUS)), key)


def _takes_review_away(task: Any, asked: Any) -> bool:
    """Whether ``asked`` sets a review gate other than a person's, in place of the card's own."""
    from api.board_tasks import board_review_mode

    if asked is None:
        return False
    mode = board_review_mode(asked)
    return mode is not None and mode != HUMAN_REVIEW and mode != task.review_mode


def moves_refusal(cards: List[Any], params: Dict[str, Any], key: Optional[str]) -> Optional[str]:
    """Why a key's platform_update_task_status moves none of ``cards`` (every card the call names, read by
    ``key_ticket_refs.cards_named``); None when every move is the key's."""
    new_status = said_status(params.get(STATUS))
    said = [why for why in (move_refusal(card, new_status, key) for card in cards) if why]
    return " ".join(said) if said else None


def write_the_keys_note(db: Session, workspace_id: Any, task_ids: List[int], note: str, key: str) -> None:
    """The key's note on each card, signed by the key, committed."""
    from api.board_tasks import MAX_TASK_NOTE_CHARS
    from services.cli_host_service import append_session_note

    for task_id in task_ids:
        append_session_note(db, task_id=int(task_id), workspace_id=workspace_id,
                            note=note[:MAX_TASK_NOTE_CHARS], by=key)
    db.commit()


def _refused(why: str) -> Dict[str, Any]:
    return {"success": False, "error": why}


def _the_note(params: Dict[str, Any]) -> str:
    return str(params.get(NOTE) or "").strip()


def a_keys_assignment(assign: Handler) -> Handler:
    """Wrap platform_assign_task: on a server key's turn the card is one of the workspace's, read once and
    handed to the tool as read, and a card that waits for a person is not given to another agent (see the
    module); every other turn is the tool's."""
    @functools.wraps(assign)
    async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        from core.security.surface import server_key_turn
        from modules.tools.discovery.key_ticket_refs import cards_named

        if not server_key_turn():
            return await assign(db, workspace_id, params)
        named = cards_named(db, workspace_id, params)
        if named.refusal:
            return _refused(named.refusal)
        held = next((why for why in (held_for_a_person(card, the_key()) for card in named.cards) if why), None)
        return _refused(held) if held else await assign(db, workspace_id, named.params)
    return wrapped


def a_keys_move(move: Handler) -> Handler:
    """Wrap platform_update_task_status: on a server key's turn a move that stands for a person's decision is
    refused, and the key's note is written as the key's (see the module); every other turn is the tool's."""
    @functools.wraps(move)
    async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        from core.security.surface import server_key_turn

        if not server_key_turn():
            return await move(db, workspace_id, params)
        from modules.tools.discovery.handlers_board_task_done import moved_to_done
        from modules.tools.discovery.key_ticket_refs import cards_named

        named, key = cards_named(db, workspace_id, params), the_key()
        refusal = named.refusal or moves_refusal(named.cards, named.params, key)
        if refusal:
            return _refused(refusal)
        params = named.params  # the cards as read: the tool reads no reference another way
        note = _the_note(params)
        out = await move(db, workspace_id, {k: v for k, v in params.items() if k != NOTE} if note else params)
        moved = moved_to_done(out) if note and key and isinstance(out, dict) else []
        if moved:
            write_the_keys_note(db, workspace_id, moved, note, key)
        return out
    return wrapped


def _worded_by_the_person(db: Session, workspace_id: Any, params: Dict[str, Any], out: Any) -> Any:
    """``out``, once the ticket an edit in a person's chat gave new words names that person among those who worded
    it (PRD-300 §5.9, ``services.key_work_marks``); committed. Nothing for an edit that failed or gave no words."""
    from core.models.core import BoardTask

    person = (params or {}).get("_user_id")
    if not person or not words_the_ticket(params) or not isinstance(out, dict) or out.get("success") is not True:
        return out
    task = (db.query(BoardTask)
            .filter(BoardTask.id == out.get("task_id"), BoardTask.workspace_id == workspace_id).first())
    if task is not None:
        mark_ticket_worded_by(task, person)
        db.commit()
    return out


def a_keys_edit(update: Handler) -> Handler:
    """Wrap platform_update_task (outside every wrapper of its own): on a server key's turn an edit that stands
    for a person's decision is refused, and so is a field the edit or its move would refuse
    (``key_ticket_fields``), before the card is given to an agent or anything else changes; the key's note
    is written as the key's (see the module)."""
    @functools.wraps(update)
    async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        from core.security.surface import server_key_turn

        if not server_key_turn():
            return _worded_by_the_person(db, workspace_id, params, await update(db, workspace_id, params))
        from modules.tools.discovery.key_ticket_fields import edit_fields_refusal
        from modules.tools.discovery.key_ticket_refs import cards_named

        named, key = cards_named(db, workspace_id, params), the_key()
        if named.refusal:
            return _refused(named.refusal)
        if named.card is None:  # no task_id: the tool says it is required
            return await update(db, workspace_id, named.params)
        refusal = edit_refusal(named.card, named.params, key) or edit_fields_refusal(named.card, named.params)
        if refusal:
            return _refused(refusal)
        if key and words_the_ticket(named.params):  # PRD-300: staged first, so the edit's own commit keeps it
            mark_ticket_worded(named.card, key)
        return await _edited_with_the_keys_note(update, db, workspace_id, named.params, named.card.id, key)
    return wrapped


async def _edited_with_the_keys_note(update: Handler, db: Session, workspace_id: Any, params: Dict[str, Any],
                                     task_id: int, key: Optional[str]) -> Dict[str, Any]:
    """The edit without its note, then the note on the card as the key's (a call with a note alone too)."""
    from modules.tools.discovery.ticket_edits import NOTHING_TO_CHANGE

    note = _the_note(params)
    if not note or not key:
        return await update(db, workspace_id, params)
    out = await update(db, workspace_id, {k: v for k, v in params.items() if k != NOTE})
    only_the_note = isinstance(out, dict) and str(out.get("error") or "").startswith(NOTHING_TO_CHANGE)
    if not isinstance(out, dict) or (out.get("success") is not True and not only_the_note):
        return out
    write_the_keys_note(db, workspace_id, [task_id], note, key)
    kept = {k: v for k, v in out.items() if k != "error"}
    updated = {**(out.get("updated") or {}), NOTE: "added"}
    return {**kept, "success": True, "task_id": out.get("task_id") or task_id, "updated": updated}


__all__ = ["ACCEPTED", "DONE_IS_A_PERSONS", "IN_REVIEW", "NO_LESS_REVIEW", "NO_REBRIEF", "NO_SEND_BACK", "REOPENING", "STOPPED",
           "WAITS", "a_keys_assignment", "a_keys_edit", "a_keys_move", "edit_refusal",
           "held_for_a_person", "move_refusal", "moves_refusal", "said_status", "the_key", "who_changes",
           "write_the_keys_note"]
