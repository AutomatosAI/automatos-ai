"""F259 (night 7) and F278 (night 7b): Auto moves a ticket only where the board would.

PRD-252 R6 makes a drag on the board do what the matching button does. Auto's
``platform_update_task_status`` kept its own path, so Auto could still:

- file a ticket nobody had worked on as Done or Review (#0044, #0045): finished,
  with nothing on the card;
- move a running ticket to Review or Done (#0094, #0111): the run went on, billed,
  and its answer never reached the card;
- send a ticket back by moving it to Assigned (#0181, night 7b): the card re-ran
  its OLD brief, and the draft it was sent back with vanished (no history, no note).

``keeps_the_board_rules`` wraps the tool. The first two are refused as tool errors in
the board's own words (``services/board_drag_rules.move_refusal``), so Auto can tell
the owner which button to press. A ticket in Review or Done moved to Assigned is the
board's Reject (``api/board_tasks.send_back``): the draft goes on record, the
owner's ``note`` is the correction its redo works from, and the redo starts. Review →
Done stays Auto's approval (F235 files the deliverable); its ``note`` is kept as the
board's Approve keeps one. The words Auto reaches for ("approved", "send back") mean
those two moves. A bulk call refuses only the tickets the board would, and moves the
rest.

Night 9b (F318): a move of an answered ticket to In progress with a note re-ran its old
brief, and the note was dropped (only a move to Done kept one): the owner's words were
nowhere on the card, and times_sent_back stayed 0. A note on that move is the owner's
correction, so it is the board's Reject too. F319: a send-back's answer says so
(``sent_back``), which is what backs Auto's "I've sent it back".

#0065 (PRD-256 US-005): a move to Done needs the card's artifact unless a person makes it.
The owner's click on the chat's approval card is a person's (``owner_only.signed_by``: set
only after a grant he gave this exact call is claimed, and stripped from anything the model
sends), so it closes the card as the board's Approve does, and the card says what was missing,
signed by who clicked (``_say_what_was_missing``). Auto's call alone, or an agent's run, is
refused as before.
"""
from __future__ import annotations

import functools
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from services.done_needs_an_artifact import DONE

Handler = Callable[[Session, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

SEND_BACK = "assigned"
RERUN = "in_progress"
ANSWERED = ("review", "done")
BY_AN_AGENT = "platform_tool"
AN_AGENTS_NOTE_BY = "an agent"
MAX_NOTE_CHARS = 1000  # an operator note on the board (api/board_tasks.MAX_TASK_NOTE_CHARS)
SENT_BACK_WITH_A_NOTE = "Sent back: its draft is kept in the ticket's history, and the redo works from your note."
# F457: what a move to Assigned of a card with an agent does, in its answer (``_queued``).
QUEUED = "queued_to_run"
QUEUED_TO_RUN = ("In Assigned with its agent, the card is queued: the board's dispatcher starts it as soon as the "
                 "agent can run, from its brief. It is not stopped; to stop it, cancel it.")
SENT_BACK_WITHOUT_ONE = ("Sent back: its draft is kept in the ticket's history. With no note the agent "
                         "only knows to try again; add one to say what to fix.")


def keeps_the_board_rules(handler: Handler) -> Handler:
    """Wrap update_board_task_status: a move the board refuses is a tool error in the
    board's words, a send-back is the board's Reject, and the owner's note is kept.
    Any other move is the handler's."""
    @functools.wraps(handler)
    async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        from modules.tools.discovery.handlers_board_tasks import MAX_BULK_TASK_IDS

        params = _in_the_boards_words(params)
        listed = _listed(params)
        if listed and len(listed) > MAX_BULK_TASK_IDS:  # refused whole by the handler, nothing moved first
            return await handler(db, workspace_id, params)
        refs = listed or [params.get("task_id")]
        decided = _the_boards_way(db, workspace_id, refs, params)
        lacking = _what_the_click_closes_without(db, workspace_id, refs, params)  # #0065: read before the move
        if not decided:
            result = await handler(db, workspace_id, params)
            _say_what_was_missing(db, workspace_id, params, result, lacking)
            _keep_the_note(db, workspace_id, params, result)
            return _queued(db, workspace_id, params, result)
        if listed is None:
            return next(iter(decided.values()))
        rest = await _the_rest(handler, db, workspace_id, params, (listed, decided, lacking))
        return _queued(db, workspace_id, params, rest)
    return wrapped


def _queued(db: Session, workspace_id: Any, params: Dict[str, Any], result: Any) -> Any:
    """F457 (night 18, ask 837): a card moved to Assigned with its agent wakes the board's
    dispatcher, which starts it (``handlers_board_tasks._is_dispatch_claimable``). The
    handler's answer said only ``triggered_execution: False``, and Auto told the owner
    "nothing has started" while the card ran again. The answer names those cards now."""
    from modules.tools.discovery.handlers_board_task_done import moved_to_done
    from modules.tools.discovery.handlers_board_tasks import _is_dispatch_claimable

    if params.get("status") != SEND_BACK or not isinstance(result, dict):
        return result
    queued = [task.id for task in _tickets(db, workspace_id, moved_to_done(result)) if _is_dispatch_claimable(task)]
    if not queued:
        return result
    message = " ".join(part for part in (result.get("message"), QUEUED_TO_RUN) if part)
    return {**result, QUEUED: queued, "message": message}


async def _the_rest(handler: Handler, db: Session, workspace_id: Any, params: Dict[str, Any],
                    read: Tuple[List[Any], Dict[int, Dict[str, Any]], Dict[int, str]]) -> Dict[str, Any]:
    """A bulk call with tickets already answered the board's way: the handler moves
    the rest, and the answer counts them all. ``read``: the tickets listed, the answers
    already given, and what the click closes each card without (#0065)."""
    listed, decided, lacking = read
    rest = [ref for ref in listed if _as_id(ref) not in decided]
    result = await handler(db, workspace_id, {**params, "task_ids": rest}) if rest else {}
    _say_what_was_missing(db, workspace_id, params, result, lacking)
    _keep_the_note(db, workspace_id, params, result)
    return _bulk_answer(params.get("status"), len(listed), decided, result)


def _listed(params: Dict[str, Any]) -> Optional[List[Any]]:
    ids = params.get("task_ids")
    return ids if isinstance(ids, list) and ids else None


def _in_the_boards_words(params: Dict[str, Any]) -> Dict[str, Any]:
    """The call with its status said the board's way: "approved" is Done, "send back" Assigned."""
    from modules.tools.execution.call_effects import STATUS_WORDS   # night 7b: the words Auto reaches for

    status = params.get("status")
    meant = STATUS_WORDS.get(status.strip().lower()) if isinstance(status, str) else None
    return {**params, "status": meant} if meant else params


def _the_boards_way(db: Session, workspace_id: Any, refs: List[Any], params: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    """The tickets this call moves as the board would, by id, with each one's answer:
    a refusal in the board's words, or a send-back through the board's Reject. The
    rest are the handler's to move. A move the owner clicked is a person's (#0065)."""
    from modules.tools.discovery.owner_only import signed_by
    from services.workflow_engine.doors import ticket_refusal

    new_status, clicked = params.get("status"), bool(signed_by(params))
    answers: Dict[int, Dict[str, Any]] = {}
    if not isinstance(new_status, str):
        return answers
    for task in _tickets(db, workspace_id, refs):
        if task.status == new_status:
            continue
        if of_a_workflow := ticket_refusal(db, task):  # PRD-320 rule 11: before the board's own Reject and Approve
            answers[task.id] = _refused(task, of_a_workflow)
            continue
        if sends_it_back(task, new_status, params):
            answers[task.id] = _send_back(db, workspace_id, task, params)
            continue
        refusal = board_refusal(db, task, new_status, clicked=clicked)
        if refusal:
            answers[task.id] = _refused(task, refusal)
    return answers


def sends_it_back(task: Any, new_status: str, params: Dict[str, Any]) -> bool:
    """An answered ticket moved to Assigned, or (F318) to In progress with a note: the
    board's Reject, the note its correction. P256-FIX-N17-2: the chat's card reads it too
    (``send_back_checks``), so it asks only about a send-back the Reject would take."""
    if task.status not in ANSWERED:
        return False
    return new_status == SEND_BACK or (new_status == RERUN and bool(str(params.get("note") or "").strip()))


def _tickets(db: Session, workspace_id: Any, refs: List[Any]) -> List[Any]:
    """This workspace's tickets among ``refs``; one not found is the handler's to report."""
    from core.models.core import BoardTask

    ids = [i for i in (_as_id(ref) for ref in refs) if i is not None]
    if not ids:
        return []
    return db.query(BoardTask).filter(BoardTask.id.in_(ids), BoardTask.workspace_id == workspace_id).all()


def board_refusal(db: Session, task: Any, new_status: str, *, clicked: bool = False) -> Optional[str]:
    """``move_refusal`` for this ticket: a running ticket waits or is cancelled, and a
    finished column needs work on the card. PRD-256 US-005: Done needs the artifact the
    card was for (``services.done_needs_an_artifact``) unless a person moves it: ``clicked``,
    the owner's click on the chat's card, closes it as the board's Approve does (#0065); Auto's
    call alone is refused. F457: the chat's card reads it too (``send_back_checks``), so it
    never asks about a move the board would refuse."""
    from api.board_tasks import MISSION_TICKET_TYPES, _running_now
    from services.board_drag_rules import move_refusal
    from services.done_needs_an_artifact import done_refusal

    return move_refusal(task, new_status, running=_running_now(db, task),
                        mission_ticket=getattr(task, "source_type", None) in MISSION_TICKET_TYPES) \
        or (None if clicked else done_refusal(db, task, new_status))


def _send_back(db: Session, workspace_id: Any, task: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """The board's Reject for a ticket Auto sends back (F278), the owner's note as the
    correction. A mission's own card is decided on the mission's page, as on the board."""
    from fastapi import HTTPException

    from api.board_tasks import MISSION_CARD_SOURCE, MISSION_CARD_VERDICT, send_back
    from modules.tools.execution.call_effects import SENT_BACK_SAID
    from services.board_consent import actor_from_user_id

    if getattr(task, "source_type", None) == MISSION_CARD_SOURCE:
        return _refused(task, MISSION_CARD_VERDICT)
    driver = params.get("_user_id")
    ctx = SimpleNamespace(workspace_id=workspace_id, user_id=driver)
    try:
        note = send_back(db, ctx, task, params.get("note"),
                         by=actor_from_user_id(driver) if driver else BY_AN_AGENT)
    except HTTPException as refused:
        return _refused(task, str(refused.detail))
    return {"success": True, "task_id": task.id, "status": task.status, "triggered_execution": True,
            SENT_BACK_SAID: True, "message": SENT_BACK_WITH_A_NOTE if note else SENT_BACK_WITHOUT_ONE}


def _what_the_click_closes_without(db: Session, workspace_id: Any, refs: List[Any],
                                   params: Dict[str, Any]) -> Dict[int, str]:
    """#0065: for a move to Done the owner clicked, what each card not Done yet lacks
    (``done_needs_an_artifact.closed_without``), by id, read before the move; {} for any
    other move. A card already Done is not this click's close, so it is never noted again."""
    from modules.tools.discovery.owner_only import signed_by

    if not signed_by(params) or params.get("status") != DONE:
        return {}
    from services.done_needs_an_artifact import closed_without

    said = {task.id: closed_without(db, task) for task in _tickets(db, workspace_id, refs) if task.status != DONE}
    return {task_id: note for task_id, note in said.items() if note}


def _say_what_was_missing(db: Session, workspace_id: Any, params: Dict[str, Any], result: Any,
                          lacking: Dict[int, str]) -> None:
    """#0065: each card the owner's click moved to Done without the Socials post or the
    Deliverable it asked for (``lacking``) says so, signed by who clicked, as the board's own
    close says it. Nothing for a move no one clicked: that one was refused (``board_refusal``)."""
    from modules.tools.discovery.handlers_board_task_done import moved_to_done
    from modules.tools.discovery.owner_only import signed_by

    moved = [task_id for task_id in moved_to_done(result) if task_id in lacking] \
        if lacking and isinstance(result, dict) else []
    if not moved:
        return
    from services.cli_host_service import append_session_note

    for task_id in moved:
        append_session_note(db, task_id=task_id, workspace_id=workspace_id, note=lacking[task_id],
                            by=signed_by(params))
    db.commit()


def _keep_the_note(db: Session, workspace_id: Any, params: Dict[str, Any], result: Any) -> None:
    """The note a move carried, on each ticket the handler moved: an approval's note on
    one moved to Done (as the board's Approve keeps it), a plain note on any other.
    PRD-256 US-004: signed by the user who clicked the approval card; a move no one
    clicked (Auto's call alone, or an agent's own run) is an agent's note."""
    from modules.tools.discovery.handlers_board_task_done import moved_to_done
    from modules.tools.discovery.owner_only import signed_by

    note = str(params.get("note") or "").strip()[:MAX_NOTE_CHARS]
    moved = moved_to_done(result) if note and isinstance(result, dict) else []
    if not moved:
        return
    from services.cli_host_service import append_session_note
    from services.ticket_verdict import keep_approval_note

    signer = signed_by(params)
    for task_id in moved:
        if signer and params.get("status") == "done":
            keep_approval_note(db, task_id=task_id, workspace_id=workspace_id, note=note, by=signer)
        else:
            append_session_note(db, task_id=task_id, workspace_id=workspace_id, note=note,
                                by=signer or AN_AGENTS_NOTE_BY)
    db.commit()


def _refused(task: Any, why: str) -> Dict[str, Any]:
    return {"success": False, "task_id": task.id, "error": why}


def _as_id(ref: Any) -> Optional[int]:
    """The ticket id ``ref`` gives, read as the handler reads it (``ticket_numbers.card_id``): one it
    can't read is refused there, so no move skips the board's rules."""
    from services.ticket_numbers import card_id

    return card_id(ref)


def _bulk_answer(status: Any, requested: int, decided: Dict[int, Dict[str, Any]], tool: Any) -> Dict[str, Any]:
    """The bulk answer's shape (update_board_task_status), counting the tickets moved
    the board's way here with the handler's."""
    tool = tool if isinstance(tool, dict) else {}
    updated = [tid for tid, answer in decided.items() if answer.get("success")] + list(tool.get("updated") or [])
    failed = [{"task_id": tid, "error": answer["error"]} for tid, answer in decided.items()
              if not answer.get("success")] + list(tool.get("failed") or [])
    if tool and tool.get("success") is False and not isinstance(tool.get("updated"), list):
        failed.append({"task_id": None, "error": tool.get("error")})
    return {"success": not failed, "partial": bool(updated) and bool(failed), "status": status,
            "requested": requested, "updated_count": len(updated), "updated": updated, "failed": failed}


__all__ = ["QUEUED", "QUEUED_TO_RUN", "board_refusal", "keeps_the_board_rules", "sends_it_back"]
