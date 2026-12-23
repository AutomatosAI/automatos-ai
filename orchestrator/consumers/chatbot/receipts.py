"""PRD-256 US-001: the receipts, what Auto did this turn, written by the platform.

Eleven customer nights found Auto's worst habit: claiming work it did not do, most often
after a call that FAILED on its arguments and was then reported as done. A reply is no
longer the only account of its turn. After the tool loop the platform writes its own, from
the calls that ran: the in-process ``ToolExecutionTracker`` (``outcomes``, ``skipped``)
read with ``call_effects``, never the persisted tool-execution log (D8: it keeps parameter
names only, no result and no chat).

- One receipt per call: ``{action, kind, status, subject, effect, link, reason}``. The kind
  is read or write; the status done, refused, skipped or waiting (FX-004: an ask for the
  owner's click, ``card raised: <verb> <subject>``, is never a refusal). The subject is the thing by number
  or name (card #0422, an agent, a document's title); the effect is what the call did, in
  plain words ("moved to Done", "sent back to its agent"); a refused or skipped call says
  why, on one line. A link is the page of what a done call touched (its card, its agent).
- The reads the turn makes before the model's first call (retrieval first, the Needs-you
  read, the team's findings: ``prefetched``) fold into ONE read receipt.

The turn streams them as one ``receipts`` frame, with the model that answered: after the
loop, before the answer's additions, or, for a turn that ran no loop, before its finish (the
web chat reads the same data from the ``tool-data`` frame just before it). It
saves them as the message's ``receipts`` part (``narration.reply_parts``; ``[]`` when nothing
ran). They are built after the model is done: no prompt names them and no tool can set them.

The wiring is decorators on the turn's seams, so the turn's own long functions are untouched:
``writes_its_receipts`` (the turn, whichever agent answers it: Auto, or a specialist on a
DELEGATE turn), ``its_reads_are_receipted`` (retrieval first), ``the_loop_writes_receipts``
(the tool loop), ``notes_the_answering_model`` (the answer's additions) and
``saves_the_turns_receipts`` (the saved parts). The turn's state is a few context variables,
set once per turn and never mutated. PRD-268 US-C12c: the same seams carry the turn's parts
(``consumers/chatbot/turn_parts.py``: its reply chips and the follow-ups it scheduled), set from
the loop's final chunk, sent on one frame beside the receipts and saved after the text part.

US-002, one honesty rule, from the receipts alone. FX-006: a claim is decided per claim
(``claims_backed``): a report of work done (``COMPLETED_ACTION``, one generic pattern) with no done
write of its kind behind it is unbacked, whatever else went through. P256-FIX-N15-2: the not-done
line ("Just to be clear: …") is said only in place of the claim it answers, taken out of the reply
(``claim_removed``, by the tool loop: ``modules/tools/execution/claims_in_place.py``), never above
the text. Above the text go only the refused writes (``honesty_lines``), one line each, and none
when the reply carries the line in place, which names them. ``the_answer_takes_the_receipts`` (the
answer's additions) settles them when the loop has not; they go in the frame (``above``) and at the
top of the saved answer, never under it. FX-005: the turn's ``no_tool_call`` notice never says
again what the reply's line says (``says_nothing_was_done``).
"""
from __future__ import annotations

import functools
import re
from contextlib import aclosing
from contextvars import ContextVar
from typing import Any, AsyncGenerator, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

from consumers.chatbot.claim_check import READS_SAID, reads_put_in_front
from consumers.chatbot.claims_backed import (
    COMPLETED_ACTION, SAYS_DONE, claims_work_done, numbers_read, promised_unbacked, says_not_done, unbacked_where,
)
from consumers.chatbot.claims_by_kind import EACH_STEP_WAITS
from consumers.chatbot.claims_not_reports import AUTOMATIC_READS  # the folded read's action (N15-1 reads it too)
from consumers.chatbot.turn_parts import turn_parts, turn_parts_frames  # PRD-268 US-C12c
from modules.tools.execution.call_effects import (
    AGENT_SET, DOCUMENT_MAKES, GIVEN_AGAIN, NOT_A_STANDING_RULE, REVIEWED_BY_YOU, ROOM_LINKED, ROOM_LINKED_SAID,
    ROOM_THERE, ROOM_THERE_SAID, SENT_BACK, SIGN_IN_LINK_ONLY,
    SIGN_IN_NEEDED, STATUS_IGNORED_SAID, STEPS_CHECKED, STEPS_UNCHECKED, answers_in, command_exit_reason,
    command_failed, done_effects,
)
from modules.tools.execution.card_raised import ALREADY_WAITING, already_waiting, is_waiting, receipt_effect
from modules.tools.execution.claims_in_place import READ_AHEAD
from modules.tools.execution.composio_action import is_slug
from modules.tools.execution.key_card import looks_like_a_key  # PRD-287 US-502: a key is never a subject
from modules.tools.execution.owner_reasons import ACTS_ON, OWNER_REASON, SENT_WRONG, failed_inside, said_in
from modules.tools.execution.tool_execution_tracker import TRACKERS_MADE
from modules.tools.execution.turn_account import auto_speaks, is_read, thing_of, what_it_did

Receipt = Dict[str, Any]
Prefetched = Sequence[Tuple[str, Dict[str, Any]]]

PART = FRAME = LIVE_KEY = "receipts"
READ, WRITE = "read", "write"
DONE, REFUSED, SKIPPED, WAITING = "done", "refused", "skipped", "waiting"
REASON_CHARS = 200
SUBJECT_CHARS = 80
LOOKED_UP = "looked up"
FAILED = "it reported a failure"
# The automatic reads, folded: "read your documents and the board".
DOCUMENTS, BOARD = "your documents", "the board"
FOLD_EFFECT = "read {what}"
# Why a call was not run, in the owner's words (the tracker's own are written for the model).
SKIPPED_REPEAT = "the same request already ran in this reply"
SKIPPED_CAP = "this reply reached its limit for it"
_CAP_WORDS = ("limit", "ceiling")
# Where a card moved, by the status the board gives it (call_effects reads the owner's words).
_MOVES = {"done": "moved to Done", "cancelled": "moved to Cancelled", "assigned": "sent back to its agent",
          "review": "moved to Review", "in_progress": "started", "inbox": "moved to the Inbox",
          "blocked": "marked blocked"}
_SAID = {SENT_BACK: "sent back to its agent", AGENT_SET: "agent set",
         STEPS_CHECKED: EACH_STEP_WAITS, STEPS_UNCHECKED: "its steps run without your check",
         REVIEWED_BY_YOU: "card created, reviewed by you before it closes",  # FX-010 (D7)
         STATUS_IGNORED_SAID: "status ignored: a re-brief sends the card back by itself",  # FX-013
         GIVEN_AGAIN: "given to another agent; it runs again from its brief",  # N17-1
         NOT_A_STANDING_RULE: "saved as a memory, not a standing rule",  # N17-4 (F447)
         SIGN_IN_NEEDED: SIGN_IN_LINK_ONLY,  # PRD-286 Wave 4: a connect that handed over a sign-in link
         ROOM_LINKED: ROOM_LINKED_SAID, ROOM_THERE: ROOM_THERE_SAID}  # PRD-312 US-312-02: room made from chat
# Calls whose name reads badly as "<thing> <past verb>".
_OWN_WORDS = {"assign_tool_to_agent": "tool added", "unassign_tool_from_agent": "tool removed"}
DOCUMENT_MADE = "document made"   # F351: the calls that make a document the owner finds in Deliverables
GET_TASK = "platform_get_task"     # P256-FIX-N17-6: its answer on the owner's chat says whether a send-back went through
_NAME_KEYS = ("title", "document_title", "agent_name", "name", "filename", "file_name")
_CARD_KEYS = ("task_id", "task_number", "number")
_CARD_NUMBER = re.compile(r"#?0*(\d+(?:\.\d+)?)")   # a card's number however it is written (F449)
# The UI's pages for what a call touched (frontend/lib/ticket-links.ts, the agent page at /agents/<id>).
# PRD-292 D14: the section form, now Automatos Go (#79) reads it; old ?tab= links still redirect.
CARD_LINK = "/command-center/board?task_id={id}"
AGENT_LINK = "/agents/{id}"


def _refused(result: Any, action: str = "") -> bool:
    """The tracker's test (F108): a result that says it failed, or a failed ``sandbox_exec`` command."""
    if not isinstance(result, dict):
        return False
    return (result.get("success") is False or result.get("successful") is False
            or command_failed(action, result))


def _one_line(text: str, limit: int) -> str:
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    first = lines[0] if lines else ""
    return first if len(first) <= limit else first[: limit - 1].rstrip() + "…"


def _number(answers: Iterable[Dict[str, Any]], params: Dict[str, Any]) -> str:
    """The card's number as the board shows it: from the answer, else as the call gave it."""
    for answer in answers:
        task = answer.get("task") if isinstance(answer.get("task"), dict) else {}
        for said in (answer.get("number"), task.get("number")):
            if isinstance(said, str) and said.startswith("#"):
                return said
    for key in _CARD_KEYS:
        said = params.get(key)
        if isinstance(said, str) and said.strip().startswith("#"):
            return said.strip()
    return ""


def _name(answers: Sequence[Dict[str, Any]], params: Dict[str, Any]) -> str:
    for source in (*answers, params):
        for key in _NAME_KEYS:
            said = source.get(key)
            if isinstance(said, str) and said.strip() and not looks_like_a_key(said):
                return _one_line(said, SUBJECT_CHARS)
    return ""


def _subject(answers: Sequence[Dict[str, Any]], params: Dict[str, Any]) -> str:
    """The thing by number or name: card #0422, an agent, a document's title; '' when none is said."""
    return _number(answers, params) or _name(answers, params)


def _effect(action: str, params: Dict[str, Any], result: Any) -> str:
    """What a write did (or tried), in plain words."""
    tags = [effect.rsplit(":", 1)[-1] for effect in done_effects(action, params, result)]
    words = [_SAID.get(tag) or _MOVES.get(tag) or f"moved to {tag.replace('_', ' ')}" for tag in tags]
    if words:
        return ", ".join(dict.fromkeys(words))
    if any(stem in action for stem in DOCUMENT_MAKES):
        return DOCUMENT_MADE
    return _OWN_WORDS.get(action.removeprefix("platform_")) or what_it_did(action).lower()


def _link(answers: Sequence[Dict[str, Any]]) -> Optional[str]:
    """The page of the card or agent a done call's own answer names (this workspace's, by its answer)."""
    for key, page in (("task_id", CARD_LINK), ("agent_id", AGENT_LINK)):
        for answer in answers:
            said = answer.get(key)
            if isinstance(said, int) and not isinstance(said, bool):
                return page.format(id=said)
    return None


def _reason(action: str, answers: Sequence[Dict[str, Any]]) -> str:
    """Why a call was refused, in the owner's words (P256-FIX-N17-10, F449): the reason its refusal
    carries (``owner_reason``); else a driver's or validator's failure said plainly (``failed_inside``);
    else what the call said, on one line."""
    for answer in answers:
        said = said_in(answer, OWNER_REASON)
        if said:
            return _one_line(said, REASON_CHARS)
    for answer in answers:
        said = answer.get("error") or answer.get("message")
        if isinstance(said, str) and said.strip():
            return failed_inside(action, said) or _one_line(said, REASON_CHARS)
    return command_exit_reason(action, answers) or FAILED


def _acts_on(answers: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """The card a refusal named, as ``acts_on``, when it named one (F449)."""
    card = next((said for said in (said_in(answer, ACTS_ON) for answer in answers) if said), None)
    return {ACTS_ON: card} if card else {}


def receipt(action: str, params: Dict[str, Any], result: Any) -> Receipt:
    """The receipt of one call that ran: done, refused with its reason, or waiting for the
    owner's click (an ask: its card is raised, nothing is refused)."""
    params = params if isinstance(params, dict) else {}
    answers = answers_in(result)
    if is_waiting(result):
        return _waiting_receipt(action, _subject(answers, params), result)
    refused = _refused(result, action)
    reads = is_read(action)
    return {
        "action": action,
        "kind": READ if reads else WRITE,
        "status": REFUSED if refused else DONE,
        "subject": _subject(answers, params) or (thing_of(action) if reads else ""),
        "effect": LOOKED_UP if reads else _effect(action, params, result),
        "link": None if refused else _link(answers),
        "reason": _reason(action, answers) if refused else None,
        **(_acts_on(answers) if refused else {}),
    }


def _waiting_receipt(action: str, subject: str, result: Any) -> Receipt:
    """An ask: a write that waits for the owner's click, with no reason (it was not refused).
    P256-FIX-N17-3: one that met its card from an earlier turn is marked ``already_waiting``."""
    waiting = {"action": action, "kind": WRITE, "status": WAITING, "subject": subject,
               "effect": receipt_effect(result, action, subject), "link": None, "reason": None}
    return {**waiting, ALREADY_WAITING: True} if already_waiting(result) else waiting


def skipped_receipt(action: str, params: Dict[str, Any], why: str) -> Receipt:
    """The receipt of a call the turn did not run (a repeat, a cap)."""
    params = params if isinstance(params, dict) else {}
    reads = is_read(action)
    capped = any(word in (why or "").lower() for word in _CAP_WORDS)
    return {
        "action": action,
        "kind": READ if reads else WRITE,
        "status": SKIPPED,
        "subject": _subject([], params) or (thing_of(action) if reads else ""),
        "effect": LOOKED_UP if reads else _effect(action, params, None),
        "link": None,
        "reason": SKIPPED_CAP if capped else SKIPPED_REPEAT,
    }


def folded_reads(prefetched: Prefetched) -> Optional[Receipt]:
    """The automatic reads as ONE receipt: 'read your documents and the board'; None when none ran."""
    from consumers.chatbot.knowledge_prefetch import PREFETCH_TOOL

    names = {name for name, _args in prefetched}
    if not names:
        return None
    what = [place for place, read in ((DOCUMENTS, PREFETCH_TOOL in names), (BOARD, bool(names - {PREFETCH_TOOL})))
            if read]
    return {"action": AUTOMATIC_READS, "kind": READ, "status": DONE, "subject": "",
            "effect": FOLD_EFFECT.format(what=" and ".join(what)), "link": None, "reason": None}


def build_receipts(tracker: Any, prefetched: Prefetched = ()) -> List[Receipt]:
    """The turn's receipts, in order: its automatic reads (folded), each call that ran, each
    call it skipped. ``tracker`` is the loop's ToolExecutionTracker, or None when no loop ran."""
    folded = folded_reads(prefetched or ())
    ran = [receipt(action, params, result) for action, params, result in getattr(tracker, "outcomes", ())]
    not_run = [skipped_receipt(action, params, why) for action, params, why in getattr(tracker, "skipped", ())]
    return ([folded] if folded else []) + ran + not_run


def turn_receipts(loop_receipts: Optional[List[Receipt]], prefetched: Prefetched = ()) -> List[Receipt]:
    """The receipts of a whole turn: the loop's when the turn ran it (a forced synthesis keeps
    them), else the automatic reads alone; ``[]`` for a turn that ran nothing."""
    return list(loop_receipts) if loop_receipts is not None else build_receipts(None, prefetched)


def model_of(response: Any) -> Optional[str]:
    """The model that answered, when its provider says (``response.model``)."""
    model = getattr(response, "model", None)
    return model if isinstance(model, str) and model else None


def _frame_data(receipts: List[Receipt], model: Optional[str], above: Sequence[str]) -> Dict[str, Any]:
    data: Dict[str, Any] = {"receipts": list(receipts)}
    if model:
        data["model"] = model
    if above:
        data[ABOVE] = list(above)
    return data


def receipts_frame(handler: Any, receipts: List[Receipt], model: Optional[str] = None,
                   above: Sequence[str] = ()) -> str:
    """The one ``receipts`` frame of a turn, with the model that answered when it is known and
    the lines the reply carries above its text (US-002) when there are any."""
    return handler.format_aisdk_data(FRAME, _frame_data(receipts, model, above))


def receipts_frames(handler: Any, receipts: List[Receipt], model: Optional[str] = None,
                    above: Sequence[str] = ()) -> Tuple[str, ...]:
    """The same data on a ``tool-data`` frame (under ``LIVE_KEY``), then the frame. The web
    chat's stream reader hands a ``tool-data`` frame to its data callback, where the live
    message takes its receipts (frontend lib/chat/use-chat-with-receipts.ts); it passes over a
    frame type it does not know."""
    live = handler.format_aisdk_tool_data({LIVE_KEY: _frame_data(receipts, model, above)})
    return live, receipts_frame(handler, receipts, model, above)


# ── US-002: one honesty rule, from the receipts alone ──────────────────────
# A refused write gets its own line above the text: in the frame (``above``) live, at the top
# of the saved answer on reload. A claim no done write backs is answered in its own place in
# the reply, never here (P256-FIX-N15-2).
ABOVE = "above"
TRIED_LINE = "I tried to {what} and it didn't go through: {reason}."
# How a refused write is named in "I tried to <what>": the board's own words where a call's
# name reads badly, else "<verb> the <thing>".
_TRIED = {"update_task_status": "move the card", "update_task": "change the card", "send_back": "send the card back",
          "assign_tool_to_agent": "give the agent that tool",
          "unassign_tool_from_agent": "take that tool off the agent",
          "store_memory": "save that to memory", "execute_playbook": "run the playbook",
          "sandbox_exec": "run the command"}
_VERBS = ("create", "update", "delete", "cancel", "assign", "approve", "reject", "schedule", "run", "send", "submit",
          "install", "pause", "resume", "upload", "add", "remove", "publish", "set", "generate", "make", "move", "post")


def _call_name(action: str) -> str:
    """A call's name as "I tried to <what>" reads it: a platform call's without its prefix, a Composio
    slug's words after its toolkit (P256-FIX-N17-5: GMAIL_SEND_EMAIL is "send_email")."""
    if is_slug(action):
        return "_".join(action.lower().split("_")[1:])
    return action.lower().removeprefix("platform_")


def tried(r: Receipt) -> str:
    """A refused write in plain words, for "I tried to <what>": "move the card #0422", "send the email"."""
    name = _call_name(r["action"])
    verb = name.split("_")[0]
    what = _TRIED.get(name) or (f"{verb} the {thing_of(name)}" if verb in _VERBS else "do that")
    subject = r.get("subject") or ""
    if not subject:
        return what
    return f"{what} {subject}" if subject.startswith("#") else f'{what} "{subject}"'


def _settles(later: Receipt, refusal: Receipt) -> bool:
    """Whether a later write settles a refusal: it went through or waits for the owner's click, and it is
    the same action, or it acts on the card the refusal named (P256-FIX-N17-10, F449: a new card refused as
    a copy of #1746, then #1746 sent back, is the send-back the owner asked for)."""
    if later.get("status") not in (DONE, WAITING):
        return False
    card = _card_number(refusal.get(ACTS_ON))
    return later["action"] == refusal["action"] or bool(card) and _card_number(later.get("subject")) == card


def _card_number(said: Any) -> str:
    """A card's number as digits ("1746" for "#1746", "#01746" or "1746"); '' for anything else."""
    match = _CARD_NUMBER.fullmatch(str(said or "").strip())
    return match.group(1) if match else ""


def refused_writes_left(writes: Sequence[Receipt]) -> List[Receipt]:
    """The refused writes still standing, the first of each action: a refusal is settled by a later done
    write of the same action, or a later one waiting for the owner's click (P256-FIX-N17-5, F446: a refused
    change then the card raised for it is an ask, not a failure), or a later one on the card it named."""
    left: Dict[str, Receipt] = {}
    for at, r in enumerate(writes):
        if r.get("status") != REFUSED or r["action"] in left:
            continue
        if not any(_settles(w, r) for w in writes[at + 1:]):
            left[r["action"]] = r
    return list(left.values())


def _reason_said(refusal: Receipt, writes: Sequence[Receipt]) -> str:
    """The reason a line gives for a standing refusal: its action's first reason from it on that is not the
    call's shape (F449, ask 38: a call sent wrong, then sent right and failed, names the failure)."""
    at = next(i for i, w in enumerate(writes) if w is refusal)
    reasons = [w.get("reason") or FAILED for w in writes[at:]
               if w["action"] == refusal["action"] and w.get("status") == REFUSED]
    return next((said for said in reasons if said != SENT_WRONG), reasons[0])


def honesty_lines(receipts: Sequence[Receipt], answer: str) -> List[str]:
    """The lines above the answer: one per write that was refused (``refused_writes_left``). A write that
    waits for the owner's click (FX-004) is neither done nor refused: it writes no "I tried to" line.
    P256-FIX-N15-2: never the not-done line, which is said only in place of the claim it answers
    (``claim_removed``); an answer that carries it has nothing above, since that line names the
    refused writes too. PRD-318 US-202.2: a plain connect/reconnect sentence paired with a connect card
    already explains the stop, so no redundant "I tried to" banner goes above it.
    F449: each line once (ask 370 said the same line twice)."""
    from consumers.chatbot.turn_parts import is_plain_connect_message

    if says_not_done(answer) or is_plain_connect_message(answer):
        return []
    writes = [r for r in receipts if r.get("kind") == WRITE]
    lines = [TRIED_LINE.format(what=tried(r), reason=_reason_said(r, writes).rstrip(". "))
             for r in refused_writes_left(writes)]       # one line per action
    return list(dict.fromkeys(lines))


def _asks(writes: Iterable[Receipt]) -> bool:
    """Whether a write of the turn waits for the owner's click (its card raised)."""
    return any(r.get("status") == WAITING for r in writes)


def _raised(writes: Iterable[Receipt]) -> bool:
    """Whether a write of the turn raised a card this turn (P256-FIX-N17-3: not one met again)."""
    return any(r.get("status") == WAITING and not r.get(ALREADY_WAITING) for r in writes)


def _done_reads(receipts: Iterable[Receipt]) -> List[Receipt]:
    """The turn's reads that went through: what they name was found, not done (P256-FIX-RVW-34)."""
    return [r for r in receipts if r.get("kind") == READ and r.get("status") == DONE]


def unbacked_claim(answer: str, outcomes: Iterable[Tuple[str, Dict[str, Any], Any]],
                   promises: Optional[bool] = True) -> Optional[str]:
    """FX-007, F108's nudge from the receipts: the verb of the answer's first claim that no done
    write of the calls so far backs (``outcomes``: the loop tracker's), "done" for a claim that says
    only that ("Done.", "it's now on your board", "it's been done"), else None. P256-FIX-RVW-7: a
    participle in no family ("I've prepared a summary") is never nudged (the line above the answer
    still reads it), and an agent's run (``promises`` False; None: the turn's lane decides) is held
    only to its first-person claims: "It has been cancelled" in its customer draft is its writer's voice.
    P256-FIX-RVW-30: "I've raised a card…" after an ask for the owner's click is backed by it; RVW-34:
    "#0365 has been cancelled" after a read of #0365 is what the read found."""
    found = unbacked_sentences(answer, outcomes, promises)
    return found[0][0] if found else None


def unbacked_sentences(answer: str, outcomes: Iterable[Tuple[str, Dict[str, Any], Any]],
                       promises: Optional[bool] = True, own_only: bool = False) -> List[Tuple[str, str]]:
    """Each claim ``unbacked_claim`` reads, with the sentence that makes it (marks off): (its verb,
    "done" for a bare claim; the sentence). P256-FIX-N15-1 takes those sentences out of the reply.
    P256-FIX-N17-5: ``own_only``, only the writer's own reports (``claims_backed._own``). P256-FIX-N17-6:
    a send-back the turn's read of a card shows went through is that read's finding (``_sent_back_found``)."""
    outcomes = list(outcomes)
    ran = [receipt(action, params, result) for action, params, result in outcomes]
    writes = [r for r in ran if r["kind"] == WRITE]
    done_writes = [r for r in writes if r["status"] == DONE]
    unbacked = unbacked_where(answer, done_writes, first_person=not auto_speaks(promises), waiting=_asks(writes),
                              reads=_done_reads(ran), raised=_raised(writes), own_only=own_only,
                              found_sent_back=_sent_back_found(outcomes, ran))
    return [(verb or "done", sentence) for verb, known, sentence in unbacked if known or verb in SAYS_DONE]


def _sent_back_found(outcomes: Sequence[Tuple[str, Dict[str, Any], Any]], ran: Sequence[Receipt]) -> FrozenSet[str]:
    """The numbers read by each done platform_get_task whose answer shows a send-back that went through
    (``task.sent_back.went_through``, services.ticket_redo.send_back_seen)."""
    return numbers_read([r for (action, _params, result), r in zip(outcomes, ran)
                         if action == GET_TASK and r["kind"] == READ and r["status"] == DONE and _went_through(result)])


def _went_through(result: Any) -> bool:
    for answer in answers_in(result):
        task = answer.get("task") if isinstance(answer.get("task"), dict) else {}
        said = task.get("sent_back") if isinstance(task.get("sent_back"), dict) else {}
        if said.get("went_through") is True:
            return True
    return False


def unbacked_promise(answer: str, outcomes: Iterable[Tuple[str, Dict[str, Any], Any]]) -> Optional[str]:
    """P256-FIX-RVW-37 (F261-A): the family verb the answer's last sentence announces now ("I will now send
    …") that no done write of the calls so far backs, else None: the tool loop's announced-step nudge."""
    writes = [r for r in (receipt(action, params, result) for action, params, result in outcomes) if r["kind"] == WRITE]
    return promised_unbacked(answer, [r for r in writes if r["status"] == DONE], waiting=_asks(writes))


def with_lines_above(answer: str, above: Sequence[str]) -> str:
    """The saved answer: the honesty lines first, then the text."""
    return "\n\n".join([*above, answer]) if above else answer


# ── the turn ───────────────────────────────────────────────────────────────
# One value per variable, set by the turn's seams, never mutated: whether a chat turn is
# running, its automatic reads, its loop's receipts once the loop ended, the model that
# answered, whether its frame went out, and the lines above its answer (US-002) once settled.
_IN_TURN: ContextVar[bool] = ContextVar("receipts_in_turn", default=False)
_PREFETCHED: ContextVar[Prefetched] = ContextVar("receipts_prefetched", default=())
_LOOP: ContextVar[Optional[List[Receipt]]] = ContextVar("receipts_loop", default=None)
_MODEL: ContextVar[Optional[str]] = ContextVar("receipts_model", default=None)
_SENT: ContextVar[bool] = ContextVar("receipts_sent", default=False)
_ABOVE: ContextVar[Optional[List[str]]] = ContextVar("receipts_above", default=None)
_VISITOR: ContextVar[bool] = ContextVar("receipts_visitor", default=False)
_PARTS: ContextVar[Tuple[Dict[str, Any], ...]] = ContextVar("receipts_turn_parts", default=())  # PRD-268 US-C12c

Stream = Callable[..., AsyncGenerator[Any, None]]
Additions = Callable[[Any, Any], List[str]]
Parts = Callable[..., List[Dict[str, Any]]]


def current_receipts() -> Optional[List[Receipt]]:
    """This chat turn's receipts: its loop's once the loop ended, else its automatic reads
    (``[]`` when nothing ran); None outside a chat turn."""
    if not _IN_TURN.get():
        return None
    return turn_receipts(_LOOP.get(), _PREFETCHED.get())


def _settle_above(receipts: Sequence[Receipt], answer: str) -> List[str]:
    """The turn's lines above its answer, decided once from its receipts and its answer. A public
    widget visitor's turn has none (F155: a refused call's reason is the platform's, not theirs)."""
    above = [] if _VISITOR.get() else honesty_lines(receipts, answer)
    _ABOVE.set(above)
    return above


def says_nothing_was_done(answer: str) -> bool:
    """Whether ``answer`` carries the not-done line in place of a claim (FX-005, P256-FIX-N15-2: the
    one producer of that line is ``claim_removed``). Another notice that would say the same defers to it."""
    return says_not_done(answer)


def _frames_once(chat: Any, receipts: List[Receipt], model: Optional[str],
                 above: Sequence[str] = ()) -> Tuple[str, ...]:
    """The turn's frame, the first time it is asked for, then its parts' (PRD-268 US-C12c). A public
    widget visitor is sent none (F155: a visitor sees no internals); both are still saved with the message."""
    handler = getattr(chat, "streaming_handler", None)
    if _SENT.get() or handler is None:
        return ()
    _SENT.set(True)
    if getattr(chat, "widget_mode", False):
        return ()
    return (*receipts_frames(handler, receipts, model, above), *turn_parts_frames(handler, _PARTS.get()))


def writes_its_receipts(turn: Stream) -> Stream:
    """Wrap ``StreamingChatService.stream_response_with_agent``: every turn has receipts,
    whichever agent answers it. A turn that ran no loop sends its frame before its finish. A turn
    closed early (``aclose``: the reader went away) is closed here too, in the same task, so the
    scopes it opened (whose turn it is, PRD-274) end with it instead of when it is collected."""
    @functools.wraps(turn)
    async def wrapped(chat: Any, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
        for var, fresh in ((_IN_TURN, True), (_PREFETCHED, ()), (_LOOP, None), (_MODEL, None), (_SENT, False),
                           (_ABOVE, None), (_VISITOR, bool(getattr(chat, "widget_mode", False))), (READS_SAID, ""),
                           (_PARTS, ())):
            var.set(fresh)
        handler = getattr(chat, "streaming_handler", None)
        finish = handler.format_aisdk_finish() if handler is not None else None
        try:
            async with aclosing(turn(chat, *args, **kwargs)) as chunks:
                async for chunk in chunks:
                    frames = (_frames_once(chat, current_receipts() or [], _MODEL.get(), _ABOVE.get() or ())
                              if finish and chunk == finish else ())
                    for frame in frames:
                        yield frame
                    yield chunk
        finally:
            _IN_TURN.set(False)
    return wrapped


def its_reads_are_receipted(retrieval_first: Stream) -> Stream:
    """Wrap ``StreamingChatService._retrieval_first``: the turn keeps its automatic reads
    (``prefetched``, filled by the reads under it) for the folded read receipt, and what the
    notes they added say, so a number they quote is no invented id (F187, RVW-8)."""
    @functools.wraps(retrieval_first)
    async def wrapped(chat: Any, latest_text: str, llm_messages: List[Dict[str, Any]], agent_runtime: Any,
                      chat_id: str, prefetched: List[Any]) -> AsyncGenerator[Any, None]:
        _PREFETCHED.set(prefetched)
        before = {id(message) for message in llm_messages}
        try:
            async for frame in retrieval_first(chat, latest_text, llm_messages, agent_runtime, chat_id, prefetched):
                yield frame
        finally:
            reads_put_in_front([message for message in llm_messages if id(message) not in before])
    return wrapped


def the_loop_writes_receipts(loop: Stream) -> Stream:
    """Wrap ``StreamingChatService._stream_tool_loop``: once the loop ends, its receipts are
    built from its own tracker (the first one made while it runs) and its frame goes out,
    before the answer's additions, with the lines above the answer (US-002). An answer that
    came back empty is forced once more by the turn: its frame then goes out before the finish.
    P256-FIX-N17-5: the loop's executor is told whether the turn read before it (``prefetched``).
    PRD-268 US-C12c: the turn's parts are built from the same tracker and the loop's answer."""
    @functools.wraps(loop)
    async def wrapped(chat: Any, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
        made: List[Any] = []
        TRACKERS_MADE.set(made)
        READ_AHEAD.set(bool(kwargs.get("prefetched")))
        try:
            async for chunk in loop(chat, *args, **kwargs):
                final = chunk.get("_final_response") if isinstance(chunk, dict) else None
                if final is not None:
                    receipts = build_receipts(made[0] if made else None, kwargs.get("prefetched") or ())
                    _LOOP.set(receipts)
                    _PARTS.set(turn_parts(final, made[0] if made else None))
                    answer = getattr(final, "content", None)
                    frames = _frames_once(chat, receipts, model_of(final), _settle_above(receipts, answer)) \
                        if answer else ()
                    for frame in frames:
                        yield frame
                yield chunk
        finally:
            TRACKERS_MADE.set(None)
            READ_AHEAD.set(False)
    return wrapped


def notes_the_answering_model(answer_additions: Additions) -> Additions:
    """Wrap ``StreamingChatService._answer_additions``: the model of the round that answered
    (the loop's, a forced synthesis', or the first reply's) is the frame's."""
    @functools.wraps(answer_additions)
    def wrapped(f187_verdict: Any, final_round: Any) -> List[str]:
        _MODEL.set(model_of(final_round))
        return answer_additions(f187_verdict, final_round)
    return wrapped


def the_answer_takes_the_receipts(answer_additions: Additions) -> Additions:
    """Wrap ``StreamingChatService._answer_additions`` (US-002): the lines above the answer (its
    refused writes) are settled from the turn's receipts and the answer that is kept (the first
    reply, a forced synthesis), unless the loop already settled them on its own answer. Nothing is
    added under the text: the lines go above it, in the frame and in the saved answer."""
    @functools.wraps(answer_additions)
    def wrapped(f187_verdict: Any, final_round: Any) -> List[str]:
        if _IN_TURN.get() and _ABOVE.get() is None:
            _settle_above(current_receipts() or [], getattr(final_round, "content", None) or "")
        return answer_additions(f187_verdict, final_round)
    return wrapped


def saves_the_turns_receipts(reply_parts: Parts) -> Parts:
    """Wrap ``narration.reply_parts``: the message a chat turn saves carries its receipts, and
    its answer starts with the lines the receipts put above it (US-002). PRD-268 US-C12c: the
    turn's parts follow its text part."""
    @functools.wraps(reply_parts)
    def wrapped(reasoning: str, narration: str, answer: str,
                receipts: Optional[List[Receipt]] = None) -> List[Dict[str, Any]]:
        if receipts is not None:
            return reply_parts(reasoning, narration, answer, receipts)
        saved = reply_parts(reasoning, narration, with_lines_above(answer, _ABOVE.get() or ()), current_receipts())
        return [*saved, *_PARTS.get()] if _IN_TURN.get() else saved
    return wrapped


__all__ = ["ABOVE", "AUTOMATIC_READS", "COMPLETED_ACTION", "DONE", "FRAME", "LIVE_KEY", "PART",
           "READ", "REFUSED", "SKIPPED", "TRIED_LINE", "WAITING", "WRITE", "build_receipts", "claims_work_done",
           "current_receipts", "folded_reads", "honesty_lines", "its_reads_are_receipted", "model_of", "notes_the_answering_model",
           "receipt", "receipts_frame", "receipts_frames", "refused_writes_left", "saves_the_turns_receipts",
           "says_nothing_was_done", "skipped_receipt",
           "the_answer_takes_the_receipts", "the_loop_writes_receipts", "tried", "turn_receipts", "unbacked_claim",
           "unbacked_promise", "unbacked_sentences", "with_lines_above",
           "writes_its_receipts"]
