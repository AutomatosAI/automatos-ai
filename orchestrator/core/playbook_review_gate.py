"""PRD-298: a Playbook's review step can send the work back, a bounded number of
times, then a person decides.

A step may carry ``"review_gate": {"send_back_to": <order>, "max_loops": <1-5>}``.
The run adds an instruction to that step's prompt, and the step ends its answer
with a JSON verdict: approve (the run goes on), request_changes (the run goes back
to the ``send_back_to`` step with the feedback, at most ``max_loops`` times) or
escalate (the run stops and asks the owner). A verdict that cannot be read also
stops for the owner; it is never taken as approve. A verdict routes the run and
grants nothing: no approval, merge or deploy.

This module holds the gate's rules as pure functions, and ``GatedRun``, the one
piece of state a run keeps for them: where the step loop goes next, and each
gate's rounds. ``api/recipe_executor.py`` runs it; the save checks
(``WorkflowTemplate.validate_steps`` and Auto's step tools) call
``review_gate_problem``.

Orders. A gate names its target by the order the run gives a step: the executor
sorts the steps by ``order`` (a step without one sorts as 0) and gives a step
without one its place from 1. ``run_orders`` and ``GatedRun`` read orders exactly
that way, so a gate checked on save points at the step the run sends back to.

The record. Every run of a step appends one result to ``step_results``. A gate
step's result carries ``review`` (``round`` is the gate's review number in the
run, from 1); a step that runs again because a gate sent the work back carries
``review_round``, the send-back's number (from 1). Work redone in send-back
round k is reviewed by review k + 1. ``latest_per_step``, ``result_shown`` and
``stored_answer`` read those stored results for the services that score, learn
from, remember and show a run.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

REVIEW_GATE_KEY = "review_gate"
SEND_BACK_TO = "send_back_to"
MAX_LOOPS = "max_loops"
GATE_FIELDS = frozenset({SEND_BACK_TO, MAX_LOOPS})
DEFAULT_MAX_LOOPS = 2
MIN_LOOPS = 1
MAX_LOOPS_CAP = 5
STOP = "stop"
SKIP = "skip"

# How much of the reviewer's feedback the sent-back step is given, the record
# keeps and the owner's question carries (the question itself is kept to
# services.cli_host_service.MAX_ASK_QUESTION_KEPT).
FEEDBACK_MAX_CHARS = 4000
RECORDED_FEEDBACK_MAX_CHARS = 1000
QUESTION_FEEDBACK_MAX_CHARS = 600
# How much of its own last answer a sent-back step is given to redo.
PREVIOUS_ANSWER_MAX_CHARS = 6000
# The verdict ends the answer: only this much of its end is searched.
VERDICT_SCAN_CHARS = 20000

APPROVE = "approve"
REQUEST_CHANGES = "request_changes"
ESCALATE = "escalate"
UNREADABLE = "unreadable"
VERDICTS = frozenset({APPROVE, REQUEST_CHANGES, ESCALATE})

# What a gate did with its verdict (the record's ``outcome``).
CONTINUED = "continued"
SENT_BACK = "sent_back"
ASKED_OWNER = "asked_owner"

# Why a gate stopped the run for the owner.
ROUNDS_USED = "rounds_used"
ESCALATED = "escalated"
NO_VERDICT = "no_verdict"
NO_TARGET = "no_target"

# The keys a step's compact result may carry (api.recipe_executor._build_compact_step_result).
REVIEW_KEY = "review"
REVIEW_ROUND_KEY = "review_round"
RECORD_KEYS = (REVIEW_ROUND_KEY, REVIEW_KEY)
# Where a stored step result keeps the step's answer, in the order read: a compact
# result keeps its first characters as ``output_preview``; a result stored as the
# run built it (a skipped step's) keeps ``output``.
STORED_ANSWER_KEYS = ("output_preview", "output")

_SEPARATORS = re.compile(r"[\s\-]+")
_EMPTY_FENCE = re.compile(r"```[A-Za-z0-9_-]*\s*```")

_STOP_TEXT = {
    ROUNDS_USED: ("The review at step {gate} sent the work back {times}, the most it may, "
                  "and still asks for changes."),
    ESCALATED: "The review at step {gate} asked for a person to decide.",
    NO_VERDICT: ("The review at step {gate} gave no verdict that could be read (approve, request_changes "
                 "or escalate), so nothing was assumed."),
    NO_TARGET: ("The review at step {gate} asked for changes, but the step it sends the work back to "
                "is not in this Playbook."),
}
_STOP_ASK = "Tell the run how to go on."


# ---------------------------------------------------------------------------
# A step's gate and the orders a run gives the steps
# ---------------------------------------------------------------------------

def _whole_number(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _document_step_type() -> str:
    # core.models.core imports this module; it is fully loaded by the time this runs.
    from core.models.core import PLAYBOOK_DOCUMENT_STEP

    return PLAYBOOK_DOCUMENT_STEP


def gate_of(step: Any) -> Optional[Dict[str, Any]]:
    """The gate ``step`` runs with, ``{send_back_to, max_loops}``, or None when it
    has none. ``max_loops`` is held to 1-5 whatever is stored, so a run is always
    bounded; a document step never runs a gate (refused on save)."""
    raw = step.get(REVIEW_GATE_KEY) if isinstance(step, dict) else None
    if not isinstance(raw, dict) or step.get("type") == _document_step_type():
        return None
    loops = _whole_number(raw.get(MAX_LOOPS))
    loops = DEFAULT_MAX_LOOPS if loops is None else min(max(loops, MIN_LOOPS), MAX_LOOPS_CAP)
    return {SEND_BACK_TO: _whole_number(raw.get(SEND_BACK_TO)), MAX_LOOPS: loops}


def error_handling_of(step: Dict[str, Any]) -> str:
    """The step's ``error_handling``: always ``stop`` on a gate step (PRD-298 §4.6),
    so a review that did not run ends the run."""
    return STOP if gate_of(step) else step.get("error_handling", STOP)


def _run_sequence(steps: List[Dict[str, Any]]) -> List[Tuple[int, Any]]:
    """``(place in steps, order)`` in the order a run takes them."""
    ranked = sorted(range(len(steps)), key=lambda i: steps[i].get("order", 0))
    return [(i, steps[i].get("order", place + 1)) for place, i in enumerate(ranked)]


def run_orders(steps: List[Dict[str, Any]]) -> List[Any]:
    """Each step's order as a run gives it, by its place in ``steps``."""
    by_place = dict(_run_sequence(steps))
    return [by_place[i] for i in range(len(steps))]


def _target_place(steps: List[Dict[str, Any]], gate_place: int, send_back_to: Any) -> Optional[int]:
    """Where in ``steps`` the step a gate at ``gate_place`` sends back to is: the
    first step the run takes before the gate with that order; None when none is."""
    sequence = _run_sequence(steps)
    run_place = next(n for n, (i, _order) in enumerate(sequence) if i == gate_place)
    return next((i for i, order in sequence[:run_place] if order == send_back_to), None)


# ---------------------------------------------------------------------------
# Checked when it is saved (PRD-298 §4.2)
# ---------------------------------------------------------------------------

def _shape_problem(step: Dict[str, Any], gate: Any) -> Optional[str]:
    if not isinstance(gate, dict):
        return "must be an object: {\"send_back_to\": <step order>, \"max_loops\": <1-5>}"
    extra = sorted(str(key) for key in set(gate) - GATE_FIELDS)
    if extra:
        return f"takes only send_back_to and max_loops, not {', '.join(extra)}"
    if step.get("type") == _document_step_type():
        return "a generate_document step cannot review; put the gate on the agent step that does"
    if step.get("error_handling") == SKIP:
        return "a review step cannot be skipped: its error_handling must be stop"
    loops = gate.get(MAX_LOOPS, DEFAULT_MAX_LOOPS)
    if _whole_number(loops) is None or not MIN_LOOPS <= loops <= MAX_LOOPS_CAP:
        return f"max_loops must be a whole number from {MIN_LOOPS} to {MAX_LOOPS_CAP}"
    return None


def _target_problem(steps: List[Dict[str, Any]], place: int, gate: Dict[str, Any]) -> Optional[str]:
    target = _whole_number(gate.get(SEND_BACK_TO))
    if target is None:
        return "send_back_to must be a whole number: the order of the earlier step that redoes the work"
    found = _target_place(steps, place, target)
    if found is None:
        named = target in run_orders(steps)
        return (f"send_back_to {target} names this step or a later one; it must name an earlier step"
                if named else f"send_back_to {target} names no step of this Playbook")
    if steps[found].get("type") == _document_step_type():
        return f"send_back_to {target} names a generate_document step; it must name an agent step"
    return None


def review_gate_problem(steps: Any) -> Optional[str]:
    """Why ``steps`` (as they will be stored) carry a review gate that could not
    work, naming the step; None when every gate can (or there is none). A list
    that is not all objects is left to the caller's own checks."""
    if not isinstance(steps, list) or not all(isinstance(step, dict) for step in steps):
        return None
    gated = [i for i, step in enumerate(steps) if step.get(REVIEW_GATE_KEY) is not None]
    if not gated:
        return None
    try:
        orders = run_orders(steps)
    except TypeError:
        return "A Playbook with a review gate needs every step's order to be a whole number."
    for place in gated:
        gate = steps[place][REVIEW_GATE_KEY]
        problem = _shape_problem(steps[place], gate) or _target_problem(steps, place, gate)
        if problem:
            return f"Step {orders[place]}'s review_gate: {problem}."
    return None


def _has_gates(steps: List[Any]) -> bool:
    """Whether ``steps`` are all objects and one carries a gate."""
    return (all(isinstance(step, dict) for step in steps)
            and any(isinstance(step.get(REVIEW_GATE_KEY), dict) for step in steps))


def gates_following_their_steps(before: List[Any], after: List[Any],
                                moved: Callable[[int], Optional[int]]) -> List[Any]:
    """``after`` (a new list) with each gate re-pointed at the step it named in
    ``before``, for an edit that moves steps (Auto adds or deletes one).
    ``moved(place)`` is a step's new place, or None when it is gone; a gate whose
    step is gone is left as it was, for the caller to refuse."""
    if not _has_gates(before) or not all(isinstance(step, dict) for step in after):
        return list(after)
    new_orders, result = run_orders(after), list(after)
    for place, step in enumerate(before):
        gate, new_place = step.get(REVIEW_GATE_KEY), moved(place)
        if not isinstance(gate, dict) or new_place is None:
            continue
        target = _target_place(before, place, gate.get(SEND_BACK_TO))
        target_now = moved(target) if target is not None else None
        if target_now is not None:
            result[new_place] = {**after[new_place], REVIEW_GATE_KEY: {**gate, SEND_BACK_TO: new_orders[target_now]}}
    return result


def gates_sending_back_to(steps: List[Any], place: int) -> List[Any]:
    """The orders of the steps whose gate sends the work back to the step at ``place``."""
    if not _has_gates(steps):
        return []
    orders = run_orders(steps)
    return [orders[i] for i, step in enumerate(steps) if isinstance(step.get(REVIEW_GATE_KEY), dict)
            and _target_place(steps, i, step[REVIEW_GATE_KEY].get(SEND_BACK_TO)) == place]


# ---------------------------------------------------------------------------
# The verdict (PRD-298 §4.3)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Verdict:
    """A gate step's verdict (``unreadable`` when there is none) and its feedback."""

    verdict: str
    feedback: str

    @property
    def readable(self) -> bool:
        return self.verdict != UNREADABLE


def _verdict_objects(text: str) -> List[Tuple[int, int, Dict[str, Any]]]:
    """Every JSON object in ``text`` with a ``verdict`` key, as ``(start, end, object)``."""
    decoder, found = json.JSONDecoder(), []
    at = text.find("{")
    while at != -1:
        try:
            value, end = decoder.raw_decode(text, at)
        except ValueError:
            value, end = None, at
        if isinstance(value, dict) and "verdict" in value:
            found.append((at, end, value))
            at = text.find("{", end)
        else:
            at = text.find("{", at + 1)
    return found


def _verdict_name(value: Any) -> Optional[str]:
    name = _SEPARATORS.sub("_", value.strip().lower()) if isinstance(value, str) else None
    return name if name in VERDICTS else None


def _feedback_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(f"- {item}" for item in value if str(item).strip())
    return json.dumps(value) if isinstance(value, dict) and value else ""


def parse_verdict(answer: Any) -> Verdict:
    """The verdict at the end of a gate step's answer: the last JSON object with a
    ``verdict`` key, in a code fence or not. Case, spaces and hyphens are forgiven
    (``REQUEST CHANGES``). No such object, a value outside the three, or text that
    is not JSON is ``unreadable``, never approve. The feedback is the object's
    ``feedback``, else the rest of the answer."""
    text = str(answer or "")
    offset = max(0, len(text) - VERDICT_SCAN_CHARS)
    found = _verdict_objects(text[offset:])
    verdict = _verdict_name(found[-1][2].get("verdict")) if found else None
    if verdict is None:
        return Verdict(UNREADABLE, text.strip())
    start, end, obj = found[-1]
    rest = _EMPTY_FENCE.sub("", text[:offset + start] + text[offset + end:]).strip()
    return Verdict(verdict, _feedback_text(obj.get("feedback")) or rest)


def answer_for_owner_check(step: Dict[str, Any], output: Any) -> Any:
    """What the owner-question wording checks read of a step's answer: nothing on a
    gate step whose verdict can be read, since a reviewer's findings read like
    requests (PRD-298 D12). An explicit ask (the ask tool) still stops the run."""
    return "" if gate_of(step) and parse_verdict(output).readable else output


# ---------------------------------------------------------------------------
# What the steps and the owner are told
# ---------------------------------------------------------------------------

def _capped(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else f"{text[:limit].rstrip()}\n[Cut at {limit:,} characters.]"


def verdict_instruction(gate: Dict[str, Any]) -> str:
    """The instruction added to the end of a gate step's prompt (PRD-298 D11). Its
    braces are JSON, never a placeholder: it is added after the placeholder checks."""
    target = gate.get(SEND_BACK_TO)
    return (
        "## Your verdict\n"
        "This step reviews earlier work, and the run acts on your verdict. End your answer with one JSON "
        "object and nothing after it, for example:\n"
        '{"verdict": "request_changes", "feedback": "What must change, point by point."}\n'
        f"verdict is approve (the work can go on), request_changes (send it back to step {target} to be "
        f"redone, at most {gate.get(MAX_LOOPS)} times; say in feedback exactly what must change) or "
        "escalate (a person must decide). The verdict only routes this run: it approves nothing else."
    )


def feedback_block(feedback: str, round_no: int, max_loops: int, gate_order: Any, previous: str = "") -> str:
    """What the sent-back step's prompt ends with: the send-back, its round, the
    feedback, then the step's own previous answer (the work the feedback is about)."""
    block = (
        f"## The review sent this work back (round {round_no} of at most {max_loops})\n"
        f"The review at step {gate_order} asked for changes. Redo the work so that it meets every point "
        "below; the review then checks it again.\n\n"
        f"{_capped(feedback, FEEDBACK_MAX_CHARS) or '(The review gave no feedback.)'}"
    )
    answer = _capped(previous, PREVIOUS_ANSWER_MAX_CHARS)
    return f"{block}\n\n### Your previous answer\n{answer}" if answer else block


def review_again_block(review_no: int, asked: str) -> str:
    """What a gate step's prompt carries, before the verdict instruction, when its
    last review in this run sent the work back: what it asked for then."""
    return (
        f"## You reviewed this work before\n"
        f"This is review {review_no} of this work at this step. Last time you asked for these changes:\n\n"
        f"{_capped(asked, FEEDBACK_MAX_CHARS) or '(You gave no feedback.)'}\n\n"
        "Check that they were made, then review the work as it is now."
    )


def owner_question_text(reason: str, gate_order: Any, verdict: Verdict, rounds_used: int) -> str:
    """The owner's question when a gate stops the run (PRD-298 §4.5): what happened,
    then the reviewer's last feedback."""
    times = "once" if rounds_used == 1 else f"{rounds_used} times"
    head = _STOP_TEXT[reason].format(gate=gate_order, times=times)
    said = _capped(verdict.feedback, QUESTION_FEEDBACK_MAX_CHARS)
    return f"{head} {_STOP_ASK}\n\nThe review said: {said}" if said else f"{head} {_STOP_ASK}"


def decide(verdict: str, rounds_used: int, max_loops: int, has_target: bool) -> Tuple[str, Optional[str]]:
    """(outcome, why the run stops for the owner or None) for a gate's verdict (PRD-298 §4.4)."""
    if verdict == APPROVE:
        return CONTINUED, None
    if verdict == ESCALATE:
        return ASKED_OWNER, ESCALATED
    if verdict != REQUEST_CHANGES:
        return ASKED_OWNER, NO_VERDICT
    if rounds_used >= max_loops:
        return ASKED_OWNER, ROUNDS_USED
    return (SENT_BACK, None) if has_target else (ASKED_OWNER, NO_TARGET)


def review_record(verdict: Verdict, outcome: str, review_no: int, max_loops: int,
                  sent_back_to: Any) -> Dict[str, Any]:
    """A gate step's ``review`` entry in ``step_results`` (PRD-298 §4.7)."""
    return {"verdict": verdict.verdict, "feedback": _capped(verdict.feedback, RECORDED_FEEDBACK_MAX_CHARS),
            "round": review_no, "max_loops": max_loops, "sent_back_to": sent_back_to, "outcome": outcome}


# ---------------------------------------------------------------------------
# One run's state
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GateDecision:
    """What a gate decided: its outcome, and the owner's question when the run stops."""

    outcome: str
    question: Optional[str] = None

    @property
    def ask(self) -> Optional[Dict[str, Any]]:
        """The owner's question as ``stop_for_owner`` takes it, or None when the run goes on."""
        return {"question": self.question, "options": None} if self.question else None


class GatedRun:
    """The step loop's cursor and each gate's rounds, for one run.

    ``for idx, step in run`` yields each step with its place in ``steps`` (sorted
    as the run sorts them). A gate that sends the work back moves the cursor to
    its target, so the loop runs on from there. With no gate it yields the steps
    once, in order, as ``enumerate(steps)`` does.
    """

    def __init__(self, steps: List[Dict[str, Any]]):
        self._steps = list(steps)
        self._next = 0
        self._previous: Optional[int] = None
        self._current: Optional[int] = None
        self._runs: Dict[int, int] = {}                  # place -> times it has started
        self._sent_back: Dict[int, int] = {}             # gate place -> rounds used
        self._reviews: Dict[int, int] = {}               # gate place -> reviews so far
        self._redo: Dict[int, Tuple[int, int]] = {}      # gate place -> (target place, round) while redone
        self._feedback: Dict[int, str] = {}              # target place -> its next prompt's feedback block
        self._answers: Dict[int, str] = {}               # place -> the step's latest answer
        self._asked: Dict[int, str] = {}                 # gate place -> changes its last review asked for

    def __iter__(self) -> Iterator[Tuple[int, Dict[str, Any]]]:
        while self._next < len(self._steps):
            place = self._next
            self._next += 1
            self._previous, self._current = self._current, place
            self._runs[place] = self._runs.get(place, 0) + 1
            yield place, self._steps[place]

    def _order(self, place: int) -> Any:
        return self._steps[place].get("order", place + 1)

    def runs_of(self, place: int) -> int:
        """How many times the step at ``place`` has started in this run (1 the first time)."""
        return self._runs.get(place, 1)

    def finished(self, place: int) -> Any:
        """The step the run finished last, for a budget stop's words: ``place`` in a
        run that never went back, else the order of the step that ran last."""
        if not self._sent_back or self._previous is None:
            return place
        return self._order(self._previous)

    def round_of(self, place: int) -> Dict[str, int]:
        """``{review_round: k}`` for a step running again in send-back round k; else {}."""
        rounds = [k for gate, (target, k) in self._redo.items() if target <= place <= gate]
        return {REVIEW_ROUND_KEY: rounds[-1]} if rounds else {}

    def take_prompt_tail(self, place: int, step: Dict[str, Any]) -> str:
        """What the step's prompt ends with: the review's feedback when a gate sent
        the work back to it (once); on a gate step, what its last review asked for
        when that review sent the work back, then the verdict instruction."""
        gate = gate_of(step)
        again = review_again_block(self._reviews.get(place, 0) + 1, self._asked[place]) if place in self._asked else ""
        parts = [self._feedback.pop(place, ""), again, verdict_instruction(gate) if gate else ""]
        tail = "\n\n".join(part for part in parts if part)
        return f"\n\n{tail}" if tail else ""

    def review(self, place: int, step: Dict[str, Any],
               step_result: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[GateDecision]]:
        """After a step completed: ``(its result with its review, the decision)``,
        or ``(step_result, None)`` when the step has no gate. A send-back counts
        the round and moves the cursor to the target. Every step's answer is kept,
        for a send-back to give the redone step its previous answer."""
        self._answers[place] = str(step_result.get("output") or "")
        gate = gate_of(step)
        if gate is None:
            return step_result, None
        self._redo.pop(place, None)
        self._asked.pop(place, None)
        verdict, used = parse_verdict(step_result.get("output")), self._sent_back.get(place, 0)
        target = _target_place(self._steps, place, gate[SEND_BACK_TO])
        outcome, reason = decide(verdict.verdict, used, gate[MAX_LOOPS], target is not None)
        self._reviews[place] = self._reviews.get(place, 0) + 1
        gate_order = step_result.get("order")
        if outcome == SENT_BACK:
            self._asked[place] = verdict.feedback
            self._send_back(place, target, used + 1, feedback_block(verdict.feedback, used + 1, gate[MAX_LOOPS],
                                                                    gate_order, self._answers.get(target, "")))
        record = review_record(verdict, outcome, self._reviews[place], gate[MAX_LOOPS],
                               gate[SEND_BACK_TO] if outcome == SENT_BACK else None)
        question = owner_question_text(reason, gate_order, verdict, used) if reason else None
        return {**step_result, REVIEW_KEY: record}, GateDecision(outcome, question)

    def _send_back(self, gate_place: int, target: int, round_no: int, block: str) -> None:
        self._sent_back[gate_place] = round_no
        self._redo[gate_place] = (target, round_no)
        self._feedback[target] = block
        self._next = target


# ---------------------------------------------------------------------------
# Reading a run's results
# ---------------------------------------------------------------------------

def latest_per_step(step_results: Any) -> Any:
    """One result per step: the results as they are for a run where no step ran
    twice (anything that is not a list is given back as it is); else each step's
    latest result, in the order the steps first ran."""
    if not isinstance(step_results, list):
        return step_results
    if not any(isinstance(r, dict) and REVIEW_ROUND_KEY in r for r in step_results):
        return list(step_results)
    latest: Dict[Any, Any] = {}
    for result in step_results:  # a key keeps its first place and takes its latest value
        latest[result.get("order") if isinstance(result, dict) else id(result)] = result
    return list(latest.values())


def result_shown(step_results: Any, is_step: Callable[[Any], bool]) -> Optional[Dict[str, Any]]:
    """The result a reader shows for one step, ``is_step(order)``: its latest when
    a review gate ran steps again, else the first with that order, as before."""
    shown = latest_per_step(step_results) if isinstance(step_results, list) else []
    return next((r for r in shown if isinstance(r, dict) and is_step(r.get("order"))), None)


def stored_answer(step_result: Any) -> str:
    """The answer a stored step result carries, as text: its ``output_preview``,
    else its ``output``, else "". A run stores compact results, which keep only
    the preview; a reader that asked for ``output`` found nothing for every
    completed step."""
    if not isinstance(step_result, dict):
        return ""
    return next((str(step_result[key]) for key in STORED_ANSWER_KEYS if step_result.get(key)), "")
