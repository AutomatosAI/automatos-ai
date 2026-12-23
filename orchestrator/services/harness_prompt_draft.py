"""HARNESS writes a draft of a stored prompt (PRD-294 §4.7, US-304; PRD-317 §5.3, US-103): HARNESS's one model call.

HARNESS makes no model call for any other kind (FR-12): its reading, judging and card modules are held to
that by ``tests/test_prd263_harness_grep_gate.py``. This module is the exception, for ``prompt_change`` only,
and it is not in that gate. It holds:

* **The call's messages** (:func:`draft_messages`): the stored prompt ``harness-prompt-draft`` (read from the
  store at the call, ``live_prompt``) with the answer shape appended by code (``ANSWER_FORMAT``), then a user
  message built from :func:`case_values`: the prompt's name and use, the names the code fills into it, its
  live text and the cases it fails (JSON, at most ``FAILING_CASES_SENT``). A test case of
  ``harness-prompt-draft`` is the same five values, so its renderer builds the same call.
* **The call** (:func:`write_draft`): one call through ``create_llm_manager`` with the contract's service
  name, booked as ``harness_prompt_draft`` (overhead, D15, ``services/credits/classification.py``) under
  ``execution_id`` ``harness_prompt_draft:<key>``, at most ``DRAFT_TIMEOUT_SECONDS``.
* **The answer** (:func:`parse_draft_answer`, :func:`read_draft`): decodes the ``<note>{...}</note>`` JSON
  object first, then reads the prompt text between ``<draft>`` and ``</draft>`` after it so tags inside a
  note's text never corrupt the draft. A missing or broken note leaves ``note=None`` while still keeping the
  draft; a draft whose body still contains a note or draft tag is rejected.

The draft is saved and tested by ``services.harness_prompt_jobs``; nothing here writes.
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from core.llm import create_llm_manager
from core.models.system_prompts import CHANGE_NOTE_MAX_CHARS
from core.services.prompt_answers import one_line
from core.services.prompt_contracts.harness import HARNESS_DRAFT_SLUG
from services.harness_prompt_evidence import FailingCase

logger = logging.getLogger(__name__)

HARNESS_DRAFT_PURPOSE = "harness_prompt_draft"  # services/credits/classification.py: overhead (D15)
DRAFT_EXECUTION_PREFIX = "harness_prompt_draft"
DRAFT_TIMEOUT_SECONDS = 180
FAILING_CASES_SENT = 10
NO_PLACEHOLDERS = "none"
NOTE_START, NOTE_END = "<note>", "</note>"
DRAFT_START, DRAFT_END = "<draft>", "</draft>"
FORBIDDEN_DRAFT_TAGS = (NOTE_START, NOTE_END, DRAFT_START, DRAFT_END)
PROBLEM_MAX_CHARS = 120
WHAT_MAX_CHARS = 300
PREDICTED_MAX = 10

# The answer shape the reader needs: code, after the stored text, so an edit of the prompt cannot break it.
ANSWER_FORMAT = (
    'Answer first with a short JSON note between <note> and </note>: '
    '{"problem": "<one line, at most 120 chars>", "what": "<one line, at most 300 chars>", '
    '"predicted": ["<failing case name>"]}. '
    '"predicted" may name only failing cases shown below. Do not quote a case\'s input, an answer, '
    'or the reason a case failed in the note. '
    'Then answer with the whole new text of the prompt between a line that reads <draft> and a line that '
    'reads </draft>, and nothing else between them.'
)
USER_TEMPLATE = (
    "Prompt: {prompt_name}\n"
    "What uses it: {used_by}\n"
    "Names the code fills in (keep each one, braces included): {placeholders}\n\n"
    "The live text:\n{live_text}\n\n"
    "The test cases it fails (JSON: each case's name, input and why it failed):\n{failing_cases}"
)


@dataclass(frozen=True)
class DraftNote:
    """Validated HARNESS note parsed before ``<draft>`` (PRD-317 §5.3)."""

    problem: str
    what: str
    predicted_names: Tuple[str, ...]
    predicted_ids: Tuple[str, ...] = ()

    def aim_dict(self) -> Dict[str, Any]:
        """What is stored in ``system_prompt_versions.aim``."""
        return {"problem": self.problem, "predicted": list(self.predicted_ids)}

    def card_dict(self) -> Dict[str, Any]:
        """What is stored on the Approvals card (names, so the card keeps its own readable copy)."""
        return {"problem": self.problem, "what": self.what, "predicted": list(self.predicted_names)}

    def change_note(self, run_id: Any) -> str:
        """Formatted ``system_prompt_versions.change_note`` within ``CHANGE_NOTE_MAX_CHARS``."""
        suffix = f" (HARNESS, from test run {run_id})"
        if len(suffix) >= CHANGE_NOTE_MAX_CHARS:
            return suffix[-CHANGE_NOTE_MAX_CHARS:]
        prefix = f"{self.problem}: "
        budget = CHANGE_NOTE_MAX_CHARS - len(prefix) - len(suffix)
        if budget <= 1:
            prob_budget = CHANGE_NOTE_MAX_CHARS - len(suffix)
            prob_part = self.problem if len(self.problem) <= prob_budget else self.problem[: max(0, prob_budget - 1)].rstrip() + "…"
            return f"{prob_part}{suffix}"[:CHANGE_NOTE_MAX_CHARS]
        what_part = self.what if len(self.what) <= budget else self.what[: budget - 1].rstrip() + "…"
        return f"{prefix}{what_part}{suffix}"


class DraftText(str):
    """A prompt draft string carrying an optional validated :class:`DraftNote`."""

    note: Optional[DraftNote]

    def __new__(cls, text: str, note: Optional[DraftNote] = None) -> "DraftText":
        obj = super().__new__(cls, text)
        obj.note = note
        return obj


@dataclass(frozen=True)
class DraftAnswer:
    """Parsed model answer: the cleaned draft text and its optional validated note."""

    text: str
    note: Optional[DraftNote] = None


def case_values(prompt_name: str, used_by: str, live_text: str, placeholders: Sequence[str],
                failing: Sequence[FailingCase]) -> Dict[str, str]:
    """The five values a draft is written from, as text: the input of a ``harness-prompt-draft`` case."""
    shown = [{"name": case.name, "input": dict(case.input), "why": case.why} for case in failing[:FAILING_CASES_SENT]]
    names = ", ".join("{" + name + "}" for name in sorted(placeholders)) or NO_PLACEHOLDERS
    return {"prompt_name": prompt_name, "used_by": used_by, "placeholders": names, "live_text": live_text,
            "failing_cases": json.dumps(shown, ensure_ascii=False)}


def draft_messages(text: str, values: Mapping[str, str]) -> Tuple[Mapping[str, str], ...]:
    """The call: ``text`` (the stored prompt) and the answer shape, then the five values."""
    from core.services.prompt_renderers.call import system_user

    return system_user(f"{text.rstrip()}\n\n{ANSWER_FORMAT}", USER_TEMPLATE.format(**values))


def _decode_note_block(answer: str) -> Tuple[Optional[Mapping[str, Any]], int]:
    """Decode ``<note>{...}</note>`` via ``raw_decode`` first, returning ``(obj_or_None, draft_search_start)``."""
    note_pos = answer.find(NOTE_START)
    if note_pos < 0:
        return None, 0
    cursor = note_pos + len(NOTE_START)
    while cursor < len(answer) and answer[cursor].isspace():
        cursor += 1
    try:
        decoded, end = json.JSONDecoder().raw_decode(answer, cursor)
    except ValueError:
        logger.warning("[HARNESS] Could not decode JSON inside %s block; keeping draft with NULL aim", NOTE_START)
        close = answer.find(NOTE_END, cursor)
        return None, (close + len(NOTE_END)) if close >= 0 else len(answer)
    after = end
    while after < len(answer) and answer[after].isspace():
        after += 1
    if not answer.startswith(NOTE_END, after):
        logger.warning("[HARNESS] %s block missing closing %s after JSON; keeping draft with NULL aim", NOTE_START, NOTE_END)
        close = answer.find(NOTE_END, after)
        return None, (close + len(NOTE_END)) if close >= 0 else len(answer)
    after += len(NOTE_END)
    if not isinstance(decoded, Mapping):
        logger.warning("[HARNESS] %s block did not contain a JSON object; keeping draft with NULL aim", NOTE_START)
        return None, after
    return decoded, after


def _clean_predicted(raw: Any, allowed: Optional[Mapping[str, Tuple[str, str]]]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Filter predicted case names against ``allowed`` (when given), dropping and logging unknown names."""
    if not isinstance(raw, list):
        return (), ()
    names: list[str] = []
    ids: list[str] = []
    seen: set[str] = set()
    limit = PREDICTED_MAX if allowed is not None else 200
    for item in raw:
        if not isinstance(item, str):
            continue
        clean = one_line(item)
        if not clean:
            continue
        if allowed is not None:
            match = allowed.get(clean)
            if match is None:
                logger.warning("[HARNESS] Dropping unknown predicted case name %r from draft note", clean)
                continue
            canonical_name, case_id = match
        else:
            canonical_name, case_id = clean, clean
        if canonical_name in seen:
            continue
        seen.add(canonical_name)
        names.append(canonical_name)
        ids.append(case_id)
        if len(names) >= limit:
            break
    return tuple(names), tuple(ids)


def _validate_note(obj: Mapping[str, Any], failing: Optional[Sequence[FailingCase]]) -> Optional[DraftNote]:
    raw_problem = obj.get("problem")
    raw_what = obj.get("what")
    raw_pred = obj.get("predicted")
    if not isinstance(raw_problem, str) or not isinstance(raw_what, str):
        return None
    if raw_pred is not None and not isinstance(raw_pred, list):
        return None
    problem = one_line(raw_problem)[:PROBLEM_MAX_CHARS].strip()
    what = one_line(raw_what)[:WHAT_MAX_CHARS].strip()
    if not problem or not what:
        return None
    allowed: Optional[Dict[str, Tuple[str, str]]] = None
    if failing is not None:
        allowed = {
            one_line(c.name): (one_line(c.name), c.case_id or one_line(c.name))
            for c in failing[:FAILING_CASES_SENT]
            if one_line(c.name)
        }
    pred_names, pred_ids = _clean_predicted(raw_pred if raw_pred is not None else [], allowed)
    return DraftNote(problem=problem, what=what, predicted_names=pred_names, predicted_ids=pred_ids)


def resolve_note_for_evidence(note: Optional[DraftNote], failing: Sequence[FailingCase]) -> Optional[DraftNote]:
    """Filter ``note.predicted_names`` against ``failing[:FAILING_CASES_SENT]`` and resolve ``case_id``s."""
    if note is None:
        return None
    allowed = {
        one_line(c.name): (one_line(c.name), c.case_id or one_line(c.name))
        for c in failing[:FAILING_CASES_SENT]
        if one_line(c.name)
    }
    pred_names, pred_ids = _clean_predicted(list(note.predicted_names), allowed)
    return DraftNote(problem=note.problem, what=note.what, predicted_names=pred_names, predicted_ids=pred_ids)


def parse_draft_answer(answer: str, failing: Optional[Sequence[FailingCase]] = None) -> Optional[DraftAnswer]:
    """Parse ``<note>{...}</note>`` (optional) and ``<draft>...</draft>`` from ``answer``.

    Decodes the JSON object in ``<note>`` first and searches for ``<draft>`` only after it ends, so a
    ``</note>`` or ``<draft>`` inside a note string does nothing. Rejects any draft body containing a tag.
    """
    decoded_note, search_from = _decode_note_block(answer)
    start = answer.find(DRAFT_START, search_from)
    end = answer.rfind(DRAFT_END)
    if start < 0 or end <= start:
        return None
    draft = answer[start + len(DRAFT_START):end].strip("\n")
    if not draft.strip():
        return None
    lowered = draft.lower()
    if any(tag in lowered for tag in FORBIDDEN_DRAFT_TAGS):
        logger.warning("[HARNESS] Refusing draft whose body still contains a note or draft tag")
        return None
    note = _validate_note(decoded_note, failing) if decoded_note is not None else None
    return DraftAnswer(text=draft, note=note)


def read_draft(answer: str) -> Optional[str]:
    """The text between the ``<draft>`` and ``</draft>`` lines of ``answer``; None when there is none."""
    parsed = parse_draft_answer(answer)
    return parsed.text if parsed is not None else None


def _manager(service: str, provider: Optional[str], model: Optional[str], workspace_id: str) -> Any:
    """The manager of the call, booked as a HARNESS draft (built off the event loop: it reads settings)."""
    return create_llm_manager(service_name=service, provider=provider, model=model, workspace_id=workspace_id,
                              request_type=HARNESS_DRAFT_PURPOSE)


def _stored_text() -> str:
    from core.services.prompt_registry import live_prompt

    return live_prompt(HARNESS_DRAFT_SLUG).text


async def write_draft(
    values: Mapping[str, str],
    workspace_id: str,
    key: str,
    *,
    failing: Optional[Sequence[FailingCase]] = None,
) -> Optional[DraftText]:
    """One model call that writes a draft from ``values`` (:func:`case_values`), where the contract's call goes,
    booked in ``workspace_id`` as HARNESS's overhead; a :class:`DraftText` (str subclass carrying ``.note``),
    or None when the answer holds none (logged). A call that fails or passes ``DRAFT_TIMEOUT_SECONDS`` raises."""
    from core.llm.usage_context import usage_scope
    from core.services.prompt_registry import collect_prompt_reads
    from core.services.prompt_test_checks import answer_text
    from core.services.prompt_test_route import call_args

    args = call_args(HARNESS_DRAFT_SLUG, None, workspace_id)  # the contract names no model setting: no read
    with collect_prompt_reads(), usage_scope(request_type=HARNESS_DRAFT_PURPOSE, inherit=False,
                                             execution_id=f"{DRAFT_EXECUTION_PREFIX}:{key}",
                                             workspace_id=workspace_id):
        text = await asyncio.to_thread(_stored_text)
        llm = await asyncio.to_thread(_manager, args.service, args.provider, args.model, workspace_id)
        response = await asyncio.wait_for(
            llm.generate_response([dict(message) for message in draft_messages(text, values)]),
            DRAFT_TIMEOUT_SECONDS)
    parsed = parse_draft_answer(answer_text(response), failing=failing)
    if parsed is None:
        logger.warning("[HARNESS] The model's answer for %s held no valid draft between %s and %s", key, DRAFT_START,
                       DRAFT_END)
        return None
    return DraftText(parsed.text, note=parsed.note)


__all__ = [
    "ANSWER_FORMAT", "DRAFT_TIMEOUT_SECONDS", "FAILING_CASES_SENT", "FORBIDDEN_DRAFT_TAGS", "HARNESS_DRAFT_PURPOSE",
    "NOTE_END", "NOTE_START", "PREDICTED_MAX", "PROBLEM_MAX_CHARS", "WHAT_MAX_CHARS",
    "DraftAnswer", "DraftNote", "DraftText", "case_values", "draft_messages", "parse_draft_answer",
    "read_draft", "resolve_note_for_evidence", "write_draft",
]
