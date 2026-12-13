"""EXP-012 (IDEA-041) spike: structured Grill-Me Decision Interview payload on PRD-225 question cards.

Strictly preserves the #1045 / PRD-292 security invariant: recommended defaults are permitted ONLY
on non-approving planning/clarification questions (``kind='question'`` with ``answered_as_a_question``
True and zero ``APPROVING_MARKERS``). Any attempt to attach an interview or ``recommended`` option
to an approval hold or approval-like question raises ``InterviewPolicyError``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

from core.models.approval_grants import (
    APPROVING_MARKERS,
    KIND_QUESTION,
    QUESTION_SUBJECTS,
    answered_as_a_question,
)

INTERVIEW_MODE = "interview"
INTERVIEW_DETAILS_KEY = "interview"
MAX_INTERVIEW_QUESTIONS = 10
MAX_OPTIONS_PER_QUESTION = 8


class InterviewPolicyError(ValueError):
    """Raised when an interview payload violates #1045 neutrality or schema rules."""


@dataclass(frozen=True)
class InterviewOption:
    label: str
    recommended: bool = False
    rationale: Optional[str] = None


@dataclass(frozen=True)
class InterviewQuestion:
    id: str
    prompt: str
    options: tuple[InterviewOption, ...]
    multi_select: bool = False
    allow_other: bool = True


def _validate_option(raw: Mapping[str, Any], idx: int) -> InterviewOption:
    label = str(raw.get("label") or "").strip()
    if not label:
        raise InterviewPolicyError(f"Option #{idx + 1} requires a non-empty label.")
    recommended = bool(raw.get("recommended", False))
    rationale = str(raw["rationale"]).strip() if raw.get("rationale") else None
    return InterviewOption(label=label, recommended=recommended, rationale=rationale)


def _validate_question(raw: Mapping[str, Any], idx: int) -> InterviewQuestion:
    qid = str(raw.get("id") or f"q{idx + 1}").strip()
    prompt = str(raw.get("prompt") or "").strip()
    if not prompt:
        raise InterviewPolicyError(f"Question '{qid}' requires a non-empty prompt.")
    raw_opts = raw.get("options")
    if not isinstance(raw_opts, Sequence) or isinstance(raw_opts, (str, bytes)) or not raw_opts:
        raise InterviewPolicyError(f"Question '{qid}' requires at least one option.")
    if len(raw_opts) > MAX_OPTIONS_PER_QUESTION:
        raise InterviewPolicyError(f"Question '{qid}' exceeds {MAX_OPTIONS_PER_QUESTION} options.")
    opts = tuple(_validate_option(o, i) for i, o in enumerate(raw_opts))
    multi_select = bool(raw.get("multi_select", False))
    rec_count = sum(1 for o in opts if o.recommended)
    if not multi_select and rec_count > 1:
        raise InterviewPolicyError(f"Single-select question '{qid}' may mark at most one option recommended.")
    return InterviewQuestion(
        id=qid,
        prompt=prompt,
        options=opts,
        multi_select=multi_select,
        allow_other=bool(raw.get("allow_other", True)),
    )


def assert_interview_allowed_on_grant(grant: Any) -> None:
    """Fail-closed #1045 guard: never allow recommended defaults on approvals or approving questions."""
    if getattr(grant, "kind", None) != KIND_QUESTION:
        raise InterviewPolicyError("Decision interviews require kind='question'; forbidden on security approvals.")
    if getattr(grant, "subject_type", None) not in QUESTION_SUBJECTS:
        raise InterviewPolicyError("Decision interviews are forbidden on non-question subjects.")
    details = getattr(grant, "details", None)
    if isinstance(details, Mapping) and any(m in details for m in APPROVING_MARKERS):
        raise InterviewPolicyError("Decision interviews with defaults are forbidden on approval-like questions (#1045).")
    if not answered_as_a_question(grant):
        raise InterviewPolicyError("Grant is decided as an approval; decision interview defaults are forbidden.")


def build_interview_details(
    grant: Any,
    questions: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Validate and serialize a structured Grill-Me interview block for ``grant.details``."""
    assert_interview_allowed_on_grant(grant)
    if not questions or len(questions) > MAX_INTERVIEW_QUESTIONS:
        raise InterviewPolicyError(f"Interview must have between 1 and {MAX_INTERVIEW_QUESTIONS} questions.")
    parsed = [_validate_question(q, i) for i, q in enumerate(questions)]
    seen_ids: set[str] = set()
    serialized: List[Dict[str, Any]] = []
    for q in parsed:
        if q.id in seen_ids:
            raise InterviewPolicyError(f"Duplicate question id '{q.id}'.")
        seen_ids.add(q.id)
        serialized.append({
            "id": q.id,
            "prompt": q.prompt,
            "multi_select": q.multi_select,
            "allow_other": q.allow_other,
            "options": [
                {"label": o.label, "recommended": o.recommended, **({"rationale": o.rationale} if o.rationale else {})}
                for o in q.options
            ],
        })
    return {"mode": INTERVIEW_MODE, "questions": serialized}


def format_interview_answers(
    interview_block: Mapping[str, Any],
    answers: Mapping[str, Mapping[str, Any]],
) -> str:
    """Format structured multi-question answers into deterministic spec-ready Markdown."""
    lines: List[str] = []
    for q in interview_block.get("questions") or []:
        qid = q["id"]
        given = answers.get(qid) or {}
        selected = [str(s).strip() for s in (given.get("selected") or []) if str(s).strip()]
        other = str(given.get("other") or "").strip()
        if not selected and not other:
            raise InterviewPolicyError(f"Missing decision for question '{qid}'.")
        chosen = list(selected)
        if other:
            chosen.append(f"Other: {other}")
        lines.append(f"- **{qid}** ({q['prompt']}): {'; '.join(chosen)}")
    return "\n".join(lines)
