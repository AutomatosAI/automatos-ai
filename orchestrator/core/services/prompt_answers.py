"""Which stored-prompt test answers count, and how one run's cases group (PRD-317 §5.1–§5.2).

One function (:func:`unusable_reason`) decides whether one version's answer to a case does not count:

* **cut off** (``CUT``): the model stopped at its output limit (``answer.get("cut")``), whether its checks
  passed or not — a truncated answer can pass ``must_not_contain`` only because it stopped early;
* **no answer** (``NO_ANSWER``): the answer is unreadable or its call could not be built, failed or timed out;
* **no verdict** (``NO_VERDICT``): the answer's only failed check is a judge that could not be read or asked.
  If a text check failed too, the answer still counts.

Pure values only: no database, no executor, no model call (FR-12).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from core.services.prompt_test_checks import EXPECTATION, JUDGE_NOT_ASKED, UNREADABLE_JUDGE

CUT = "cut"
NO_ANSWER = "no_answer"
NO_VERDICT = "no_verdict"
_BROKEN_JUDGE = frozenset({JUDGE_NOT_ASKED, UNREADABLE_JUDGE})

CUT_OFF_WHY = "The answer was cut off at the model's output limit."
EXPECTATION_FAILED = "The expectation was not met: {text}"
EXPECTATION_FAILED_PLAIN = "The expectation was not met."
NO_REASON = "no reason given"


@dataclass(frozen=True)
class ArmCounts:
    """Counted passes, counted failures and unjudged answers for one side of a run."""

    passed: int = 0
    failed: int = 0
    unjudged: int = 0
    cut_only: int = 0  # how many unjudged answers were cut off


@dataclass(frozen=True)
class CaseRef:
    """One case, identified by its ``case_id`` with its single-line display name."""

    case_id: str
    name: str


@dataclass(frozen=True)
class UnjudgedCase:
    """One case that could not be judged in a draft-vs-live run, with each side's reason."""

    case_id: str
    name: str
    draft_reason: Optional[str]
    live_reason: Optional[str]


@dataclass(frozen=True)
class RunComparison:
    """One finished run's cases in the five groups of PRD-317 §5.2, keyed by ``case_id``."""

    fixed: Tuple[CaseRef, ...] = ()
    broke: Tuple[CaseRef, ...] = ()
    both_failed: Tuple[CaseRef, ...] = ()
    both_passed: Tuple[CaseRef, ...] = ()
    unjudged: Tuple[UnjudgedCase, ...] = ()


def one_line(value: Any) -> str:
    """Collapse any line breaks or runs of whitespace so stored text stays on one line."""
    return " ".join(str(value or "").split())


def unusable_reason(answer: Any) -> Optional[str]:
    """Why ``answer`` does not count (``CUT``, ``NO_ANSWER`` or ``NO_VERDICT``), or None when it counts."""
    if not isinstance(answer, Mapping) or answer.get("error"):
        return NO_ANSWER
    if bool(answer.get("cut")):
        return CUT
    raw_checks = answer.get("checks")
    if raw_checks is not None and not isinstance(raw_checks, (list, tuple)):
        return NO_ANSWER
    failed = [c for c in (raw_checks or ()) if isinstance(c, Mapping) and not c.get("passed")]
    if failed and all(c.get("why") in _BROKEN_JUDGE for c in failed):
        return NO_VERDICT
    return None


def counts(answer: Any, *, allow_cut: bool = False) -> bool:
    """Whether ``answer`` counts under :func:`unusable_reason` (optionally keeping cut-offs)."""
    reason = unusable_reason(answer)
    return reason is None or (allow_cut and reason == CUT)


def answer_failed(answer: Any, *, allow_cut: bool = False) -> bool:
    """Whether ``answer`` is a countable failure (with ``allow_cut``, a cut-off counts as a failure)."""
    reason = unusable_reason(answer)
    if reason == CUT:
        return allow_cut
    return reason is None and not bool(answer.get("passed"))


def why_for_harness(answer: Mapping[str, Any], *, from_person: bool) -> str:
    """First real failure reason for HARNESS evidence and cards (skipping broken-judge checks).

    For a person's run (``from_person=True``), an expectation failure passes on the case's expectation
    text rather than the judge's sentence, which may quote the workspace's answer (§5.1).
    """
    if answer.get("error"):
        return one_line(answer["error"])
    if answer.get("cut"):
        return CUT_OFF_WHY
    raw_checks = answer.get("checks")
    if not isinstance(raw_checks, (list, tuple)):
        return NO_REASON
    for check in raw_checks:
        if not isinstance(check, Mapping) or check.get("passed") or check.get("why") in _BROKEN_JUDGE:
            continue
        if from_person and check.get("check") == EXPECTATION:
            text = one_line(check.get("text"))
            return EXPECTATION_FAILED.format(text=text) if text else EXPECTATION_FAILED_PLAIN
        if check.get("why"):
            return one_line(check["why"])
    return NO_REASON


def arm_counts(results: Sequence[Any], arm: str) -> ArmCounts:
    """Counted passes, counted failures and unjudged answers on ``arm`` across readable entries."""
    passed = failed = unjudged = cut_only = 0
    for entry in results or ():
        if not isinstance(entry, Mapping):
            continue
        answer = entry.get(arm)
        if not isinstance(answer, Mapping):
            continue
        reason = unusable_reason(answer)
        if reason is not None:
            unjudged += 1
            cut_only += int(reason == CUT)
        elif answer.get("passed"):
            passed += 1
        else:
            failed += 1
    return ArmCounts(passed=passed, failed=failed, unjudged=unjudged, cut_only=cut_only)


def _entry_key(entry: Mapping[str, Any], index: int) -> Tuple[str, str]:
    raw_id = entry.get("case_id")
    case_id = str(raw_id) if raw_id is not None and str(raw_id) != "" else f"case-{index}"
    name = one_line(entry.get("name") or case_id)
    return case_id, name


def compare_run(results: Sequence[Any]) -> RunComparison:
    """Place each readable entry of a run into the five groups of §5.2, keyed by ``case_id``."""
    by_id: Dict[str, Tuple[str, Mapping[str, Any], Mapping[str, Any]]] = {}
    for idx, entry in enumerate(results or ()):
        if not isinstance(entry, Mapping):
            continue
        draft, live = entry.get("draft"), entry.get("live")
        if not isinstance(draft, Mapping) or not isinstance(live, Mapping):
            continue
        case_id, name = _entry_key(entry, idx)
        by_id[case_id] = (name, draft, live)
    return _group_cases(by_id)


def _group_cases(by_id: Mapping[str, Tuple[str, Mapping[str, Any], Mapping[str, Any]]]) -> RunComparison:
    fixed: List[CaseRef] = []
    broke: List[CaseRef] = []
    both_failed: List[CaseRef] = []
    both_passed: List[CaseRef] = []
    unjudged: List[UnjudgedCase] = []
    for case_id, (name, draft, live) in by_id.items():
        d_reason, l_reason = unusable_reason(draft), unusable_reason(live)
        if d_reason is not None or l_reason is not None:
            unjudged.append(UnjudgedCase(case_id, name, d_reason, l_reason))
            continue
        ref = CaseRef(case_id, name)
        d_pass, l_pass = bool(draft.get("passed")), bool(live.get("passed"))
        if d_pass and not l_pass:
            fixed.append(ref)
        elif not d_pass and l_pass:
            broke.append(ref)
        elif d_pass and l_pass:
            both_passed.append(ref)
        else:
            both_failed.append(ref)
    return RunComparison(tuple(fixed), tuple(broke), tuple(both_failed), tuple(both_passed), tuple(unjudged))


__all__ = [
    "ArmCounts", "CUT", "CUT_OFF_WHY", "CaseRef", "EXPECTATION_FAILED", "NO_ANSWER", "NO_VERDICT", "RunComparison",
    "UnjudgedCase", "answer_failed", "arm_counts", "compare_run", "counts", "one_line", "unusable_reason",
    "why_for_harness",
]
