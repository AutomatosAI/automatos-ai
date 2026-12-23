"""PRD-294 §4.7 (US-305) & PRD-317 §5.5 (US-104): what a system admin reads on the Approvals card of a HARNESS
prompt change.

The card is raised like every HARNESS card (``harness_grants.raise_cards``; its five parts are
``harness_cards.question``). A prompt change's card carries three blocks after "Why", from the prescription's
``evidence`` (:func:`card_evidence` builds it when the draft's test finished):

* **The evidence**: the test run that showed the live version failing, on which model route, how many cases
  failed (and could not be judged, when any), each failed case with the first reason (at most ``CASES_SHOWN``),
  and the link to that run's result in Settings.
* **The draft's test**: cases run; counted passes, failures and unjudged answers of each version; answers
  changed; its cost; the link to its result; the per-case comparison lines ("In one test run, …" and
  "Could not be judged: …"); and a warning when ``PROMPT_REQUIRE_PASSING_EVAL`` would refuse approving.
* **The diff** between the live text and the draft (``prompt_history.line_diff``, Python's ``difflib``): the
  removed lines (``- ``) and the added ones (``+ ``), at most ``DIFF_LINES_SHOWN``; Compare in Settings, Prompts
  shows the rest.

The Approvals screen shows the card's text as written, line breaks kept. Text only: no write, no platform
action, no model call (FR-12).
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from core.services.prompt_answers import CUT, NO_VERDICT, arm_counts, compare_run, one_line

CASES_SHOWN = 10
DIFF_LINES_SHOWN = 60
EVIDENCE_KEY, TEST_KEY, NOTE_KEY, DIFF_KEY, DIFF_HIDDEN_KEY = "evidence", "test", "note", "diff", "diff_hidden"

EVIDENCE = ("Evidence: {failed} of {cases} cases failed on version {version}, on {route}, in {what}. "
            "Its result: {link}")
EVIDENCE_UNJUDGED = ("Evidence: of {cases} cases on version {version}, {failed} failed and {unjudged} could not be "
                     "judged, on {route}, in {what}. Its result: {link}")
RETEST = "a run the system started on the same words"
A_TEST = "a test of another draft against it"
CASE_LINE = "- {name}: {why}"
MORE_CASES = "- and {count} more"
TEST = ("HARNESS's test of version {draft} against version {live}, on {route}: {cases} cases; {draft_counts}; "
        "{live_counts}; {changed} answers changed; it cost ${cost:.4f}. Its result: {link}")
NOTE_LINE = "HARNESS's note: {problem}: {what}. It expected to fix: {predicted}."
ALL_CUT_OFF = ("In one test run, none of version {draft}'s answers could be judged "
               "(all {count} were cut off at the model's output limit).")
COMPARISON = ("In one test run, version {draft} passed where version {live} failed: {fixed}. "
              "It failed where version {live} passed: {broke}. Both failed: {both_failed}.")
UNJUDGED_LINE = "Could not be judged: {items}."
GATE_REFUSED_LINE = (
    "On this install a draft goes live only when its latest test passed every case. When this card was raised, "
    "the latest test did not pass, so approving will be refused unless a newer test passes every case. "
    "To go on, test version {draft} again in Settings, Prompts first."
)
DIFF_HEAD = "What changes, version {live} → version {draft} (- removed, + added):"
NO_DIFF = "(the two texts differ only in blank lines or spaces)"
MORE_DIFF = "… and {count} more changed lines: Compare in Settings > Prompts shows them all."
REMOVED_MARK, ADDED_MARK = "- ", "+ "


def _changed_lines(diff: Sequence[Tuple[str, str]]) -> List[List[str]]:
    from core.services.prompt_history import SAME

    return [[kind, line] for kind, line in diff if kind != SAME]


def _reason_phrase(reason: str, version: Any) -> str:
    if reason == CUT:
        return f"version {version}'s answer was cut off"
    if reason == NO_VERDICT:
        return f"version {version}'s judge failed"
    return f"version {version}'s model call failed"


def _unjudged_reason(draft_reason: Optional[str], live_reason: Optional[str], draft_ver: Any, live_ver: Any) -> str:
    if draft_reason and draft_reason == live_reason:
        if draft_reason == CUT:
            return "both answers were cut off"
        return "both judges failed" if draft_reason == NO_VERDICT else "both model calls failed"
    parts = [
        *([_reason_phrase(draft_reason, draft_ver)] if draft_reason else []),
        *([_reason_phrase(live_reason, live_ver)] if live_reason else []),
    ]
    return "; ".join(parts) or "could not be judged"


def _comparison_payload(results: Sequence[Any], draft_ver: Any, live_ver: Any) -> Dict[str, Any]:
    comp = compare_run(results)
    unjudged = [
        {"name": item.name, "why": _unjudged_reason(item.draft_reason, item.live_reason, draft_ver, live_ver)}
        for item in comp.unjudged
    ]
    return {
        "fixed": [c.name for c in comp.fixed],
        "broke": [c.name for c in comp.broke],
        "both_failed": [c.name for c in comp.both_failed],
        "unjudged": unjudged,
    }


def _arm_summary(version: Any, passed: int, failed: int, unjudged: int) -> str:
    if unjudged > 0:
        return f"version {version} passed {passed}, failed {failed}, and {unjudged} could not be judged"
    return f"version {version} passed {passed} and failed {failed}"


def card_evidence(evidence: Mapping[str, Any], run: Any, diff: Sequence[Tuple[str, str]],
                  draft_version: int, *, note: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The prescription's ``evidence`` for the card: evidence summary, counted test results, per-case
    comparison, HARNESS's note (when written), gate warning and diff, as JSON."""
    from core.services.prompt_retest_ticket import result_link
    from core.services.prompt_route_check import run_route
    from services.workspace_prompts.gate import refusal_to_go_live

    slug = str(evidence.get("slug") or "")
    live_version = evidence.get("live_version")
    changed = _changed_lines(diff)
    raw_results = getattr(run, "results", None)
    has_results = isinstance(raw_results, (list, tuple)) and len(raw_results) > 0
    if has_results:
        d_cnt, l_cnt = arm_counts(raw_results, "draft"), arm_counts(raw_results, "live")
        draft_passed, draft_failed, draft_unjudged, draft_cut = d_cnt.passed, d_cnt.failed, d_cnt.unjudged, d_cnt.cut_only
        live_passed, live_failed, live_unjudged = l_cnt.passed, l_cnt.failed, l_cnt.unjudged
        comparison = _comparison_payload(raw_results, draft_version, live_version)
    else:
        draft_passed, draft_failed, draft_unjudged, draft_cut = int(run.draft_passed or 0), int(run.draft_failed or 0), 0, 0
        live_passed, live_failed, live_unjudged = int(run.live_passed or 0), int(run.live_failed or 0), 0
        comparison = None
    all_draft_cut = has_results and draft_cut > 0 and draft_passed == 0 and draft_failed == 0 and draft_cut == draft_unjudged
    test: Dict[str, Any] = {
        "run_id": str(run.id), "draft_version": draft_version, "live_version": live_version,
        "route": run_route(run).label(), "cases_run": int(run.cases_run or 0),
        "draft_passed": draft_passed, "draft_failed": draft_failed, "draft_unjudged": draft_unjudged,
        "live_passed": live_passed, "live_failed": live_failed, "live_unjudged": live_unjudged,
        "answers_changed": int(run.answers_changed or 0), "cost": float(run.total_cost or 0.0),
        "link": result_link(slug, run.id),
    }
    if comparison is not None:
        test["comparison"] = comparison
    if all_draft_cut:
        test["all_draft_cut"] = draft_cut
    if refusal_to_go_live(run) is not None:
        test["gate_refused"] = True
    summary = {**evidence, "link": result_link(slug, evidence.get("run_id"))}
    out: Dict[str, Any] = {EVIDENCE_KEY: summary, TEST_KEY: test, DIFF_KEY: changed[:DIFF_LINES_SHOWN],
                           DIFF_HIDDEN_KEY: max(0, len(changed) - DIFF_LINES_SHOWN)}
    if isinstance(note, Mapping):
        out[NOTE_KEY] = dict(note)
    return out


def evidence_lines(summary: Mapping[str, Any]) -> List[str]:
    """Which cases failed, on which model route, and the link to that run's result."""
    failed = [case for case in summary.get("failed") or [] if isinstance(case, Mapping)]
    unjudged = int(summary.get("unjudged") or 0)
    what = RETEST if summary.get("retest") else A_TEST
    template = EVIDENCE_UNJUDGED if unjudged > 0 else EVIDENCE
    head = template.format(
        failed=len(failed), cases=summary.get("cases_run"), unjudged=unjudged,
        version=summary.get("live_version"), route=one_line(summary.get("route")), what=what,
        link=one_line(summary.get("link")),
    )
    shown = [CASE_LINE.format(name=one_line(case.get("name")), why=one_line(case.get("why")))
             for case in failed[:CASES_SHOWN]]
    hidden = len(failed) - CASES_SHOWN
    return [head, *shown, *([MORE_CASES.format(count=hidden)] if hidden > 0 else [])]


def draft_test_line(test: Mapping[str, Any]) -> str:
    """The draft's test: cases run, each side's counted passes/failures/unjudged, answers changed, cost, link."""
    draft_counts = _arm_summary(test.get("draft_version"), int(test.get("draft_passed") or 0),
                                int(test.get("draft_failed") or 0), int(test.get("draft_unjudged") or 0))
    live_counts = _arm_summary(test.get("live_version"), int(test.get("live_passed") or 0),
                               int(test.get("live_failed") or 0), int(test.get("live_unjudged") or 0))
    return TEST.format(
        draft=test.get("draft_version"), live=test.get("live_version"), route=one_line(test.get("route")),
        cases=test.get("cases_run"), draft_counts=draft_counts, live_counts=live_counts,
        changed=test.get("answers_changed"), cost=float(test.get("cost") or 0.0), link=one_line(test.get("link")),
    )


def _name_list(items: Sequence[Any]) -> str:
    clean = [one_line(item) for item in items if one_line(item)]
    if not clean:
        return "none"
    if len(clean) <= CASES_SHOWN:
        return ", ".join(clean)
    return f"{', '.join(clean[:CASES_SHOWN])}, and {len(clean) - CASES_SHOWN} more"


def _unjudged_line(comp: Mapping[str, Any]) -> Optional[str]:
    raw_unjudged = [u for u in comp.get("unjudged") or () if isinstance(u, Mapping)]
    if not raw_unjudged:
        return None
    shown = [f"{one_line(u.get('name'))} ({one_line(u.get('why'))})" for u in raw_unjudged[:CASES_SHOWN]]
    extra = len(raw_unjudged) - CASES_SHOWN
    if extra > 0:
        shown.append(f"and {extra} more")
    return UNJUDGED_LINE.format(items=", ".join(shown))


def comparison_lines(test: Mapping[str, Any]) -> List[str]:
    """Per-case comparison lines after the draft's test line, plus gate refusal warning when applicable."""
    lines: List[str] = []
    comp = test.get("comparison")
    all_cut = int(test.get("all_draft_cut") or 0)
    if all_cut > 0:
        lines.append(ALL_CUT_OFF.format(draft=test.get("draft_version"), count=all_cut))
    elif isinstance(comp, Mapping):
        lines.append(COMPARISON.format(
            draft=test.get("draft_version"), live=test.get("live_version"),
            fixed=_name_list(comp.get("fixed") or ()),
            broke=_name_list(comp.get("broke") or ()),
            both_failed=_name_list(comp.get("both_failed") or ()),
        ))
    unjudged = _unjudged_line(comp) if isinstance(comp, Mapping) else None
    if unjudged:
        lines.append(unjudged)
    if test.get("gate_refused"):
        lines.append(GATE_REFUSED_LINE.format(draft=test.get("draft_version")))
    return lines


def diff_lines(evidence: Mapping[str, Any]) -> List[str]:
    """The diff between the live text and the draft: removed and added lines, marked."""
    from core.services.prompt_history import ADDED

    test = evidence.get(TEST_KEY) if isinstance(evidence.get(TEST_KEY), Mapping) else {}
    head = DIFF_HEAD.format(live=test.get("live_version"), draft=test.get("draft_version"))
    lines = [f"{ADDED_MARK if kind == ADDED else REMOVED_MARK}{line}" for kind, line in evidence.get(DIFF_KEY) or []]
    hidden = int(evidence.get(DIFF_HIDDEN_KEY) or 0)
    return [head, *(lines or [NO_DIFF]), *([MORE_DIFF.format(count=hidden)] if hidden > 0 else [])]


def note_line(note: Any) -> Optional[str]:
    """One line holding HARNESS's note before the comparison lines (PRD-317 §5.5)."""
    if not isinstance(note, Mapping):
        return None
    problem = one_line(note.get("problem"))
    what = one_line(note.get("what")).rstrip(".")
    if not problem or not what:
        return None
    raw_predicted = note.get("predicted")
    predicted = _name_list(raw_predicted if isinstance(raw_predicted, (list, tuple)) else ())
    return NOTE_LINE.format(problem=problem, what=what, predicted=predicted)


def card_lines(evidence: Any) -> Tuple[str, ...]:
    """The card's blocks for a prompt change: evidence, draft test, HARNESS note, case comparison and diff."""
    if not isinstance(evidence, Mapping) or not isinstance(evidence.get(TEST_KEY), Mapping):
        return ()
    summary = evidence.get(EVIDENCE_KEY) if isinstance(evidence.get(EVIDENCE_KEY), Mapping) else {}
    test = evidence[TEST_KEY]
    note = note_line(evidence.get(NOTE_KEY))
    return (
        *evidence_lines(summary),
        draft_test_line(test),
        *([note] if note else []),
        *comparison_lines(test),
        *diff_lines(evidence),
    )


__all__ = ["ALL_CUT_OFF", "CASES_SHOWN", "DIFF_LINES_SHOWN", "GATE_REFUSED_LINE", "NOTE_KEY", "NOTE_LINE",
           "RETEST", "card_evidence", "card_lines", "comparison_lines", "diff_lines", "draft_test_line",
           "evidence_lines", "note_line"]
