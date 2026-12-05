"""PRD-294 §4.7 (US-305): what a system admin reads on the Approvals card of a HARNESS prompt change.

The card is raised like every HARNESS card (``harness_grants.raise_cards``; its five parts are
``harness_cards.question``). A prompt change's card carries three more blocks, after "Why", from the
prescription's ``evidence`` (:func:`card_evidence` builds it when the draft's test finished):

* **The evidence**: the test run that showed the live version failing, on which model route, how many cases
  failed, each failed case with the first reason (at most ``CASES_SHOWN``), and the link to that run's result
  in Settings, in the form the re-test ticket uses (``prompt_retest_ticket.result_link``).
* **The draft's test**: cases run; passes and failures of the draft and of the live version; answers changed;
  its cost; the link to its result.
* **The diff** between the live text and the draft (``prompt_history.line_diff``, Python's ``difflib``): the
  removed lines (``- ``) and the added ones (``+ ``), at most ``DIFF_LINES_SHOWN``; Compare in Settings, Prompts
  shows the rest.

The Approvals screen shows the card's text as written, line breaks kept. Text only: no write, no platform
action, no model call (FR-12).
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

CASES_SHOWN = 10
DIFF_LINES_SHOWN = 60
EVIDENCE_KEY, TEST_KEY, DIFF_KEY, DIFF_HIDDEN_KEY = "evidence", "test", "diff", "diff_hidden"

EVIDENCE = ("Evidence: {failed} of {cases} cases failed on version {version}, on {route}, in {what}. "
            "Its result: {link}")
RETEST = "the re-test after its model changed"
A_TEST = "a test of another draft against it"
CASE_LINE = "- {name}: {why}"
MORE_CASES = "- and {count} more"
TEST = ("HARNESS's test of version {draft} against version {live}, on {route}: {cases} cases; version {draft} "
        "passed {draft_passed} and failed {draft_failed}; version {live} passed {live_passed} and failed "
        "{live_failed}; {changed} answers changed; it cost ${cost:.4f}. Its result: {link}")
DIFF_HEAD = "What changes, version {live} → version {draft} (- removed, + added):"
NO_DIFF = "(the two texts differ only in blank lines or spaces)"
MORE_DIFF = "… and {count} more changed lines: Compare in Settings > Prompts shows them all."
REMOVED_MARK, ADDED_MARK = "- ", "+ "


def _changed_lines(diff: Sequence[Tuple[str, str]]) -> List[List[str]]:
    from core.services.prompt_history import SAME

    return [[kind, line] for kind, line in diff if kind != SAME]


def card_evidence(evidence: Mapping[str, Any], run: Any, diff: Sequence[Tuple[str, str]],
                  draft_version: int) -> Dict[str, Any]:
    """The prescription's ``evidence`` for the card: the evidence summary (``PromptEvidence.summary``, with its
    result link), the draft's finished test run and the changed lines of the diff, as JSON."""
    from core.services.prompt_retest_ticket import result_link
    from core.services.prompt_route_check import run_route

    slug = str(evidence.get("slug") or "")
    changed = _changed_lines(diff)
    test = {"run_id": str(run.id), "draft_version": draft_version, "live_version": evidence.get("live_version"),
            "route": run_route(run).label(), "cases_run": int(run.cases_run or 0),
            "draft_passed": int(run.draft_passed or 0), "draft_failed": int(run.draft_failed or 0),
            "live_passed": int(run.live_passed or 0), "live_failed": int(run.live_failed or 0),
            "answers_changed": int(run.answers_changed or 0), "cost": float(run.total_cost or 0.0),
            "link": result_link(slug, run.id)}
    summary = {**evidence, "link": result_link(slug, evidence.get("run_id"))}
    return {EVIDENCE_KEY: summary, TEST_KEY: test, DIFF_KEY: changed[:DIFF_LINES_SHOWN],
            DIFF_HIDDEN_KEY: max(0, len(changed) - DIFF_LINES_SHOWN)}


def evidence_lines(summary: Mapping[str, Any]) -> List[str]:
    """Which cases failed, on which model route, and the link to that run's result."""
    failed = list(summary.get("failed") or [])
    head = EVIDENCE.format(failed=len(failed), cases=summary.get("cases_run"), version=summary.get("live_version"),
                           route=summary.get("route"), what=RETEST if summary.get("retest") else A_TEST,
                           link=summary.get("link"))
    shown = [CASE_LINE.format(name=case.get("name"), why=case.get("why")) for case in failed[:CASES_SHOWN]]
    hidden = len(failed) - CASES_SHOWN
    return [head, *shown, *([MORE_CASES.format(count=hidden)] if hidden > 0 else [])]


def draft_test_line(test: Mapping[str, Any]) -> str:
    """The draft's test: cases run, each side's passes and failures, answers changed, cost, the link."""
    return TEST.format(draft=test.get("draft_version"), live=test.get("live_version"), route=test.get("route"),
                       cases=test.get("cases_run"), draft_passed=test.get("draft_passed"),
                       draft_failed=test.get("draft_failed"), live_passed=test.get("live_passed"),
                       live_failed=test.get("live_failed"), changed=test.get("answers_changed"),
                       cost=float(test.get("cost") or 0.0), link=test.get("link"))


def diff_lines(evidence: Mapping[str, Any]) -> List[str]:
    """The diff between the live text and the draft: removed and added lines, marked."""
    from core.services.prompt_history import ADDED

    test = evidence.get(TEST_KEY) if isinstance(evidence.get(TEST_KEY), Mapping) else {}
    head = DIFF_HEAD.format(live=test.get("live_version"), draft=test.get("draft_version"))
    lines = [f"{ADDED_MARK if kind == ADDED else REMOVED_MARK}{line}" for kind, line in evidence.get(DIFF_KEY) or []]
    hidden = int(evidence.get(DIFF_HIDDEN_KEY) or 0)
    return [head, *(lines or [NO_DIFF]), *([MORE_DIFF.format(count=hidden)] if hidden > 0 else [])]


def card_lines(evidence: Any) -> Tuple[str, ...]:
    """The card's blocks for a prompt change: the evidence, the draft's test and the diff; none when the
    prescription carries no evidence (a proposal made by hand)."""
    if not isinstance(evidence, Mapping) or not isinstance(evidence.get(TEST_KEY), Mapping):
        return ()
    summary = evidence.get(EVIDENCE_KEY) if isinstance(evidence.get(EVIDENCE_KEY), Mapping) else {}
    return (*evidence_lines(summary), draft_test_line(evidence[TEST_KEY]), *diff_lines(evidence))


__all__ = ["CASES_SHOWN", "DIFF_LINES_SHOWN", "card_evidence", "card_lines", "diff_lines", "draft_test_line",
           "evidence_lines"]
