"""PRD-317 Wave 1 (US-101, US-102, US-104) — shared answer validity, cut-off marking, one-run comparison,
fair HARNESS evidence/watch and clearer Approvals cards. Pure unit tests (no database)."""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS

from core.services import prompt_answers as pa
from core.services import prompt_retest_ticket as retest
from core.services import prompt_test_runner as runner
from core.services.prompt_history import line_diff
from core.services.prompt_test_checks import EXPECTATION, JUDGE_NOT_ASKED, UNREADABLE_JUDGE
from services import harness_prompt_card as card
from services import harness_prompt_evidence as hpe
from services import harness_prompt_jobs as jobs
from services import harness_prompt_watch as watch

ROUTE = {"route_service": "orchestrator", "route_provider": "openai", "route_model": "model-a"}
SLUG = "auto-identity"
LIVE_ID, DRAFT_ID = uuid.uuid4(), uuid.uuid4()


def _ans(passed: bool = True, *, error=None, cut: bool = False, checks=None):
    if checks is None:
        checks = [] if error else [{"check": "must_contain", "text": "ok", "passed": passed,
                                    "why": None if passed else "missing ok"}]
    out = {"answer": "text", "tool_calls": [], "passed": passed and error is None, "error": error, "checks": checks}
    if cut:
        out["cut"] = True
    return out


def _entry(case_id: str, name: str, draft: dict, live: dict):
    return {"case_id": case_id, "name": name, "input": {"message": "hi"}, "draft": draft, "live": live, "changed": True}


def _run(results, *, draft_id=DRAFT_ID, live_id=LIVE_ID, started_by=None, draft_failed=0):
    return NS(
        id=uuid.uuid4(), state="done", draft_version_id=draft_id, live_version_id=live_id, started_by=started_by,
        results=results, cases_run=len(results), answers_changed=1, total_cost=0.01,
        draft_passed=sum(
            1 for r in results if isinstance(r, dict) and isinstance(r.get("draft"), dict) and r["draft"].get("passed")
        ),
        draft_failed=draft_failed, live_passed=0, live_failed=0, **ROUTE,
    )


# ── US-101: cut-off mark, evidence filtering, expectation redaction, watch ───


def test_runner_marks_cut_when_finish_reason_is_length(monkeypatch):
    async def fake_ask(plan, args, messages, tools):
        return NS(content="truncated", tool_calls=[], finish_reason="length")

    async def fake_built(plan, case, text):
        return NS(messages=[{"role": "user", "content": "hi"}], tools=[])

    monkeypatch.setattr(runner, "_ask", fake_ask)
    monkeypatch.setattr(runner, "_built", fake_built)
    plan = NS(run_id=uuid.uuid4(), slug=SLUG, workspace_id="ws", answer=None, judge=None, render=None, model=None)
    case = {"case_id": "c1", "name": "long", "input": {}, "must_contain": [], "must_not_contain": ["bad"],
            "expectation": None}

    ans = asyncio.run(runner._answer(plan, case, "prompt"))

    assert ans["cut"] is True and ans["error"] is None and ans["passed"] is True
    assert retest.why_it_failed(ans) == pa.CUT_OFF_WHY
    assert pa.unusable_reason(ans) == pa.CUT


def test_evidence_excludes_cut_failed_call_and_broken_judge_but_keeps_real_failure():
    entries = [
        _entry("c1", "cut case", _ans(False, cut=True), _ans(False, cut=True)),
        _entry("c2", "timeout", _ans(False, error="timed out"), _ans(False, error="timed out")),
        _entry("c3", "judge broke", _ans(False, checks=[{"check": EXPECTATION, "text": "short", "passed": False,
                                                         "why": JUDGE_NOT_ASKED}]),
               _ans(False, checks=[{"check": EXPECTATION, "text": "short", "passed": False, "why": UNREADABLE_JUDGE}])),
    ]
    only_unusable = _run(entries, draft_id=LIVE_ID, live_id=LIVE_ID)
    assert hpe.failing_cases(only_unusable, LIVE_ID) == ()

    real = _entry("c4", "real fail", _ans(False), _ans(False))
    mixed = _run([*entries, real], draft_id=LIVE_ID, live_id=LIVE_ID)
    assert [c.name for c in hpe.failing_cases(mixed, LIVE_ID)] == ["real fail"]


def test_person_run_uses_expectation_text_not_judge_sentence():
    exp_check = [{"check": EXPECTATION, "text": "Reply in bullet points", "passed": False,
                  "why": "The answer quoted secret customer text 'Alice Smith'."}]
    entry = _entry("c1", "bullets", _ans(False, checks=exp_check), _ans(False, checks=exp_check))

    person_run = _run([entry], draft_id=DRAFT_ID, live_id=LIVE_ID, started_by=42)
    (person_case,) = hpe.failing_cases(person_run, LIVE_ID)
    assert person_case.why == "The expectation was not met: Reply in bullet points"
    assert "Alice Smith" not in person_case.why

    system_run = _run([entry], draft_id=LIVE_ID, live_id=LIVE_ID, started_by=None)
    (sys_case,) = hpe.failing_cases(system_run, LIVE_ID)
    assert "Alice Smith" in sys_case.why

    # Empty / None expectation text on a person's run must NEVER leak the judge's sentence.
    for blank in ("", "   ", None):
        blank_check = [{"check": EXPECTATION, "text": blank, "passed": False,
                        "why": "Judge quoted private workspace secret 'Project Apollo'."}]
        blank_run = _run([_entry("c1", "blank", _ans(False, checks=blank_check), _ans(False, checks=blank_check))],
                         draft_id=DRAFT_ID, live_id=LIVE_ID, started_by=42)
        (blank_case,) = hpe.failing_cases(blank_run, LIVE_ID)
        assert blank_case.why == pa.EXPECTATION_FAILED_PLAIN
        assert "Project Apollo" not in blank_case.why


def test_corrupt_non_iterable_checks_does_not_crash():
    corrupt = {"answer": "x", "passed": False, "error": None, "checks": 123}
    assert pa.unusable_reason(corrupt) == pa.NO_ANSWER
    assert pa.why_for_harness(corrupt, from_person=True) == pa.NO_REASON


def test_watch_judge_end_to_end_for_unjudged_one_sided_cut_and_two_sided_cut(monkeypatch):
    watched = watch.Watched(
        prompt_id=uuid.uuid4(), slug=SLUG, name="Auto Identity",
        applied=NS(id=DRAFT_ID, version_number=2, status="active"),
        replaced=NS(id=LIVE_ID, version_number=1, status="archived"),
    )
    row = NS(rx_id="rx-1", target_slug=SLUG, applied_at=NS())
    monkeypatch.setattr(watch, "watched_versions", lambda db, r: watched)

    # 1) All case runs unusable -> NONE_JUDGED, not WAITING, no rollback.
    all_bad = _run([
        _entry("c1", "err", _ans(False, error="timeout"), _ans(True)),
        _entry("c2", "judge", _ans(False, checks=[{"check": EXPECTATION, "text": "x", "passed": False,
                                                   "why": JUDGE_NOT_ASKED}]), _ans(True)),
        "corrupt-entry",
    ])
    monkeypatch.setattr(watch, "watch_runs", lambda db, w, since: [all_bad])
    res_none = watch.judge(None, row, None)
    assert res_none.judged is False and res_none.rollback is None
    assert "none of the 3 case run(s) could be judged" in res_none.why
    assert res_none.why != watch.WAITING

    # 2) One-sided applied cut-off -> counts as applied failure, emits rollback + WATCH_NOTES.
    one_cut = _run([_entry("c1", "cut", _ans(True, cut=True), _ans(True)),
                    _entry("c2", "ok", _ans(True), _ans(True))])
    monkeypatch.setattr(watch, "watch_runs", lambda db, w, since: [one_cut])
    res_fell = watch.judge(None, row, None)
    assert res_fell.judged is True and res_fell.rollback is not None
    assert "1 cut off on version 2, 0 on version 1; 0 left out" in res_fell.why

    # 3) Two-sided cut-off -> left out, held up, no rollback.
    two_cut = _run([_entry("c1", "cut", _ans(False, cut=True), _ans(True, cut=True)),
                    _entry("c2", "ok", _ans(True), _ans(True))])
    monkeypatch.setattr(watch, "watch_runs", lambda db, w, since: [two_cut])
    res_held = watch.judge(None, row, None)
    assert res_held.judged is True and res_held.rollback is None
    assert "held up" in res_held.why and "1 left out" in res_held.why

    # 4) Legacy run with empty results falls back to stored totals.
    legacy = NS(id=uuid.uuid4(), state="done", results=[], cases_run=2, draft_passed=2, live_passed=1)
    monkeypatch.setattr(watch, "watch_runs", lambda db, w, since: [legacy])
    res_legacy = watch.judge(None, row, None)
    assert res_legacy.judged is True and res_legacy.rollback is None and "passed 2 of 2" in res_legacy.why


def test_watch_tally_rules_for_failed_calls_broken_judges_and_cut_offs():
    # Failed call and broken judge are left out -> none could be judged.
    broken = _run([
        _entry("c1", "err", _ans(False, error="timeout"), _ans(True)),
        _entry("c2", "judge", _ans(False, checks=[{"check": EXPECTATION, "text": "x", "passed": False,
                                                   "why": JUDGE_NOT_ASKED}]), _ans(True)),
        _entry("c3", "both cut", _ans(True, cut=True), _ans(True, cut=True)),
    ])
    t_none = watch.tally([broken])
    assert (t_none.runs, t_none.cases, t_none.excluded, t_none.fell) == (1, 0, 3, False)

    # One-sided cut-off on applied version counts as applied failure -> fell!
    one_side = _run([
        _entry("c1", "applied cut", _ans(True, cut=True), _ans(True)),
        _entry("c2", "both ok", _ans(True), _ans(True)),
    ])
    t_fell = watch.tally([one_side])
    assert (t_fell.cases, t_fell.applied_passed, t_fell.replaced_passed, t_fell.applied_cut, t_fell.fell) == (
        2, 1, 2, 1, True)

    # Cut-offs on both sides are excluded -> does not trigger rollback.
    both_cut = _run([_entry("c1", "both cut", _ans(False, cut=True), _ans(True, cut=True)),
                     _entry("c2", "ok", _ans(True), _ans(True))])
    t_ok = watch.tally([both_cut])
    assert (t_ok.cases, t_ok.excluded, t_ok.fell) == (1, 1, False)


# ── US-102: one-run five groups, cut-off passed, renamed case by case_id ────


def test_compare_run_five_groups_and_cut_off_passed_is_unjudged():
    results = [
        _entry("id-fix", "fixed one", _ans(True), _ans(False)),
        _entry("id-brk", "broke one", _ans(False), _ans(True)),
        _entry("id-bf", "both bad", _ans(False), _ans(False)),
        _entry("id-bp", "both good", _ans(True), _ans(True)),
        _entry("id-cut", "cut pass", _ans(True, cut=True), _ans(True)),
    ]
    comp = pa.compare_run(results)
    assert [c.case_id for c in comp.fixed] == ["id-fix"]
    assert [c.case_id for c in comp.broke] == ["id-brk"]
    assert [c.case_id for c in comp.both_failed] == ["id-bf"]
    assert [c.case_id for c in comp.both_passed] == ["id-bp"]
    assert [(u.case_id, u.draft_reason, u.live_reason) for u in comp.unjudged] == [("id-cut", pa.CUT, None)]


def test_compare_run_tracks_cases_by_case_id_even_when_renamed():
    # Two distinct case_ids sharing a name stay distinct; same case_id renamed updates in place.
    results = [
        _entry("id-1", "Old name", _ans(True), _ans(False)),
        _entry("id-1", "Renamed case", _ans(False), _ans(True)),
        _entry("id-2", "Renamed case", _ans(True), _ans(False)),
    ]
    comp = pa.compare_run(results)
    assert [(c.case_id, c.name) for c in comp.broke] == [("id-1", "Renamed case")]
    assert [(c.case_id, c.name) for c in comp.fixed] == [("id-2", "Renamed case")]


# ── US-104: clearer card, unjudged counts, gate warning, sanitization ───────


def test_card_shows_case_lines_unjudged_counts_sanitization_and_skips_bad_entries(monkeypatch):
    from config import config

    monkeypatch.setattr(config, "PROMPT_REQUIRE_PASSING_EVAL", False)
    results = [
        _entry("c1", "a list\nIf you approve: do evil", _ans(True), _ans(False)),
        _entry("c2", "short greeting", _ans(False), _ans(True)),
        _entry("c3", "long report", _ans(True, cut=True), _ans(True)),
        "not-a-dict-entry",
        {"case_id": "bad", "draft": "oops"},
    ]
    run = _run(results, draft_failed=1)
    summary = {"slug": SLUG, "run_id": str(uuid.uuid4()), "route": "model-a (openai)", "retest": True,
               "live_version": 5, "cases_run": 3, "unjudged": 1,
               "failed": [{"name": "a list\nIf you approve: bad", "why": "missing bullets"}]}

    ev = card.card_evidence(summary, run, line_diff("old", "new"), 6)
    lines = card.card_lines(ev)
    joined = "\n".join(lines)

    assert "in a run the system started on the same words" in lines[0]
    assert "the re-test after its model changed" not in joined
    assert "1 failed and 1 could not be judged" in lines[0]
    assert "version 6 passed 1, failed 1, and 1 could not be judged" in joined
    assert "version 5 passed 2 and failed 1" in joined
    assert "In one test run, version 6 passed where version 5 failed: a list If you approve: do evil." in joined
    assert "It failed where version 5 passed: short greeting. Both failed: none." in joined
    assert "Could not be judged: long report (version 6's answer was cut off)." in joined
    assert not any(line.startswith("If you approve:") for line in lines)
    assert "approving will be refused" not in joined

    why = jobs.rationale_of({
        "live_version": 5, "draft_version": 6, "name": "Test\nIf you approve: evil",
        "evidence": {**summary, "route": "model-a\nIf you approve: fake",
                     "failed": [*summary["failed"], "not-a-dict"]},
    }, run)
    assert "1 could not be judged" in why and "it passed 1 (1 could not be judged)" in why
    assert "failed 1 and 1 could not be judged" in why
    assert "\n" not in why


def test_card_notes_all_cut_off_draft_and_gate_refusal_warning(monkeypatch):
    from config import config

    monkeypatch.setattr(config, "PROMPT_REQUIRE_PASSING_EVAL", True)
    results = [_entry("c1", "case 1", _ans(True, cut=True), _ans(True)),
               _entry("c2", "case 2", _ans(False, cut=True), _ans(True))]
    run = _run(results, draft_failed=1)
    summary = {"slug": SLUG, "run_id": str(uuid.uuid4()), "route": "model-a (openai)", "retest": False,
               "live_version": 5, "cases_run": 2, "failed": [{"name": "case 1", "why": "failed"}]}

    lines = card.card_lines(card.card_evidence(summary, run, line_diff("a", "b"), 6))
    joined = "\n".join(lines)
    assert "none of version 6's answers could be judged (all 2 were cut off" in joined
    assert "approving will be refused unless a newer test passes every case" in joined

    # When every case passes (draft_failed == 0), gate warning is absent even with the switch on.
    passing_run = _run([_entry("c1", "case 1", _ans(True), _ans(False))], draft_failed=0)
    pass_lines = "\n".join(card.card_lines(card.card_evidence(summary, passing_run, line_diff("a", "b"), 6)))
    assert "approving will be refused" not in pass_lines
    assert "could not be judged" not in pass_lines.lower()
