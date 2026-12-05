"""PRD-294 US-306 — HARNESS watches a prompt change it made, and suggests rolling it back when its cases fall.

* **The metric** (``services.harness_prompt_watch.judge``, through ``harness_post_change.judge_prompt_change``):
  the case pass rate in the weekly re-runs, the version HARNESS made live against the one it replaced. Fewer
  passes is a fall: a ``prompt_rollback`` is suggested, unless an earlier one for the change is settled. No
  finished re-run, a version gone, or the version no longer live: nothing is judged.
* **The re-runs** (``queue_watch_runs``): one system run a week per applied change, for at most
  HARNESS_POST_CHANGE_MAX_WEEKS, while the version it made live is still live.
* **The card.** The rollback is its own Approvals card (one open card per prompt). Approving rolls the prompt
  back through the store's Roll back, the reason naming HARNESS and the approver, and moves the change to
  ``rolled_back``; a denial changes nothing; a prompt changed since ends ``drifted``; only a system admin
  decides (D19).

Postgres (``db_session``, rolled back); the routes are the real approval routes of the US-305 tests.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text

from core.auth import workspace_admin as admin
from core.models.harness import HarnessTaskLedger
from core.services.prompt_route_check import RouteKey
from services import harness_changes as hc
from services import harness_grants
from services import harness_post_change as hpc
from services import harness_prompt_change as hpcx
from services import harness_prompt_watch as watch
from tests import helpers_harness_changes as hcx
from tests import helpers_harness_grants as hgx
from tests.helpers_prd294_harness_prompts import a_run, an_entry, version
from tests.helpers_prd294_prompts import (  # noqa: F401 - db_session is a fixture used by name
    SLUG, audit_rows, changes, clerk_ctx, db_session, settle, versions,
)
from tests.test_prd294_us305_harness_prompt_apply import (  # noqa: F401 - fixtures used by name
    GRANT_ROWS, GRANTS, LEDGER, _client, _elsewhere, _owner, _quiet, _rows, home,
)

CHANGE_RX = "rx-40-p001"
RUN = 42
APPLIED_AT = datetime(2026, 11, 25, 10, tzinfo=timezone.utc)  # a Wednesday in 2026-W48
WEEK = "2026-W49"
NOW = datetime(2026, 12, 2, 10, tzinfo=timezone.utc)
AFTER = datetime(2026, 11, 30, 4)  # a re-run's start, naive UTC as the runs table stores it
ROUTE_NOW = RouteKey(service="orchestrator", provider="openai", model="model-a")
APPROVER_NAME = "System Admin"  # the home fixture's system admin


@pytest.fixture
def changed(db_session, home):  # noqa: F811
    """HARNESS's applied change of ``home``'s prompt: version 2 live in place of version 1."""
    _make_live(db_session, home.prompt, 2)
    row = HarnessTaskLedger(workspace_id=home.ws_id, state="applied", rx_id=CHANGE_RX, run_id=40,
                            kind=hc.PROMPT_CHANGE, target_slug=SLUG, prior_value={"version": 1},
                            proposed_value={"version": 2}, applied_at=APPLIED_AT, value_at_apply={"version": 1})
    db_session.add(row)
    settle(db_session)
    return row


def _make_live(db, prompt, number: int) -> None:
    db.execute(text("UPDATE system_prompt_versions SET status = 'archived' WHERE prompt_id = :p AND status = 'active'"),
               {"p": prompt.id})
    db.execute(text("UPDATE system_prompt_versions SET status = 'active' WHERE prompt_id = :p AND version_number = :n"),
               {"p": prompt.id, "n": number})
    db.expire_all()


def _rerun(db, prompt, applied_passes: int, replaced_passes: int, started_at=AFTER, **kw):
    """A finished weekly re-run of two cases: version 2 (applied) against version 1 (replaced)."""
    entries = [an_entry(f"case {n}", n < applied_passes, n < replaced_passes) for n in range(2)]
    return a_run(db, prompt, 2, 1, entries=entries, started_at=started_at, **kw)


# ── the metric ───────────────────────────────────────────────────────────────


def test_a_change_that_held_up_is_judged_and_not_rolled_back(db_session, home, changed):  # noqa: F811
    _rerun(db_session, home.prompt, 2, 1)

    judged = hpc.judge_prompt_change(db_session, changed)

    assert judged.judged is True and judged.rollback is None
    assert judged.why == watch.HELD.format(runs=1, applied=2, applied_passed=2, cases=2, replaced=1, replaced_passed=1)


def test_a_change_whose_cases_fell_suggests_its_rollback(db_session, home, changed):  # noqa: F811
    _rerun(db_session, home.prompt, 0, 2)
    _rerun(db_session, home.prompt, 1, 1, started_at=AFTER + timedelta(days=7))

    judged = hpc.judge_prompt_change(db_session, changed)

    assert judged.judged is True and watch.SUGGESTED.format(replaced=1) in judged.why
    rollback = judged.rollback
    assert (rollback.target_id, rollback.target_slug, rollback.target_name) == (None, SLUG, home.prompt.display_name)
    assert (rollback.current_value, rollback.proposed_value) == ({"version": 2}, {"version": 1, "rx_id": CHANGE_RX})
    assert (rollback.evidence["applied_passed"], rollback.evidence["replaced_passed"]) == (1, 3)


def test_a_change_with_a_settled_rollback_gets_no_new_one(db_session, home, changed):  # noqa: F811
    _rerun(db_session, home.prompt, 0, 2)

    judged = hpc.judge_prompt_change(db_session, changed, "denied")

    assert judged.rollback is None and watch.SETTLED.format(state="denied") in judged.why


@pytest.mark.parametrize("case, why", [
    ("no-rerun", watch.WAITING), ("still-running", watch.WAITING), ("a-persons-run", watch.WAITING),
    ("before-it-applied", watch.WAITING), ("no-longer-live", watch.NOT_LIVE.format(applied=2)),
    ("prompt-gone", watch.GONE),
])
def test_nothing_is_judged_without_a_finished_rerun_of_the_live_change(db_session, home, changed,  # noqa: F811
                                                                      case, why):
    if case == "still-running":
        _rerun(db_session, home.prompt, 0, 2, state="running")
    elif case == "a-persons-run":
        _rerun(db_session, home.prompt, 0, 2, started_by=home.admin.pk)
    elif case == "before-it-applied":
        _rerun(db_session, home.prompt, 0, 2, started_at=datetime(2026, 11, 24))
    elif case == "no-longer-live":
        _rerun(db_session, home.prompt, 0, 2)
        _make_live(db_session, home.prompt, 3)
    elif case == "prompt-gone":
        changed.target_slug = "no-such-prompt"

    judged = hpc.judge_prompt_change(db_session, changed)

    assert (judged.judged, judged.why, judged.rollback) == (False, why, None)


# ── the weekly re-runs ───────────────────────────────────────────────────────


@pytest.fixture
def started(monkeypatch):
    """The runner's jobs, recorded; every prompt's model reads ``ROUTE_NOW``."""
    from core.services import prompt_route_check, prompt_test_runner

    runs = []
    monkeypatch.setattr(prompt_route_check, "route_now", lambda db, slug, ws: ROUTE_NOW)
    monkeypatch.setattr(prompt_test_runner, "queue_run", lambda db, run_id, ws: runs.append(run_id))
    return runs


def _watch_runs(db, setup):
    from core.models.system_prompts import SystemPromptTestRun

    db.expire_all()
    return db.query(SystemPromptTestRun).filter(SystemPromptTestRun.prompt_id == setup.prompt.id).all()


def test_one_rerun_a_week_runs_the_applied_version_against_the_replaced_one(db_session, home, changed,  # noqa: F811
                                                                           started):
    assert watch.queue_watch_runs(db_session, home.ws, WEEK, 4, now=NOW) == 1
    assert watch.queue_watch_runs(db_session, home.ws, WEEK, 4, now=NOW) == 0  # within the week, and in progress

    (run,) = _watch_runs(db_session, home)
    assert started == [run.id]
    assert (run.draft_version_id, run.live_version_id, run.started_by, run.state) == (
        version(db_session, home.prompt, 2).id, version(db_session, home.prompt, 1).id, None, "queued")
    assert (run.route_provider, run.route_model) == ("openai", "model-a")


@pytest.mark.parametrize("case", ["max-runs", "check-over", "no-longer-live", "rerun-this-week"])
def test_no_rerun_once_the_watch_is_over_or_not_due(db_session, home, changed, started, case):  # noqa: F811
    week = WEEK
    if case == "max-runs":
        for hours in (2, 3):  # two re-runs already, both over a week before NOW
            _rerun(db_session, home.prompt, 1, 1, started_at=APPLIED_AT.replace(tzinfo=None) + timedelta(hours=hours))
    elif case == "check-over":
        week = "2027-W10"
    elif case == "no-longer-live":
        _make_live(db_session, home.prompt, 3)
    else:
        _rerun(db_session, home.prompt, 1, 1, started_at=NOW.replace(tzinfo=None) - timedelta(days=2))
    settle(db_session)

    assert watch.queue_watch_runs(db_session, home.ws, week, 2, now=NOW) == 0
    assert started == []


# ── the card ─────────────────────────────────────────────────────────────────


def _raise_rollback(db, setup) -> harness_grants.Raised:
    """The weekly check, then PRESCRIBE over it, then its cards, as one HARNESS run does."""
    checked = hpc.check_sync(db, setup.ws, WEEK, hpc.settings_from_config())
    evidence = hc.Evidence(hcx.evidence().metrics, {"issues": [], hpc.KEY: checked}, hc.settings_from_config())
    prescribed = hc.prescribe(evidence, RUN, None)
    return harness_grants.raise_cards(db, setup.ws, RUN, prescribed.valid, {"window": WEEK})


def _fell(db, setup):
    _rerun(db, setup.prompt, 0, 2)
    settle(db)


def test_a_fall_raises_its_own_rollback_card(db_session, home, changed):  # noqa: F811
    _fell(db_session, home)

    assert _raise_rollback(db_session, home).pending == 1

    rollback = [row for row in _rows(db_session, home, LEDGER) if row["kind"] == hc.PROMPT_ROLLBACK]
    assert len(rollback) == 1
    assert (rollback[0]["target_slug"], rollback[0]["target_agent_id"], rollback[0]["state"]) == (SLUG, None, "pending")
    assert (rollback[0]["prior_value"], rollback[0]["proposed_value"]) == ({"version": 2},
                                                                           {"version": 1, "rx_id": CHANGE_RX})
    (grant,) = _rows(db_session, home, GRANT_ROWS)
    assert f"roll the stored prompt {home.prompt.display_name} back, live version 2 → version 1" in grant["question_md"]
    assert "Only a system admin can approve or deny this card." in grant["question_md"]
    assert hpcx.is_prompt_card(db_session, home.ws_id, grant["id"]) is True


def test_the_weekly_report_says_how_the_change_did(db_session, home, changed):  # noqa: F811
    _fell(db_session, home)

    checked = hpc.check_sync(db_session, home.ws, WEEK, hpc.settings_from_config())

    (line,) = checked.lines
    assert line.startswith(f"- The stored prompt {SLUG}, changed by HARNESS 2026-11-25: in 1 weekly re-run(s)")
    assert len(checked.prompt_rollbacks) == 1 and checked.rollbacks == ()


def test_a_prompt_with_an_open_card_gets_no_rollback_card_beside_it(db_session, home, changed):  # noqa: F811
    _fell(db_session, home)
    db_session.add(HarnessTaskLedger(workspace_id=home.ws_id, state="pending", rx_id="rx-41-p001", run_id=41,
                                     kind=hc.PROMPT_CHANGE, target_slug=SLUG, prior_value={"version": 2},
                                     proposed_value={"version": 3}))
    settle(db_session)

    assert _raise_rollback(db_session, home).pending == 0


def _rollback_card(db, setup):
    _fell(db, setup)
    _raise_rollback(db, setup)
    (grant,) = _rows(db, setup, GRANT_ROWS)
    (row,) = [row for row in _rows(db, setup, LEDGER) if row["kind"] == hc.PROMPT_ROLLBACK]
    return grant, row


def _state(db, setup, rx_id: str) -> str:
    return next(row["state"] for row in _rows(db, setup, LEDGER) if row["rx_id"] == rx_id)


def test_approving_rolls_the_prompt_back_and_closes_the_change(db_session, home, changed):  # noqa: F811
    grant, row = _rollback_card(db_session, home)

    response = _client(db_session, clerk_ctx(home.ws_id, home.admin)).post(f"{GRANTS}/{grant['id']}/grant")

    assert response.status_code == 200, response.text
    assert versions(db_session, home.prompt.id) == [(1, "active"), (2, "archived"), (3, "draft")]
    [change] = changes(db_session, home.prompt.id)
    assert (change.from_version, change.to_version, change.action, change.made_by) == (2, 1, "roll_back",
                                                                                    home.admin.pk)
    assert change.reason == f"Rolled back by HARNESS, approved by {APPROVER_NAME}"
    [audited] = audit_rows(db_session, home.prompt.id)
    assert (audited.action, audited.user_id) == ("prompts:roll_back", home.admin.pk)
    assert hgx.row(db_session, row["id"])["state"] == "applied"
    assert _state(db_session, home, CHANGE_RX) == "rolled_back"


def test_denying_the_rollback_changes_nothing(db_session, home, changed):  # noqa: F811
    grant, row = _rollback_card(db_session, home)

    response = _client(db_session, clerk_ctx(home.ws_id, home.admin)).post(f"{GRANTS}/{grant['id']}/deny")
    harness_grants.reconcile(db_session, home.ws)

    assert response.status_code == 200, response.text
    assert hgx.row(db_session, row["id"])["state"] == "denied"
    assert versions(db_session, home.prompt.id) == [(1, "archived"), (2, "active"), (3, "draft")]
    assert changes(db_session, home.prompt.id) == [] and _state(db_session, home, CHANGE_RX) == "applied"


def test_a_prompt_changed_since_the_card_ends_drifted(db_session, home, changed):  # noqa: F811
    grant, row = _rollback_card(db_session, home)
    _make_live(db_session, home.prompt, 3)
    settle(db_session)

    response = _client(db_session, clerk_ctx(home.ws_id, home.admin)).post(f"{GRANTS}/{grant['id']}/grant")

    assert response.status_code == 200, response.text
    assert hgx.row(db_session, row["id"])["state"] == "drifted"
    assert versions(db_session, home.prompt.id) == [(1, "archived"), (2, "archived"), (3, "active")]
    assert _state(db_session, home, CHANGE_RX) == "applied"


def test_a_workspace_owner_who_is_not_a_system_admin_cannot_roll_back(db_session, home, changed):  # noqa: F811
    grant, row = _rollback_card(db_session, home)
    owner = _owner(db_session, home)

    response = _client(db_session, clerk_ctx(home.ws_id, owner)).post(f"{GRANTS}/{grant['id']}/grant")

    assert (response.status_code, response.json()["detail"]) == (403, admin.SYSTEM_ADMIN_ONLY)
    assert hgx.row(db_session, row["id"])["state"] == "pending"
    assert versions(db_session, home.prompt.id) == [(1, "archived"), (2, "active"), (3, "draft")]


def test_no_rollback_is_applied_outside_d12(db_session, home, changed, monkeypatch):  # noqa: F811
    import asyncio

    from modules.tools.discovery.handlers_harness import harness_apply

    grant, row = _rollback_card(db_session, home)
    db_session.execute(text("UPDATE approval_grants SET status = 'granted', granted_at = now(), granted_by = :by "
                            "WHERE id = :id"), {"by": f"user:{home.admin.clerk_id}", "id": grant["id"]})
    settle(db_session)
    _elsewhere(db_session, home, monkeypatch, "switch-off")

    reply = asyncio.run(harness_apply(db_session, home.ws_id, {"rx_id": row["rx_id"]}))

    assert reply["success"] is False
    assert hgx.row(db_session, row["id"])["entry"]["reason"] == hpcx.NOT_HERE
    assert versions(db_session, home.prompt.id) == [(1, "archived"), (2, "active"), (3, "draft")]
