"""PRD-294 US-304 — HARNESS writes, saves and tests a draft of a stored prompt whose cases fail, then proposes it.

* **The call** (``services.harness_prompt_draft``): one model call, through ``create_llm_manager`` with the
  contract's service, booked as ``harness_prompt_draft`` (overhead). Its messages are the stored prompt
  ``harness-prompt-draft`` with the answer shape, then the prompt's name, use, placeholders, live text and
  failing cases; a test case of ``harness-prompt-draft`` renders the same call. The draft is read between
  ``<draft>`` and ``</draft>``.
* **The evidence** (``services.harness_prompt_evidence``): the latest finished run in which the live version
  answered has cases it failed. Skipped: HARNESS's own prompt, a prompt with an open card or a run in
  progress, and a run HARNESS already acted on. A re-test of a version HARNESS wrote is evidence.
* **The jobs** (``services.harness_prompt_jobs``): the tick queues one draft per prompt with evidence, only
  under D12; the draft job makes the call, saves the draft through the store (a refused draft, or a failed
  call, raises no card) and starts its test against the live version, a system run; the propose job raises
  the card once the test finished, and none when it failed or never finished.

The model and the job queue are faked; the rest runs on Postgres (``db_session``, rolled back).
"""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core.models.system_prompts import SystemPromptTestRun
from core.services.prompt_contracts.harness import HARNESS_DRAFT_SLUG
from core.services.prompt_route_check import RouteKey
from services import harness_prompt_draft as hpd
from services import harness_prompt_evidence as hpe
from services import harness_prompt_jobs as jobs
from tests.helpers_prd294_harness_prompts import FAILED_WHY, ROUTE_LABEL, a_case, a_run, an_entry, version
from tests.helpers_prd294_prompts import SLUG, db_session, filled, stored_prompt, versions  # noqa: F401
from tests.test_prd294_us305_harness_prompt_apply import (  # noqa: F401 - fixtures used by name
    GRANT_ROWS, LEDGER, _elsewhere, _quiet, _rows, home,
)

RUN = 7
WINDOW = "2026-W49"
CASE = "names the agent"
NEW_TEXT = filled(extra=" Always name the agent.")
ROUTE_NOW = RouteKey(service="orchestrator", provider="openai", model="model-a")


# ── the call ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("answer, draft", [
    ("Here it is.\n<draft>\nLine one.\nLine two.\n</draft>\nDone.", "Line one.\nLine two."),
    ("No markers at all.", None),
    ("<draft>\n   \n</draft>", None),
    ("</draft> backwards <draft>", None),
])
def test_the_draft_is_read_between_its_markers(answer, draft):
    assert hpd.read_draft(answer) == draft


def test_the_values_name_the_placeholders_and_at_most_ten_failing_cases():
    failing = [hpe.FailingCase(name=f"case {n}", input={"task": "ü"}, why=FAILED_WHY) for n in range(12)]

    values = hpd.case_values("Agent identity", "Every agent's prompt", "Live text", ("b", "a"), failing)
    plain = hpd.case_values("Agent identity", "Every agent's prompt", "Live text", (), failing[:1])

    assert values["placeholders"] == "{a}, {b}" and plain["placeholders"] == hpd.NO_PLACEHOLDERS
    sent = json.loads(values["failing_cases"])
    assert len(sent) == hpd.FAILING_CASES_SENT and sent[0] == {"name": "case 0", "input": {"task": "ü"},
                                                               "why": FAILED_WHY}
    assert "ü" in values["failing_cases"]


def test_a_test_case_of_harness_own_prompt_renders_the_call_harness_makes():
    from core.services.prompt_renderers.harness import render_harness_prompt_draft

    values = hpd.case_values("Agent identity", "Every agent's prompt", "Live text", ("a",), ())

    rendered = asyncio.run(render_harness_prompt_draft("Improve the prompt.", values, "ws"))

    assert rendered.messages == hpd.draft_messages("Improve the prompt.", values)
    system, user = rendered.messages
    assert system["content"].endswith(hpd.ANSWER_FORMAT) and "Live text" in user["content"]


def test_the_call_is_booked_as_harness_overhead():
    from services.credits.classification import is_overhead

    assert hpd.HARNESS_DRAFT_PURPOSE == "harness_prompt_draft" and is_overhead(hpd.HARNESS_DRAFT_PURPOSE)


def test_one_call_writes_the_draft_on_the_contracts_service(monkeypatch):
    calls = []

    class Model:
        async def generate_response(self, messages):
            calls.append(messages)
            return NS(content="<draft>\nA better text\n</draft>")

    def manager(**kwargs):
        calls.append(kwargs)
        return Model()

    monkeypatch.setattr(hpd, "create_llm_manager", manager)
    monkeypatch.setattr(hpd, "_stored_text", lambda: "Improve the prompt.")
    values = hpd.case_values("Agent identity", "Every agent's prompt", "Live text", (), ())

    draft = asyncio.run(hpd.write_draft(values, "ws-1", "7:agent-identity"))

    assert draft == "A better text"
    built, messages = calls
    assert (built["service_name"], built["request_type"], built["workspace_id"]) == (
        "orchestrator", "harness_prompt_draft", "ws-1")
    assert messages == [dict(m) for m in hpd.draft_messages("Improve the prompt.", values)]


# ── the evidence ─────────────────────────────────────────────────────────────


def _failing_retest(db, prompt, live: int = 1):
    """A finished re-test of version ``live`` in which the one case failed."""
    a_case(db, prompt, CASE)
    return a_run(db, prompt, live, live, entries=[an_entry(CASE, False, False)])


def _evidence(db, ws):
    return [found for found in hpe.prompts_to_draft(db, ws) if found.slug == SLUG]


def test_a_prompt_whose_cases_fail_on_its_live_version_is_evidence(db_session, home):  # noqa: F811
    run = _failing_retest(db_session, home.prompt)

    (found,) = _evidence(db_session, home.ws)

    assert (found.run_id, found.live_version, found.retest, found.cases_run) == (run.id, 1, True, 1)
    assert found.failing == (hpe.FailingCase(name=CASE, input={"task": CASE}, why=FAILED_WHY),)
    assert found.summary() == {"slug": SLUG, "run_id": str(run.id), "route": ROUTE_LABEL, "retest": True,
                               "live_version": 1, "cases_run": 1, "failed": [{"name": CASE, "why": FAILED_WHY}]}


def test_a_run_with_no_failure_is_no_evidence(db_session, home):  # noqa: F811
    a_case(db_session, home.prompt, CASE)
    a_run(db_session, home.prompt, 1, 1, entries=[an_entry(CASE, True, True)])

    assert _evidence(db_session, home.ws) == []


def _harness_version(db, prompt, number: int, moment: datetime) -> None:
    db.execute(text("UPDATE system_prompt_versions SET created_by = :by, created_at = :at "
                    "WHERE prompt_id = :p AND version_number = :n"),
               {"by": hpe.HARNESS_AUTHOR, "at": moment, "p": prompt.id, "n": number})


def _skip(db, setup, why: str) -> None:
    """Make the failing re-test of ``setup``'s prompt one HARNESS may not act on now, for ``why``."""
    from core.models.harness import HarnessTaskLedger

    run = _failing_retest(db, setup.prompt)
    if why == "open-card":
        db.add(HarnessTaskLedger(workspace_id=setup.ws_id, state="pending", rx_id="rx-6-p001", run_id=6,
                                 kind="prompt_change", target_slug=SLUG, prior_value={"version": 1},
                                 proposed_value={"version": 2}))
    elif why == "active-run":
        a_run(db, setup.prompt, 2, 1, state="running")
    elif why == "drafted-since":
        _harness_version(db, setup.prompt, 3, run.started_at + timedelta(minutes=1))
    else:  # HARNESS's own test of its draft is the latest run
        _harness_version(db, setup.prompt, 3, run.started_at - timedelta(days=1))
        a_run(db, setup.prompt, 3, 1, entries=[an_entry(CASE, True, False)], started_at=datetime.utcnow())
    db.flush()


@pytest.mark.parametrize("why", ["open-card", "active-run", "drafted-since", "harness-test"])
def test_evidence_harness_may_not_act_on_now_is_skipped(db_session, home, why):  # noqa: F811
    _skip(db_session, home, why)

    assert _evidence(db_session, home.ws) == []


def test_harness_never_drafts_its_own_prompt(db_session, home):  # noqa: F811
    own = stored_prompt(db_session, slug=HARNESS_DRAFT_SLUG, versions=[("Improve the prompt.", "active")])
    _failing_retest(db_session, own)

    assert [found for found in hpe.prompts_to_draft(db_session, home.ws) if found.slug == HARNESS_DRAFT_SLUG] == []


def test_a_retest_of_a_version_harness_wrote_is_evidence(db_session, home):  # noqa: F811
    _harness_version(db_session, home.prompt, 1, datetime.utcnow() - timedelta(days=30))
    run = _failing_retest(db_session, home.prompt)

    assert [found.run_id for found in _evidence(db_session, home.ws)] == [run.id]


# ── the tick ─────────────────────────────────────────────────────────────────


@pytest.fixture
def queued(monkeypatch):
    """The jobs HARNESS queues, recorded instead of written."""
    recorded = []

    def enqueue(db, kind, payload, **options):
        recorded.append(NS(kind=kind, payload=payload, **options))
        return uuid.uuid4()

    monkeypatch.setattr(jobs, "enqueue", enqueue)
    monkeypatch.setattr(jobs, "enqueue_now", lambda kind, payload, **options: enqueue(None, kind, payload, **options))
    return recorded


def test_the_run_queues_one_tick_for_the_default_workspace_only(home, queued):  # noqa: F811
    assert jobs.queue_tick(home.ws, RUN, WINDOW) is True
    assert jobs.queue_tick(str(uuid.uuid4()), RUN, WINDOW) is False

    (tick,) = queued
    assert (tick.kind, tick.payload, tick.key, tick.workspace_id) == (jobs.TICK_KIND, {"run_id": RUN, "window": WINDOW},
                                                                      str(RUN), home.ws)


def test_a_tick_that_cannot_be_queued_is_logged_and_the_run_goes_on(home, monkeypatch):  # noqa: F811
    def broken(*args, **kwargs):
        raise RuntimeError("queue down")

    monkeypatch.setattr(jobs, "enqueue_now", broken)

    assert jobs.queue_tick(home.ws, RUN, WINDOW) is False


def test_the_harness_run_queues_its_prompt_step(monkeypatch):
    from services.harness_service import HarnessService

    asked = []
    monkeypatch.setattr(jobs, "queue_tick", lambda ws, run_id, window: asked.append((ws, run_id, window)) or True)

    assert asyncio.run(HarnessService()._phase_prompts("ws-1", RUN, WINDOW)) is True
    assert asked == [("ws-1", RUN, WINDOW)]


def test_the_tick_queues_one_draft_per_prompt_with_evidence(db_session, home, queued):  # noqa: F811
    run = _failing_retest(db_session, home.prompt)

    jobs.run_tick(db_session, home.ws, {"run_id": RUN, "window": WINDOW})

    (draft,) = [job for job in queued if job.payload.get("slug") == SLUG]
    assert (draft.kind, draft.key, draft.workspace_id) == (jobs.DRAFT_KIND, f"{RUN}:{SLUG}", home.ws)
    assert draft.payload == {"run_id": RUN, "window": WINDOW, "seq": draft.payload["seq"], "slug": SLUG,
                             "prompt_id": str(home.prompt.id), "live_version_id": str(version(db_session, home.prompt, 1).id),
                             "evidence_run_id": str(run.id)}


@pytest.mark.parametrize("where", ["another-workspace", "switch-off", "report-only"])
def test_the_tick_does_nothing_outside_d12(db_session, home, queued, monkeypatch, where):  # noqa: F811
    _failing_retest(db_session, home.prompt)
    _elsewhere(db_session, home, monkeypatch, where)

    assert jobs.run_tick(db_session, home.ws, {"run_id": RUN, "window": WINDOW}) == {"watch_runs": 0, "drafts": 0}
    assert queued == []


# ── the draft ────────────────────────────────────────────────────────────────


@pytest.fixture
def drafting(db_session, home, queued, monkeypatch):  # noqa: F811
    """The draft job's world: its sessions are the test's, the model writes ``state.answer`` (or raises it), the
    route reads ``ROUTE_NOW`` and the runner's job is recorded."""
    from core.services import prompt_route_check, prompt_test_runner

    state = NS(answer=NEW_TEXT, asked=[], runs=[])

    async def write_draft(values, workspace_id, key):
        state.asked.append((dict(values), workspace_id, key))
        if isinstance(state.answer, Exception):
            raise state.answer
        return state.answer

    monkeypatch.setattr("core.jobs.worker.on_own_session", lambda work, *args: work(db_session, *args))
    monkeypatch.setattr(hpd, "write_draft", write_draft)
    monkeypatch.setattr(prompt_route_check, "route_now", lambda db, slug, ws: ROUTE_NOW)
    monkeypatch.setattr(prompt_test_runner, "queue_run", lambda db, run_id, ws: state.runs.append(run_id))
    state.evidence_run = _failing_retest(db_session, home.prompt)
    (state.evidence,) = _evidence(db_session, home.ws)
    state.payload = jobs._draft_payload(state.evidence, RUN, WINDOW, 1)
    return state


def _new_runs(db, prompt, before):
    db.expire_all()
    return [run for run in db.query(SystemPromptTestRun).filter(SystemPromptTestRun.prompt_id == prompt.id)
            if run.id != before]


def test_a_draft_is_written_saved_and_tested_against_the_live_version(db_session, home, queued,  # noqa: F811
                                                                      drafting):
    test_run_id = asyncio.run(jobs.draft_one(home.ws, drafting.payload))

    (values, ws, key), = drafting.asked
    assert (ws, key) == (home.ws, f"{RUN}:{SLUG}")
    assert json.loads(values["failing_cases"]) == [{"name": CASE, "input": {"task": CASE}, "why": FAILED_WHY}]
    assert values["live_text"] == filled()
    draft = version(db_session, home.prompt, 4)
    assert (draft.status, draft.content, draft.created_by) == ("draft", NEW_TEXT, hpe.HARNESS_AUTHOR)
    (run,) = _new_runs(db_session, home.prompt, drafting.evidence_run.id)
    assert run.id == test_run_id and drafting.runs == [run.id]
    assert (run.draft_version_id, run.live_version_id, run.started_by, run.state) == (
        draft.id, version(db_session, home.prompt, 1).id, None, "queued")
    assert (run.route_service, run.route_provider, run.route_model) == ("orchestrator", "openai", "model-a")
    (look,) = [job for job in queued if job.kind == jobs.PROPOSE_KIND]
    assert (look.key, look.payload["poll"], look.payload["draft_version"], look.payload["live_version"]) == (
        f"{run.id}:1", 1, 4, 1)
    assert look.payload["evidence"] == drafting.evidence.summary()


@pytest.mark.parametrize("answer", ["A text that drops every name the code fills in.", None,
                                    RuntimeError("the model is down")])
def test_a_draft_that_is_refused_missing_or_failed_raises_no_card(db_session, home, queued, drafting,  # noqa: F811
                                                                  answer):
    drafting.answer = answer

    assert asyncio.run(jobs.draft_one(home.ws, drafting.payload)) is None
    assert versions(db_session, home.prompt.id) == [(1, "active"), (2, "draft"), (3, "draft")]
    assert _new_runs(db_session, home.prompt, drafting.evidence_run.id) == [] and drafting.runs == []
    assert [job for job in queued if job.kind == jobs.PROPOSE_KIND] == []


def test_no_draft_is_written_once_the_evidence_moved(db_session, home, drafting):  # noqa: F811
    moved = {**drafting.payload, "evidence_run_id": str(uuid.uuid4())}

    assert asyncio.run(jobs.draft_one(home.ws, moved)) is None
    assert drafting.asked == []


def test_a_draft_written_while_harness_was_switched_off_is_not_saved(db_session, home, drafting,  # noqa: F811
                                                                     monkeypatch):
    from config import config

    async def switched_off_meanwhile(values, workspace_id, key):
        monkeypatch.setattr(config, "HARNESS_SELF_MANAGEMENT_ENABLED", False)
        return NEW_TEXT

    monkeypatch.setattr(hpd, "write_draft", switched_off_meanwhile)

    assert asyncio.run(jobs.draft_one(home.ws, drafting.payload)) is None
    assert versions(db_session, home.prompt.id) == [(1, "active"), (2, "draft"), (3, "draft")]
    assert _new_runs(db_session, home.prompt, drafting.evidence_run.id) == [] and drafting.runs == []


def test_a_draft_whose_model_is_not_set_is_saved_but_not_tested(db_session, home, drafting,  # noqa: F811
                                                                 monkeypatch):
    from core.services import prompt_route_check

    monkeypatch.setattr(prompt_route_check, "route_now", lambda db, slug, ws: None)

    assert asyncio.run(jobs.draft_one(home.ws, drafting.payload)) is None
    assert _new_runs(db_session, home.prompt, drafting.evidence_run.id) == []


# ── the card ─────────────────────────────────────────────────────────────────


def _look(db, setup, state: str, poll: int = 1, entries=()):
    """The propose job's payload for a test of draft 2 against version 1, in ``state``."""
    from services.harness_prompt_evidence import FailingCase, PromptEvidence

    run = a_run(db, setup.prompt, 2, 1, state=state, entries=entries, cost=0.004)
    evidence = PromptEvidence(prompt_id=setup.prompt.id, slug=SLUG, name=setup.prompt.display_name, used_by="",
                              live_version_id=run.live_version_id, live_version=1, live_text=filled(),
                              run_id=uuid.uuid4(), route=ROUTE_NOW, cases_run=1,
                              failing=(FailingCase(CASE, {"task": CASE}, FAILED_WHY),), retest=True)
    draft = NS(version_number=2)
    return run, jobs._propose_payload({"run_id": RUN, "window": WINDOW, "seq": 1}, evidence, draft, run.id, poll)


def test_a_finished_test_raises_the_card_with_its_evidence_test_and_diff(db_session, home, queued):  # noqa: F811
    run, payload = _look(db_session, home, "done", entries=[an_entry(CASE, True, False)])

    raised = jobs.settle_draft_test(db_session, home.ws, payload)

    assert raised.pending == 1
    (row,) = _rows(db_session, home, LEDGER)
    assert (row["kind"], row["rx_id"], row["target_slug"]) == ("prompt_change", f"rx-{RUN}-p001", SLUG)
    assert (row["prior_value"], row["proposed_value"]) == ({"version": 1}, {"version": 2})
    (grant,) = _rows(db_session, home, GRANT_ROWS)
    assert f"Version 1 of {home.prompt.display_name} failed 1 of 1 cases on {ROUTE_LABEL}." in grant["question_md"]
    assert "version 2 passed 1 and failed 0; version 1 passed 0 and failed 1" in grant["question_md"]
    assert f"run={run.id}" in grant["question_md"] and f"- {filled()}" in grant["question_md"]


def test_a_test_that_failed_raises_no_card(db_session, home, queued):  # noqa: F811
    _, payload = _look(db_session, home, "failed")

    assert jobs.settle_draft_test(db_session, home.ws, payload) is None
    assert _rows(db_session, home, LEDGER) == [] and queued == []


def test_a_test_still_running_is_looked_at_again_until_the_last_look(db_session, home, queued):  # noqa: F811
    from services.prompt_route_jobs import VERDICT_POLLS

    run, payload = _look(db_session, home, "running")

    assert jobs.settle_draft_test(db_session, home.ws, payload) is None
    (again,) = queued
    assert (again.kind, again.key, again.payload["poll"]) == (jobs.PROPOSE_KIND, f"{run.id}:2", 2)

    assert jobs.settle_draft_test(db_session, home.ws, {**payload, "poll": VERDICT_POLLS}) is None
    assert len(queued) == 1 and _rows(db_session, home, LEDGER) == []
