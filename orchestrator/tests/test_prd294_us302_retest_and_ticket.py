"""PRD-294 US-302: a moved route re-tests the prompt, and a failed re-test files one ticket for a person (§4.6, D14).

On a faked session and queue: the runner's own job (``prompt_test_runner.queue_run``) and its closing of stopped
runs are replaced, so what is asserted is what this story writes. The ticket's row on Postgres, and the queries,
are in ``test_prd294_us302_retest_ticket_realdb.py``.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy.exc import IntegrityError

from core.models.system_prompts import RUN_DONE, RUN_FAILED, RUN_QUEUED, RUN_RUNNING
from core.services import prompt_retest_ticket as ticket
from core.services import prompt_route_check as check
from services import prompt_route_jobs as jobs

OLD = check.route_key("planner", "openai", "gpt-5.5")
NEW = check.route_key("planner", "anthropic", "claude-sonnet-5-5")
WS = str(uuid.uuid4())


def _change(**overrides):
    values = dict(prompt_id=uuid.uuid4(), slug="task-decomposer", display_name="Mission planning",
                  live_version_id=uuid.uuid4(), old=OLD, new=NEW, old_run_id=uuid.uuid4(), old_failed=0)
    return check.RouteChange(**{**values, **overrides})


class _Db:
    """Records what is written; ``flush`` gives a new row its id, or raises ``clash``."""

    def __init__(self, clash=False, run=None):
        self.added, self.commits, self.rollbacks, self.clash, self.run = [], 0, 0, clash, run

    def add(self, obj):
        self.added.append(obj)

    def flush(self):
        if self.clash:
            raise IntegrityError("INSERT", {}, Exception("uq_system_prompt_test_runs_one_active"))
        for obj in self.added:
            obj.id = obj.id or uuid.uuid4()

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def get(self, model, key):
        return self.run


@pytest.fixture
def runner(monkeypatch):
    """The runner's queueing and closing of stopped runs, recorded."""
    calls = NS(queued=[], closed=[])
    monkeypatch.setattr("core.services.prompt_test_runner.queue_run",
                        lambda db, run_id, workspace_id: calls.queued.append((run_id, workspace_id)))
    monkeypatch.setattr("core.services.prompt_run_reads.close_stopped_runs",
                        lambda db, prompt_id=None, now=None: calls.closed.append(prompt_id) or 0)
    monkeypatch.setattr(check, "has_active_run", lambda db, prompt_id: False)
    return calls


# ── the re-test ─────────────────────────────────────────────────────────────

def test_a_moved_route_starts_a_system_run_of_the_live_version_on_the_new_model(runner):
    db, started = _Db(), []
    change = _change()
    run = check.start_retest(db, change, WS, lambda db, run: started.append(run))
    assert db.added == [run] and started == [run] and runner.queued == [(run.id, WS)] and db.commits == 1
    assert run.draft_version_id == run.live_version_id == change.live_version_id
    assert (run.route_service, run.route_provider, run.route_model) == ("planner", "anthropic", "claude-sonnet-5-5")
    assert run.started_by is None and run.state == RUN_QUEUED
    assert runner.closed == [change.prompt_id]                      # a run a restart stopped never blocks it


def test_a_prompt_with_a_run_in_progress_is_skipped_this_time(runner, monkeypatch):
    monkeypatch.setattr(check, "has_active_run", lambda db, prompt_id: True)
    db = _Db()
    assert check.start_retest(db, _change(), WS, lambda db, run: pytest.fail("no run started")) is None
    assert db.added == [] and runner.queued == [] and db.commits == 0


def test_a_run_started_meanwhile_is_refused_by_the_index_and_nothing_is_queued(runner):
    db = _Db(clash=True)
    assert check.start_retest(db, _change(), WS, lambda db, run: pytest.fail("no run started")) is None
    assert db.rollbacks == 1 and runner.queued == [] and db.commits == 0


def test_the_check_re_tests_each_changed_prompt_and_queues_its_first_look(monkeypatch):
    from core.auth import session_audit

    change, looks, started = _change(old_failed=1), [], []
    monkeypatch.setattr(session_audit, "audit_workspace", lambda workspace_id=None: WS)
    monkeypatch.setattr(check, "route_changes", lambda db, ws: (change,))
    monkeypatch.setattr(jobs, "enqueue", lambda db, kind, payload, **options: looks.append((kind, payload, options)))

    def start(db, a_change, ws, on_started):
        run = NS(id=uuid.uuid4())
        on_started(db, run)
        started.append((a_change, ws, run.id))
        return run

    monkeypatch.setattr(check, "start_retest", start)
    assert jobs.run_check(_Db(), jobs.TRIGGER_SETTINGS) == {"changed": 1, "started": 1}
    ((kind, payload, options),), ((_, ws, run_id),) = looks, started
    assert kind == jobs.VERDICT_KIND and ws == WS and options["key"] == f"{run_id}:1"
    assert options["workspace_id"] == WS and payload["old"] == OLD.as_dict() and payload["old_failed"] == 1


def test_an_unchanged_install_starts_no_re_test(monkeypatch):
    from core.auth import session_audit

    monkeypatch.setattr(session_audit, "audit_workspace", lambda workspace_id=None: WS)
    monkeypatch.setattr(check, "route_changes", lambda db, ws: ())
    monkeypatch.setattr(check, "start_retest", lambda *args: pytest.fail("no change, no run"))
    assert jobs.run_check(_Db(), jobs.TRIGGER_DAILY) == {"changed": 0, "started": 0}


def test_a_re_test_that_cannot_start_never_stops_the_others(monkeypatch):
    from core.auth import session_audit

    first, second = _change(slug="task-decomposer"), _change(slug="mission-replanner")
    monkeypatch.setattr(session_audit, "audit_workspace", lambda workspace_id=None: WS)
    monkeypatch.setattr(check, "route_changes", lambda db, ws: (first, second))

    def start(db, change, ws, on_started):
        if change is first:
            raise RuntimeError("database gone")
        return NS(id=uuid.uuid4())

    monkeypatch.setattr(check, "start_retest", start)
    db = _Db()
    assert jobs.run_check(db, jobs.TRIGGER_BOOT) == {"changed": 2, "started": 1} and db.rollbacks == 1


# ── the verdict and the ticket ──────────────────────────────────────────────

def _case(name, passed, why=None, error=None):
    checks = [] if error else [{"check": "must_contain", "text": "tasks", "passed": passed, "why": why}]
    answer = {"answer": "x", "passed": passed, "error": error, "checks": checks}
    return {"case_id": str(uuid.uuid4()), "name": name, "draft": answer, "live": answer, "changed": False}


def _finished(state=RUN_DONE, results=(), error=None):
    failed = sum(1 for entry in results if not entry["draft"]["passed"])
    return NS(id=uuid.uuid4(), state=state, error=error, cases_run=len(results), draft_failed=failed,
              results=list(results), route_service=NEW.service, route_provider=NEW.provider, route_model=NEW.model)


def _payload(change, run, poll=1):
    return jobs.verdict_payload(change, run.id, poll)


@pytest.fixture
def board(monkeypatch, runner):
    """The open tickets by change key; filing adds one."""
    tickets = {}

    def new_ticket(db, workspace_id, key, verdict):
        tickets[key] = verdict
        return len(tickets)

    monkeypatch.setattr(ticket, "open_ticket", lambda db, ws, key: 1 if key in tickets else None)
    monkeypatch.setattr(ticket, "_new_ticket", new_ticket)
    return tickets


class _LockDb(_Db):
    def execute(self, *args, **kwargs):
        return None


def test_a_failed_re_test_files_one_ticket_naming_the_prompt_both_models_and_the_failed_cases(board):
    change = _change()
    run = _finished(results=[_case("Three tasks", True), _case("Ten tasks", False, why="The answer has no list."),
                             _case("Empty brief", False, error="The model did not answer within 120 seconds.")])
    assert jobs.settle_verdict(_LockDb(run=run), _payload(change, run), WS) == 1
    (verdict,) = board.values()
    assert (verdict.slug, verdict.old, verdict.new, verdict.new_failed) == ("task-decomposer", OLD, NEW, 2)
    text = ticket.ticket_text(verdict)
    for words in ("Mission planning", "gpt-5.5 (openai)", "claude-sonnet-5-5 (anthropic)",
                  "- Ten tasks: The answer has no list.", "- Empty brief: The model did not answer",
                  f"/settings/prompts?prompt=task-decomposer&run={run.id}"):
        assert words in text
    assert "Three tasks" not in text and "claude-sonnet-5-5" in ticket.ticket_title(verdict)


def test_a_re_test_that_passes_files_none(board):
    run = _finished(results=[_case("Three tasks", True)])
    assert jobs.settle_verdict(_LockDb(run=run), _payload(_change(), run), WS) is None and board == {}


def test_a_re_test_that_could_not_finish_files_one_saying_why(board):
    run = _finished(state=RUN_FAILED, error="The run stopped before it finished (the server restarted).")
    assert jobs.settle_verdict(_LockDb(run=run), _payload(_change(), run), WS) == 1
    assert "could not finish: The run stopped" in ticket.ticket_text(next(iter(board.values())))


def test_a_second_check_of_the_same_change_files_no_second_ticket(board):
    change = _change()
    first, second = (_finished(results=[_case("Ten tasks", False, why="No list.")]) for _ in range(2))
    assert jobs.settle_verdict(_LockDb(run=first), _payload(change, first), WS) == 1
    assert jobs.settle_verdict(_LockDb(run=second), _payload(change, second), WS) is None
    assert len(board) == 1


def test_another_change_of_the_same_prompt_is_its_own_ticket(board):
    run = _finished(results=[_case("Ten tasks", False, why="No list.")])
    jobs.settle_verdict(_LockDb(run=run), _payload(_change(), run), WS)
    later = _change(old=NEW, new=check.route_key("planner", "openai", "gpt-6"))
    rerun = _finished(results=[_case("Ten tasks", False, why="No list.")])
    rerun.route_provider, rerun.route_model = "openai", "gpt-6"
    assert jobs.settle_verdict(_LockDb(run=rerun), _payload(later, rerun), WS) == 2


def test_the_ticket_rule_counts_failures_against_the_old_model():
    assert not ticket.needs_ticket(RUN_DONE, 0, 0)
    assert ticket.needs_ticket(RUN_DONE, 1, 3) and ticket.needs_ticket(RUN_DONE, 2, 1)
    assert ticket.needs_ticket(RUN_FAILED, 0, 0)
    assert ticket.change_key("a", OLD, NEW) == ticket.change_key("a", OLD, NEW) != ticket.change_key("a", NEW, OLD)
    assert len(ticket.change_key("task-decomposer", OLD, NEW)) <= 255


@pytest.mark.parametrize("state", [RUN_QUEUED, RUN_RUNNING])
def test_a_re_test_still_running_is_looked_at_again_later(board, monkeypatch, state):
    looks = []
    monkeypatch.setattr(jobs, "enqueue", lambda db, kind, payload, **options: looks.append((kind, payload, options)))
    run, change = _finished(state=state), _change()
    db = _LockDb(run=run)
    assert jobs.settle_verdict(db, _payload(change, run), WS) is None and board == {}
    ((kind, payload, options),) = looks
    assert kind == jobs.VERDICT_KIND and payload["poll"] == 2 and options["key"] == f"{run.id}:2"
    assert db.commits == 1


def test_on_its_last_look_a_stopped_re_test_is_closed_first_and_never_looked_at_again(board, runner, monkeypatch):
    monkeypatch.setattr(jobs, "enqueue", lambda *args, **kwargs: pytest.fail("no further look"))
    run, change = _finished(state=RUN_RUNNING), _change()
    assert jobs.settle_verdict(_LockDb(run=run), _payload(change, run, poll=jobs.VERDICT_POLLS), WS) is None
    assert runner.closed == [change.prompt_id] and board == {}
