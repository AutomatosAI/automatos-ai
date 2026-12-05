"""PRD-293 US-106 — a saved orchestrator heartbeat applies within a minute, from the saved block.

Each workspace's ``settings.orchestrator.heartbeat`` decides one ``orch_hb_<workspace id>`` job
(``services/heartbeats/orchestrator_schedule.py``). Proven here, DB-free:

* **the reconcile pass** adds a job for a block switched on, adds again a job whose block changed,
  removes the job of a block switched off and of a workspace that is gone, changes nothing on a
  second pass, and does nothing in a process that runs no scheduler;
* **the fire** reads the block as saved at that moment and hands it to the bridge's job, and runs
  nothing for a block switched off since;
* **the save route** (``PUT /api/workspaces/current/orchestrator``) schedules in the process that
  runs the scheduler, never fails the save when scheduling fails or no scheduler runs, and accepts
  a ``notification_channel`` without checking it; the defaults carry none.
"""
from __future__ import annotations

import asyncio
import os
import uuid
from types import SimpleNamespace

import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import api.workspaces as workspaces_api  # noqa: E402
import core.auth.workspace_permission as permission_mod  # noqa: E402
import services.heartbeat_service as hbs  # noqa: E402
from core.auth.dependencies import RequestContext, UserContext  # noqa: E402
from core.auth.hybrid import get_request_context_hybrid  # noqa: E402
from core.database.database import get_db  # noqa: E402
from services.heartbeat_service import HeartbeatService  # noqa: E402
from services.heartbeats import orchestrator_schedule as schedule_mod  # noqa: E402

WS_A, WS_B, WS_C, WS_GONE = (str(uuid.uuid4()) for _ in range(4))
ON_30 = {"enabled": True, "interval_minutes": 30, "checklist": "- Check agents"}


class _Scheduler:
    """The slice of APScheduler the schedule touches: jobs by id, what was added and removed."""

    def __init__(self, jobs=(), running=True):
        self.running = running
        self.jobs = {job_id: SimpleNamespace(id=job_id, func=None, kwargs={}) for job_id in jobs}
        self.added, self.removed = [], []

    def get_jobs(self):
        return list(self.jobs.values())

    def get_job(self, job_id):
        return self.jobs.get(job_id)

    def add_job(self, func, trigger=None, id=None, **kwargs):  # noqa: A002 — APScheduler's name
        self.jobs[id] = SimpleNamespace(id=id, func=func, trigger=trigger, kwargs=kwargs)
        self.added.append(id)

    def remove_job(self, job_id):
        self.jobs.pop(job_id)
        self.removed.append(job_id)


class _WorkspaceDB:
    """Answers ``db.query(Workspace.id, <the heartbeat block>).all()`` and keeps the columns asked for."""

    def __init__(self, blocks):
        self._rows = [SimpleNamespace(id=ws_id, heartbeat=hb) for ws_id, hb in blocks.items()]
        self.columns = ()

    def query(self, *columns):
        self.columns = columns
        return SimpleNamespace(all=lambda: list(self._rows))


def _service(scheduler):
    service = HeartbeatService()
    service._scheduler = scheduler
    return service


def _job(workspace_id):
    return f"orch_hb_{workspace_id}"


# ── The reconcile pass ──────────────────────────────────────────────────────

def test_the_pass_adds_changes_and_removes_jobs_from_the_saved_blocks():
    scheduler = _Scheduler(jobs=(_job(WS_B), _job(WS_C), _job(WS_GONE), "agent_hb_7"))
    service = _service(scheduler)
    service.orchestrator_schedule._signatures[WS_B] = service.heartbeat_signature(WS_B, {**ON_30, "interval_minutes": 15})
    db = _WorkspaceDB({
        WS_A: ON_30,                                   # switched on elsewhere: no job yet
        WS_B: ON_30,                                   # 15m -> 30m
        WS_C: {**ON_30, "enabled": False},             # switched off elsewhere
    })

    counts = service.reconcile_orchestrator_heartbeats(db)

    assert counts == {"added": 1, "removed": 2, "changed": 1}  # WS_C switched off, WS_GONE deleted
    assert set(scheduler.jobs) == {_job(WS_A), _job(WS_B), "agent_hb_7"}
    assert scheduler.removed.count(_job(WS_C)) == 1 and _job(WS_GONE) in scheduler.removed
    assert str(scheduler.jobs[_job(WS_B)].trigger) == str(service._interval_to_cron_trigger(30))
    assert service.reconcile_orchestrator_heartbeats(db) == {"added": 0, "removed": 0, "changed": 0}


def test_a_changed_checklist_is_picked_up_and_the_job_carries_only_its_workspace():
    scheduler = _Scheduler()
    service = _service(scheduler)
    service.reconcile_orchestrator_heartbeats(_WorkspaceDB({WS_A: ON_30}))

    counts = service.reconcile_orchestrator_heartbeats(_WorkspaceDB({WS_A: {**ON_30, "checklist": "- New"}}))

    assert counts == {"added": 0, "removed": 0, "changed": 1}
    job = scheduler.jobs[_job(WS_A)]
    assert job.kwargs["args"] == [WS_A]
    assert job.func == service.orchestrator_schedule.fire


def test_the_pass_reads_only_the_heartbeat_block_of_each_workspace():
    from sqlalchemy import select
    from sqlalchemy.dialects import postgresql

    from core.models.workspaces import Workspace

    db = _WorkspaceDB({WS_A: ON_30, WS_B: None})
    scheduler = _Scheduler()
    _service(scheduler).reconcile_orchestrator_heartbeats(db)

    assert scheduler.added == [_job(WS_A)]
    assert len(db.columns) == 2 and all(column is not Workspace.settings for column in db.columns)
    compiled = select(*db.columns).compile(dialect=postgresql.dialect())
    sql = str(compiled)
    assert sql.count(" -> ") == 2 and "workspaces.settings -> " in sql, sql
    assert sorted(compiled.params.values()) == ["heartbeat", "orchestrator"]


@pytest.mark.parametrize("scheduler", [None, _Scheduler(running=False)])
def test_the_pass_does_nothing_where_no_scheduler_runs(scheduler):
    service = _service(scheduler)
    assert service.reconcile_orchestrator_heartbeats(_WorkspaceDB({WS_A: ON_30})) == {
        "added": 0, "removed": 0, "changed": 0}
    if scheduler is not None:
        assert scheduler.added == [] and scheduler.jobs == {}


# ── The fire reads the saved block ──────────────────────────────────────────

def test_the_fire_runs_the_block_as_saved_now(monkeypatch):
    service = _service(_Scheduler())
    saved = {**ON_30, "checklist": "- Saved after the job was added", "active_hours_start": "06:00"}
    handed = []

    def bridge_job(svc):
        async def run(workspace_id, hb_config):
            handed.append((svc, workspace_id, hb_config))
            return {"status": "success"}
        return run

    monkeypatch.setattr(schedule_mod, "read_saved_block", lambda workspace_id: dict(saved))
    monkeypatch.setattr(schedule_mod, "orchestrator_job", bridge_job)

    assert asyncio.run(service.orchestrator_schedule.fire(WS_A)) == {"status": "success"}
    assert handed == [(service, WS_A, saved)]


@pytest.mark.parametrize("saved", [None, {}, {**ON_30, "enabled": False}])
def test_the_fire_runs_nothing_once_the_heartbeat_is_off(monkeypatch, saved):
    service = _service(_Scheduler())
    monkeypatch.setattr(schedule_mod, "read_saved_block", lambda workspace_id: saved)
    monkeypatch.setattr(schedule_mod, "orchestrator_job", lambda svc: pytest.fail("nothing may run"))

    assert asyncio.run(service.orchestrator_schedule.fire(WS_A)) == {"status": "skipped", "reason": "heartbeat_off"}


# ── The save route ──────────────────────────────────────────────────────────

class _Query:
    def __init__(self, db):
        self._db = db

    def get(self, ident):
        return self._db.workspace if str(ident) == self._db.workspace.id else None


class _SaveDB:
    """Answers ``db.query(Workspace).get(id)`` and counts commits."""

    def __init__(self, settings):
        self.workspace = SimpleNamespace(id=WS_A, settings=settings)
        self.commits = 0

    def query(self, _model):
        return _Query(self)

    def commit(self):
        self.commits += 1


@pytest.fixture
def save(monkeypatch):
    """PUT the orchestrator settings as an owner of WS_A, with the Auto agent faked."""
    auto = SimpleNamespace(id=1, model_config={}, configuration={}, custom_persona_prompt=None,
                           use_custom_persona=False)
    monkeypatch.setattr(workspaces_api, "_get_or_seed_auto_agent", lambda db, workspace_id: auto)
    monkeypatch.setattr(permission_mod, "resolve_workspace_role", lambda db, ctx: "owner")
    monkeypatch.setattr("sqlalchemy.orm.attributes.flag_modified", lambda instance, key: None)

    def _put(db, payload):
        app = FastAPI()
        app.include_router(workspaces_api.router)
        app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
            workspace_id=uuid.UUID(WS_A),
            user=UserContext(id="owner-1", clerk_user_id="clerk_owner", system_role="user"), auth_type="clerk")
        app.dependency_overrides[get_db] = lambda: db
        return TestClient(app, raise_server_exceptions=False).put("/api/workspaces/current/orchestrator", json=payload)

    return _put


def _with_service(monkeypatch, service):
    monkeypatch.setattr(hbs, "get_heartbeat_service", lambda: service)


def test_the_save_schedules_at_once_where_the_scheduler_runs(save, monkeypatch):
    scheduler = _Scheduler()
    _with_service(monkeypatch, _service(scheduler))

    resp = save(_SaveDB({}), {"heartbeat": ON_30})

    assert resp.status_code == 200, resp.text
    assert scheduler.added == [_job(WS_A)]
    assert scheduler.jobs[_job(WS_A)].kwargs["args"] == [WS_A]

    resp = save(_SaveDB({"orchestrator": {"heartbeat": ON_30}}), {"heartbeat": {"enabled": False}})
    assert resp.status_code == 200, resp.text
    assert _job(WS_A) not in scheduler.jobs


@pytest.mark.parametrize("scheduler", [None, _Scheduler(running=False)])
def test_the_save_stands_where_no_scheduler_runs(save, monkeypatch, scheduler):
    _with_service(monkeypatch, _service(scheduler))
    db = _SaveDB({})

    resp = save(db, {"heartbeat": ON_30})

    assert resp.status_code == 200, resp.text
    assert db.commits == 1
    assert db.workspace.settings["orchestrator"]["heartbeat"] == ON_30


def test_the_save_stands_when_scheduling_fails(save, monkeypatch):
    class _Broken(_Scheduler):
        def add_job(self, *args, **kwargs):
            raise RuntimeError("scheduler refused the job")

    _with_service(monkeypatch, _service(_Broken()))
    db = _SaveDB({})

    resp = save(db, {"heartbeat": ON_30})

    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "saved"
    assert db.commits == 1


def test_a_notification_channel_is_accepted_and_never_checked(save, monkeypatch):
    _with_service(monkeypatch, _service(None))
    stored = {"orchestrator": {"heartbeat": {**ON_30, "notification_channel": "pigeon"}}}

    resp = save(_SaveDB(stored), {"heartbeat": {"notification_channel": "carrier-pigeon", "interval_minutes": 60}})

    assert resp.status_code == 200, resp.text
    assert "notification_channel" not in workspaces_api._ORCHESTRATOR_DEFAULTS["heartbeat"]
    workspaces_api._validate_orchestrator_payload({"heartbeat": {"notification_channel": 7}})
