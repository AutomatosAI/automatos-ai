"""Tests covering PRD-325 Wave 2 CodeRabbit review fixes (PR #2230)."""

from __future__ import annotations

import math
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from core.models.core import LLMUsage
from core.models.sandbox_sessions import SandboxSession
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun
from core.models.workspaces import Workspace
from services.llm_usage import work_cost as wc
from services.pdlc import risk as risk_mod
from services.pdlc.base_ref_files import BaseRefError, InMemoryBaseRefProvider
from services.pdlc.scorecard import _select_ac_results
from services.pdlc.scorecard_checks import _find_matching_review_run
from services.pdlc.scorecard_telemetry import aggregate_run_llm_usage, aggregate_sandbox_usage
from services.pdlc.test_integrity import VERDICT_ERROR, VERDICT_ESCALATE
from services.workflow_engine.checks import github as gh_mod

BASE_SHA = "a" * 40
HEAD_SHA = "b" * 40
OLD_SHA = "c" * 40


def test_work_cost_resolves_workflow_run_references(db_session):
    ws = Workspace(id=uuid4(), name="WC WF", slug=f"wc-wf-{uuid4().hex[:8]}")
    db_session.add(ws)
    db_session.flush()
    defn = WorkflowDefinition(workspace_id=ws.id, name="take-ticket-to-merge", title="Take", latest_version=1)
    db_session.add(defn)
    db_session.flush()

    now = datetime.now(timezone.utc)
    r_ok = WorkflowRun(
        id=uuid4(), workspace_id=ws.id, definition_id=defn.id, version=1,
        title="OK", about="ok", state="finished", outcome="done",
        started_at=now - timedelta(minutes=5), ended_at=now, facts={}, agents={}, record={},
    )
    r_fail = WorkflowRun(
        id=uuid4(), workspace_id=ws.id, definition_id=defn.id, version=1,
        title="Fail", about="fail", state="failed", outcome="failed",
        started_at=now - timedelta(minutes=5), ended_at=now, facts={}, agents={}, record={},
    )
    db_session.add_all([r_ok, r_fail])
    db_session.add_all([
        LLMUsage(
            workspace_id=ws.id, model_id="m1", provider="p1", tier="direct",
            execution_id=f"workflow_run:{r_ok.id}", request_type="mission",
            input_tokens=100, output_tokens=50, total_tokens=150, input_cost=0.1, output_cost=0.05, total_cost=0.15,
        ),
        LLMUsage(
            workspace_id=ws.id, model_id="m1", provider="p1", tier="direct",
            execution_id=f"workflow_run:{r_fail.id}", request_type="mission",
            input_tokens=100, output_tokens=50, total_tokens=150, input_cost=0.2, output_cost=0.05, total_cost=0.25,
        ),
    ])
    db_session.flush()

    since = (now - timedelta(hours=1)).replace(tzinfo=None)
    summary = wc.work_cost(db_session, ws.id, since)
    assert summary.missions.finished == 1
    assert summary.failed_cost_usd == pytest.approx(0.25)
    assert summary.missions.ended_cost_usd == pytest.approx(0.40)


def test_aggregate_llm_usage_sums_both_workflow_run_and_mission_refs(db_session):
    ws = Workspace(id=uuid4(), name="Both Refs", slug=f"both-{uuid4().hex[:8]}")
    db_session.add(ws)
    db_session.flush()
    run_id, mission_id = uuid4(), uuid4()
    db_session.add_all([
        LLMUsage(
            workspace_id=ws.id, model_id="m1", provider="p1", tier="direct",
            execution_id=f"mission:{mission_id}", input_tokens=100, output_tokens=20,
            total_tokens=120, input_cost=0.01, output_cost=0.01, total_cost=0.02,
        ),
        LLMUsage(
            workspace_id=ws.id, model_id="m2", provider="p2", tier="direct",
            execution_id=f"workflow_run:{run_id}", input_tokens=200, output_tokens=40,
            total_tokens=240, input_cost=0.03, output_cost=0.02, total_cost=0.05,
        ),
    ])
    db_session.flush()

    agg = aggregate_run_llm_usage(db_session, ws.id, run_id, mission_id=mission_id)
    assert agg["present"] is True
    assert agg["row_count"] == 2
    assert agg["prompt_tokens"] == 300
    assert agg["completion_tokens"] == 60
    assert agg["cost_usd"] == pytest.approx(0.07)


@pytest.mark.parametrize("bad_rate", [-0.1, float("nan"), float("inf")])
def test_sandbox_usage_rejects_negative_and_non_finite_rates(db_session, bad_rate: float):
    ws = Workspace(id=uuid4(), name="Bad Rate", slug=f"bad-{uuid4().hex[:8]}")
    db_session.add(ws)
    db_session.flush()
    run_id = uuid4()
    now = datetime.now(timezone.utc)
    db_session.add(SandboxSession(
        workspace_id=ws.id, task_id="t1", driver="local", image_ref="py:3.12",
        workflow_run_id=run_id, created_at=now - timedelta(seconds=60), destroyed_at=now,
        expires_at=now + timedelta(hours=1), status="destroyed",
    ))
    db_session.flush()

    res = aggregate_sandbox_usage(db_session, ws.id, run_id, rate_usd_per_hour=bad_rate)
    assert res["cost_usd"] is None
    assert "invalid_sandbox_rate" in res["gaps"]
    assert not (res["rate_usd_per_hour"] is not None and not math.isfinite(res["rate_usd_per_hour"]))


def test_select_ac_results_binds_to_paired_commit_step():
    from types import SimpleNamespace

    # Earlier round passed on OLD_SHA, newer head HEAD_SHA has no AC results -> must return []!
    run_stale = SimpleNamespace(record={
        "steps": {
            "head-v1": {"state": "done", "answer": {"commit": OLD_SHA}},
            "verify-r1": {"state": "done", "answer": {"ac_results": [{"ac_id": "AC-01", "status": "passed"}]}},
            "head-v2": {"state": "done", "answer": {"commit": HEAD_SHA}},
        }
    })
    assert _select_ac_results(run_stale, HEAD_SHA) == []

    # Round paired with HEAD_SHA matches and returns its AC results!
    run_match = SimpleNamespace(record={
        "steps": {
            "head-v1": {"state": "done", "answer": {"commit": OLD_SHA}},
            "verify-r1": {"state": "done", "answer": {"ac_results": [{"ac_id": "AC-01", "status": "failed"}]}},
            "head-v2": {"state": "done", "answer": {"commit": HEAD_SHA}},
            "verify-r2": {"state": "done", "answer": {"ac_results": [{"ac_id": "AC-01", "status": "passed"}]}},
        }
    })
    assert _select_ac_results(run_match, HEAD_SHA) == [{"ac_id": "AC-01", "status": "passed"}]


def test_find_matching_review_run_filters_in_sql_beyond_20_newer_runs(db_session):
    ws = Workspace(id=uuid4(), name="Busy WS", slug=f"busy-{uuid4().hex[:8]}")
    db_session.add(ws)
    db_session.flush()
    defn = WorkflowDefinition(workspace_id=ws.id, name="review-pull-request", title="Review", latest_version=1)
    db_session.add(defn)
    db_session.flush()

    now = datetime.now(timezone.utc)
    target = WorkflowRun(
        id=uuid4(), workspace_id=ws.id, definition_id=defn.id, version=1,
        title="Target", about="t", state="running",
        started_at=now - timedelta(minutes=60), facts={"repo": "acme/billing", "pull": 9, "commit": HEAD_SHA},
        agents={}, record={},
    )
    db_session.add(target)
    for i in range(25):
        db_session.add(WorkflowRun(
            id=uuid4(), workspace_id=ws.id, definition_id=defn.id, version=1,
            title=f"Noise {i}", about="n", state="running",
            started_at=now - timedelta(minutes=i), facts={"repo": "acme/other", "pull": i + 1, "commit": OLD_SHA},
            agents={}, record={},
        ))
    db_session.flush()

    found = _find_matching_review_run(db_session, ws.id, "acme/billing", 9, HEAD_SHA)
    assert found is not None and found.id == target.id


@pytest.mark.asyncio
async def test_live_evaluate_pr_risk_base_transport_error_fails_closed(monkeypatch):
    monkeypatch.setattr(risk_mod, "_load_app_risk_context", lambda _ws, _ref: ((), 10, "pytest -q"))

    @asynccontextmanager
    async def _fake_reading(_ws):
        async def _ask(action, _params):
            if action == "GITHUB_GET_A_PULL_REQUEST":
                return {"head": {"sha": HEAD_SHA}, "base": {"sha": BASE_SHA}}
            return {"files": [{"filename": "README.md", "status": "modified", "patch": "+hi", "changes": 1}]}
        yield _ask

    async def _raise_transport(*_args, **_kwargs):
        raise BaseRefError("502 Bad Gateway")

    monkeypatch.setattr(gh_mod, "reading", _fake_reading)
    monkeypatch.setattr("services.pdlc.base_ref_files.fetch_github_base_files", _raise_transport)

    out = await risk_mod.evaluate_pr_risk(uuid4(), app_ref="billing", repo="acme/billing", pull_number=3, commit=HEAD_SHA)
    assert out["tier"] == risk_mod.TIER_SENSITIVE
    assert out["test_integrity"]["verdict"] == VERDICT_ERROR
    assert "base_config_unreadable" in out["test_integrity"]["finding_codes"]


@pytest.mark.asyncio
async def test_live_evaluate_pr_risk_fetches_base_and_head_py_test_ast(monkeypatch):
    monkeypatch.setattr(risk_mod, "_load_app_risk_context", lambda _ws, _ref: ((), 10, "pytest -q"))
    base_py = "def test_calc():\n    assert total == 250\n"
    head_py = "def test_calc():\n    if False:\n        assert total == 250\n"

    @asynccontextmanager
    async def _fake_reading(_ws):
        async def _ask(action, _params):
            if action == "GITHUB_GET_A_PULL_REQUEST":
                return {"head": {"sha": HEAD_SHA}, "base": {"sha": BASE_SHA}}
            return {"files": [{"filename": "tests/test_calc.py", "status": "modified", "patch": "", "changes": 2}]}
        yield _ask

    async def _fake_fetch(_ws, _owner, _name, ref, _paths, raise_on_error=False):
        _ = raise_on_error
        if ref == BASE_SHA:
            return InMemoryBaseRefProvider({".automatos/app.yaml": 'version: 1\ncheck: "pytest -q"\n', "tests/test_calc.py": base_py}, base_ref=BASE_SHA)
        return InMemoryBaseRefProvider({"tests/test_calc.py": head_py}, base_ref=HEAD_SHA)

    monkeypatch.setattr(gh_mod, "reading", _fake_reading)
    monkeypatch.setattr("services.pdlc.base_ref_files.fetch_github_base_files", _fake_fetch)

    out = await risk_mod.evaluate_pr_risk(uuid4(), app_ref="billing", repo="acme/billing", pull_number=4, commit=HEAD_SHA)
    assert out["tier"] == risk_mod.TIER_SENSITIVE
    assert out["test_integrity"]["verdict"] == VERDICT_ESCALATE
    assert "assertion_weakened" in out["test_integrity"]["finding_codes"]
