"""The workflow run routes answer for the caller's own workspace.

``/api/workflows`` serves no run stream: ``GET /executions/{id}/stream``,
``GET /executions/{id}/stream/aisdk`` and ``POST /stream`` are not in its route table.

The execution routes (``GET /executions/``, ``GET /executions/{id}``,
``POST /executions/{id}/cancel``) and ``DELETE /cleanup/old`` read the caller's
request context and touch only the caller's workspace's runs and workflows: a run
of another workspace is not found. ``POST /{id}/execute-advanced`` runs a named
agent only when it may serve the caller's workspace, and with none named picks the
workspace's own first active agent; an install whose workspace worker cannot run
workflows refuses, and records no run. ``GET /stats/dashboard`` counts only the
caller's workspace's workflows and agents, and ``GET /templates/recommended`` is
built from them alone. A new workflow's name and a duplicate's name are checked
against the caller's workspace's names, and a new workflow's named agents are the
workspace's own agents or the platform's system agents.

The route-table tests are database-free. The others run on Postgres
(``db_session``, rolled back after each test), because their subject is which rows
each query keeps, which only a real database answers.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from fastapi import HTTPException
from sqlalchemy import text

from api import workflows
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid

MANIFEST = Path(__file__).resolve().parent.parent / "reports" / "route-manifest.json"

STREAM_ROUTES = (
    ("GET", "/api/workflows/executions/{execution_id}/stream"),
    ("GET", "/api/workflows/executions/{execution_id}/stream/aisdk"),
    ("POST", "/api/workflows/stream"),
)

ROUTES_READING_THE_CALLER = (
    ("GET", "/api/workflows/executions/"),
    ("GET", "/api/workflows/executions/{execution_id}"),
    ("POST", "/api/workflows/executions/{execution_id}/cancel"),
    ("DELETE", "/api/workflows/cleanup/old"),
    ("GET", "/api/workflows/templates/recommended"),
)


def _served():
    return {(method, route.path) for route in workflows.router.routes
            for method in (getattr(route, "methods", None) or set())}


def _route(method, path):
    return next(r for r in workflows.router.routes
                if getattr(r, "path", None) == path and method in (getattr(r, "methods", None) or set()))


# ── the route table (database-free) ─────────────────────────────────────────

@pytest.mark.parametrize("method,path", STREAM_ROUTES)
def test_the_run_streams_are_not_served(method, path):
    assert (method, path) not in _served()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert {"method": method, "path": path} not in manifest["routes"]
    assert manifest["route_count"] == len(manifest["routes"])


@pytest.mark.parametrize("method,path", ROUTES_READING_THE_CALLER)
def test_the_route_declares_the_callers_context(method, path):
    route = _route(method, path)
    assert get_request_context_hybrid in [d.call for d in route.dependant.dependencies]


# ── Postgres fixtures ───────────────────────────────────────────────────────

def _ctx(workspace_id: UUID) -> RequestContext:
    return RequestContext(workspace_id=workspace_id, auth_type="clerk",
                          user=UserContext(id="u-owner", role="member", system_role="user",
                                           clerk_user_id="clerk-u-owner"))


def _agent(db, workspace_id, name, status="active"):
    return db.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status, configuration) "
                           "VALUES (:n, 'custom', CAST(:w AS uuid), :s, CAST(:c AS json)) RETURNING id"),
                      {"n": name, "w": str(workspace_id), "s": status, "c": "{}"}).scalar()


def _workflow(db, workspace_id, name, status="active", category="General", age_days=0):
    row = workflows.Workflow(name=name, workspace_id=workspace_id, status=status,
                             workflow_definition={"category": category},
                             created_at=datetime.utcnow() - timedelta(days=age_days))
    db.add(row)
    db.flush()
    return row.id


def _run(db, workflow_id, workspace_id, status="running", output_data=None):
    row = workflows.WorkflowExecution(workflow_id=workflow_id, workspace_id=workspace_id, status=status,
                                      output_data=output_data, started_at=datetime.now())
    db.add(row)
    db.flush()
    return row.id


@pytest.fixture
def shops(db_session, seed_workspace):
    """Two workspaces, each with one workflow and one running run of it."""
    db = db_session
    ours, theirs = UUID(seed_workspace()), UUID(seed_workspace())
    our_workflow = _workflow(db, ours, "Weekly stock check")
    their_workflow = _workflow(db, theirs, "Rival stock check")
    return NS(db=db, ours=ours, theirs=theirs, our_workflow=our_workflow, their_workflow=their_workflow,
              our_run=_run(db, our_workflow, ours, output_data={"note": "kept"}),
              their_run=_run(db, their_workflow, theirs))


# ── the execution routes ────────────────────────────────────────────────────

def test_the_run_list_holds_only_the_callers_runs(shops):
    listed = workflows.list_executions(skip=0, limit=50, workflow_id=None, status=None,
                                       ctx=_ctx(shops.ours), db=shops.db)
    assert [item["id"] for item in listed["items"]] == [shops.our_run]
    assert listed["total"] == 1


def test_a_run_of_the_callers_workspace_is_found(shops):
    found = workflows.get_execution_status(execution_id=shops.our_run, ctx=_ctx(shops.ours), db=shops.db)
    assert (found["id"], found["workflow_id"]) == (shops.our_run, shops.our_workflow)


def test_a_run_of_another_workspace_is_not_found(shops):
    with pytest.raises(HTTPException) as refused:
        workflows.get_execution_status(execution_id=shops.their_run, ctx=_ctx(shops.ours), db=shops.db)
    assert (refused.value.status_code, refused.value.detail) == (404, "Execution not found")


def test_cancelling_another_workspaces_run_is_not_found_and_changes_nothing(shops):
    with pytest.raises(HTTPException) as refused:
        workflows.cancel_execution(execution_id=shops.their_run, ctx=_ctx(shops.ours), db=shops.db)
    assert refused.value.status_code == 404
    status = shops.db.execute(text("SELECT status FROM workflow_executions WHERE id = :i"),
                              {"i": shops.their_run}).scalar()
    assert status == "running"


def test_the_caller_cancels_its_own_run_and_keeps_its_output(shops):
    answer = workflows.cancel_execution(execution_id=shops.our_run, ctx=_ctx(shops.ours), db=shops.db)
    assert answer["status"] == "cancelled"
    output = shops.db.execute(text("SELECT output_data FROM workflow_executions WHERE id = :i"),
                              {"i": shops.our_run}).scalar()
    assert output["note"] == "kept"
    assert output["cancellation"]["reason"] == "User requested cancellation"


def test_the_cleanup_deletes_only_the_callers_old_workflows(shops):
    our_old = _workflow(shops.db, shops.ours, "Last year's stock check", age_days=60)
    their_old = _workflow(shops.db, shops.theirs, "Rival's old stock check", age_days=60)

    answer = workflows.cleanup_old_workflows(days=30, ctx=_ctx(shops.ours), db=shops.db)

    assert answer["workflow_ids"] == [our_old]
    left = {row[0] for row in shops.db.execute(text("SELECT id FROM workflows WHERE id IN (:a, :b)"),
                                               {"a": our_old, "b": their_old})}
    assert left == {their_old}


# ── execute-advanced ────────────────────────────────────────────────────────

def _execute(shops, monkeypatch, body):
    launched = []

    def record(coro, **kwargs):
        coro.close()
        launched.append(kwargs)

    monkeypatch.setattr(workflows, "get_task_runner", lambda: NS(backend_name="local"))
    monkeypatch.setattr(workflows, "launch_guarded", record)
    answer = asyncio.run(workflows.execute_workflow_advanced(
        workflow_id=shops.our_workflow, execution_data=body, background_tasks=None,
        ctx=_ctx(shops.ours), db=shops.db))
    return answer, launched


def test_an_agent_of_another_workspace_is_not_found(shops, monkeypatch):
    their_agent = _agent(shops.db, shops.theirs, "Rival Stock Clerk")

    with pytest.raises(HTTPException) as refused:
        _execute(shops, monkeypatch, {"agent_id": their_agent})

    assert (refused.value.status_code, refused.value.detail) == (404, "Agent not found")
    runs = shops.db.execute(text("SELECT count(*) FROM workflow_executions WHERE workflow_id = :w"),
                            {"w": shops.our_workflow}).scalar()
    assert runs == 1  # only the fixture's run


def test_with_no_agent_named_the_callers_own_active_agent_runs(shops, monkeypatch):
    _agent(shops.db, shops.theirs, "Rival Stock Clerk")
    _agent(shops.db, shops.ours, "Resting Stock Clerk", status="inactive")
    our_agent = _agent(shops.db, shops.ours, "Stock Clerk")

    answer, launched = _execute(shops, monkeypatch, {})

    assert answer["agent_id"] == our_agent
    assert len(launched) == 1
    stored = shops.db.execute(text("SELECT agent_id, workspace_id FROM workflow_executions WHERE id = :i"),
                              {"i": answer["execution_id"]}).one()
    assert (stored[0], str(stored[1])) == (our_agent, str(shops.ours))


def test_an_install_that_cannot_run_workflows_says_so_and_leaves_no_run(shops, monkeypatch):
    _agent(shops.db, shops.ours, "Stock Clerk")
    monkeypatch.setattr(workflows, "get_task_runner", lambda: NS(backend_name="queued"))

    with pytest.raises(HTTPException) as refused:
        asyncio.run(workflows.execute_workflow_advanced(
            workflow_id=shops.our_workflow, execution_data={}, background_tasks=None,
            ctx=_ctx(shops.ours), db=shops.db))

    assert (refused.value.status_code, refused.value.detail) == (
        501, "This install cannot run workflows. Start a Mission instead.")
    runs = shops.db.execute(text("SELECT count(*) FROM workflow_executions WHERE workflow_id = :w"),
                            {"w": shops.our_workflow}).scalar()
    assert runs == 1  # only the fixture's run


# ── the dashboard ───────────────────────────────────────────────────────────

def test_the_dashboard_counts_only_the_callers_workflows_and_agents(shops):
    _workflow(shops.db, shops.theirs, "Rival draft", status="draft", category="Rival")
    _workflow(shops.db, shops.theirs, "Rival archive", status="archived", category="Rival")
    for name in ("Rival One", "Rival Two", "Rival Three"):
        _agent(shops.db, shops.theirs, name)
    _agent(shops.db, shops.ours, "Stock Clerk")
    _agent(shops.db, shops.ours, "Resting Stock Clerk", status="inactive")

    stats = workflows.get_workflow_dashboard_stats(ctx=_ctx(shops.ours), db=shops.db)

    overview = stats["overview"]
    assert (overview["total_workflows"], overview["active_workflows"]) == (1, 1)
    assert (overview["draft_workflows"], overview["archived_workflows"]) == (0, 0)
    assert [(t["type"], t["count"]) for t in stats["workflow_types"]] == [("General", 1)]
    assert stats["performance"]["agent_utilization"] == 50.0


# ── the recommended templates ───────────────────────────────────────────────

def test_the_recommended_templates_read_only_the_callers_workflows(shops):
    for name in ("Rival intake", "Rival returns"):
        _workflow(shops.db, shops.theirs, name, category="Rival")

    answer = workflows.get_recommended_workflow_templates(ctx=_ctx(shops.ours), db=shops.db)

    insights = answer["usage_insights"]
    assert (insights["total_workflows"], insights["most_popular_category"]) == (1, "General")
    assert answer["recommended_templates"] == []


# ── creating and duplicating workflows ──────────────────────────────────────

def _create(shops, body):
    return workflows.create_workflow(ctx=_ctx(shops.ours), workflow_data=body, db=shops.db)


def test_a_new_workflow_may_take_a_name_only_another_workspace_uses(shops):
    created = _create(shops, {"name": "Rival stock check"})
    assert created["name"] == "Rival stock check"


def test_a_new_workflow_may_not_take_a_name_its_own_workspace_uses(shops):
    with pytest.raises(HTTPException) as refused:
        _create(shops, {"name": "Weekly stock check"})
    assert refused.value.status_code == 400


def test_a_named_agent_of_another_workspace_is_not_attached(shops):
    their_agent = _agent(shops.db, shops.theirs, "Rival Stock Clerk")
    our_agent = _agent(shops.db, shops.ours, "Stock Clerk")
    system_agent = shops.db.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, is_system_agent, configuration) "
        "VALUES ('Harbour Ledger Helper', 'system', NULL, 'active', TRUE, CAST('{}' AS json)) RETURNING id")).scalar()

    created = _create(shops, {"name": "Nightly till report",
                              "agents": ["Rival Stock Clerk", "Stock Clerk", {"name": "Harbour Ledger Helper"}]})

    attached = {row[0] for row in shops.db.execute(
        text("SELECT agent_id FROM workflow_agents WHERE workflow_id = :w"), {"w": created["id"]})}
    assert their_agent not in attached
    assert attached == {our_agent, system_agent}


def test_a_duplicate_takes_the_first_copy_name_its_own_workspace_does_not_use(shops):
    _workflow(shops.db, shops.theirs, "Weekly stock check (Copy)")

    duplicate = workflows.duplicate_workflow(workflow_id=shops.our_workflow, duplicate_data=None,
                                             ctx=_ctx(shops.ours), db=shops.db)

    assert duplicate["name"] == "Weekly stock check (Copy)"
