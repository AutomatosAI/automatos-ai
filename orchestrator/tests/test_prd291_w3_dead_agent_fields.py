"""PRD-291 Wave 3 (US-303, US-304; D21, D22): a route nothing calls and the agent fields nothing acts on are gone.

* ``GET /api/agents/{agent_id}/logs`` is not served: the router declares no such route, a request for it gets
  FastAPI's own 404 (no route matched, not the route's "Agent not found"), and the committed route manifest
  does not list it.
* ``priority_level``, ``max_concurrent_tasks`` and ``auto_start`` are in no answer: not in ``AgentResponse``
  (the list) or ``AgentDetailResponse`` (one agent), not in what the answer builder returns for an agent object
  that still carries them, not in ``GET /api/agents/{id}/status`` or ``GET /api/system/agent/{id}/status``,
  not in the agent templates or the creation-wizard config.
* The list takes no ``priority_level`` filter: a request without it and a request that still sends
  ``?priority_level=high`` (which answered 500 before, the model mapping no such column) are both answered
  200. FastAPI ignores a query parameter a route does not declare; it does not refuse it.
* The performance answer carries every measured number and none of the three fixed placeholders.
* The heartbeat config: the GET answers no ``channel_id`` even when the stored block holds one; a PUT that
  still sends one is accepted (the payload ignores an undeclared field) and stores the settings it sent
  without it, and the agent's other configuration is kept.
* The registry's availability arithmetic gives the numbers it gave before: a full load of 5 tasks for every
  agent, whatever attribute an agent object carries.
* The seeds and the agents module pass none of the three.

No database: the routes are called with doubles of the session, as the neighbouring suites call them.
"""
from __future__ import annotations

import asyncio
import inspect
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import tests.conftest as _conftest

ORCH = Path(__file__).resolve().parents[1]
GONE = ("priority_level", "max_concurrent_tasks", "auto_start")
PLACEHOLDERS = ("average_memory_usage", "average_cpu_usage", "uptime_percentage")
LOGS_PATH = "/api/agents/{agent_id}/logs"
WS = "22222222-2222-2222-2222-222222222222"
AGENT_ID = 7


def _real(module_path: str):
    """The real app module, over any stub a sibling test left in ``sys.modules``."""
    import importlib

    _conftest._restore_real_app_modules()
    return importlib.import_module(module_path)


def _ctx() -> NS:
    return NS(workspace_id=WS, user=None)


def _db_answering(agent) -> MagicMock:
    """A session whose ``query(...).filter(...).first()`` is ``agent``."""
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = agent
    return db


def _stored_agent(**extra) -> NS:
    """An agent object as an old row could have been read, the three keys included."""
    return NS(id=AGENT_ID, name="Ada", status="active", agent_type="custom", configuration={},
              created_at=datetime(2026, 1, 1), updated_at=datetime(2026, 1, 2),
              priority_level="high", max_concurrent_tasks=2, auto_start=True, **extra)


# --------------------------------------------------------------------------- the old logs route (US-303)


def test_the_logs_route_is_not_declared_and_a_request_for_it_matches_no_route():
    agent_endpoints = _real("api.agent_endpoints")
    declared = {(method, route.path) for route in agent_endpoints.router.routes
                for method in getattr(route, "methods", set())}
    assert ("GET", LOGS_PATH) not in declared
    assert not hasattr(agent_endpoints, "get_agent_logs")

    app = FastAPI()
    app.include_router(agent_endpoints.router)
    answer = TestClient(app).get(f"/api/agents/{AGENT_ID}/logs")

    assert answer.status_code == 404
    assert answer.json() == {"detail": "Not Found"}  # FastAPI's own: no route matched


def test_the_route_manifest_does_not_list_it_and_its_count_is_its_length():
    manifest = json.loads((ORCH / "reports" / "route-manifest.json").read_text(encoding="utf-8"))
    assert {"method": "GET", "path": LOGS_PATH} not in manifest["routes"]
    assert manifest["route_count"] == len(manifest["routes"])


# --------------------------------------------------------------------------- the agents answers (US-304)


@pytest.mark.parametrize("model_path", ["core.models.core.AgentResponse", "api.agent_session_tools.AgentDetailResponse"])
def test_neither_agent_answer_declares_the_three_fields(model_path):
    module_path, name = model_path.rsplit(".", 1)
    model = getattr(_real(module_path), name)
    assert not set(GONE) & set(model.model_fields)


def test_the_answer_builder_leaves_them_out_even_when_the_agent_object_carries_them():
    agents_api = _real("api.agents")
    agent = MagicMock()
    agent.id, agent.name, agent.description = AGENT_ID, "Ada", "desc"
    agent.agent_type, agent.status, agent.configuration = "custom", "active", {}
    agent.priority_level, agent.max_concurrent_tasks, agent.auto_start = "high", 2, True
    agent.tags, agent.created_by, agent.performance_metrics = [], "api", {}
    agent.created_at = agent.updated_at = datetime(2026, 1, 1)
    agent.model_config, agent.skills, agent.assigned_plugins = {}, [], []
    agent.public_id = agent.slug = agent.required_role = agent.marketplace_category = None
    agent.model_usage_stats = agent.job_title = agent.team = agent.reports_to_id = None
    agent.is_system_agent = False
    db = MagicMock()
    tools_q = MagicMock()
    tools_q.filter.return_value.all.return_value = []
    db.query.side_effect = [tools_q]

    answer = agents_api._build_agent_response(agent, db, connected=frozenset()).model_dump()

    assert answer["name"] == "Ada"
    assert not set(GONE) & set(answer)


def _list_client(monkeypatch) -> TestClient:
    """The agents router with its two dependencies doubled and an empty roster."""
    agents_api = _real("api.agents")
    monkeypatch.setattr(agents_api, "completed_task_counts", lambda db, ids: {})
    monkeypatch.setattr(agents_api, "active_app_names", lambda db, workspace_id: frozenset())
    app = FastAPI()
    app.include_router(agents_api.router)
    app.dependency_overrides[agents_api.get_request_context_hybrid] = _ctx
    app.dependency_overrides[agents_api.get_db] = lambda: MagicMock()  # every query answers an empty roster
    return TestClient(app)


@pytest.mark.parametrize("query", ["", "?priority_level=high", "?priority_level=not-a-level"])
def test_the_list_answers_with_or_without_the_old_parameter_and_ignores_it(monkeypatch, query):
    answer = _list_client(monkeypatch).get(f"/api/agents/{query}")

    assert answer.status_code == 200, answer.text
    assert answer.json() == []


def test_the_list_route_and_its_filter_take_no_priority_level():
    agents_api = _real("api.agents")
    assert "priority_level" not in inspect.signature(agents_api.list_agents).parameters
    assert "priority_level" not in inspect.signature(agents_api._list_agents_filtered).parameters


def test_the_agents_status_answer_leaves_them_out():
    agents_api = _real("api.agents")
    answer = agents_api.get_agent_status(AGENT_ID, ctx=_ctx(), db=_db_answering(_stored_agent()))

    assert answer["name"] == "Ada" and answer["status"] == "active"
    assert not set(GONE) & set(answer)


def test_the_system_status_answer_leaves_them_out():
    system_api = _real("api.system")
    answer = system_api.get_agent_status(AGENT_ID, ctx=_ctx(), db=_db_answering(_stored_agent()))

    assert answer["agent_type"] == "custom"
    assert not set(GONE) & set(answer)


# --------------------------------------------------------------------------- the templates


def test_the_templates_and_one_template_carry_neither_field():
    templates_api = _real("api.templates")
    from core.models import AgentTemplate, AgentType

    assert not set(GONE) & set(AgentTemplate.model_fields)
    listed = asyncio.run(templates_api.get_agent_templates(ctx=_ctx()))
    assert len(listed) == len(templates_api.AGENT_TEMPLATES)
    one = asyncio.run(templates_api.get_template_by_type(AgentType.CODE_ARCHITECT, ctx=_ctx()))
    for template in [*listed, one]:
        assert not set(GONE) & set(template.model_dump())
    for data in templates_api.AGENT_TEMPLATES:
        assert not set(GONE) & set(data)


def test_the_creation_wizard_config_offers_no_priority_task_limit_or_auto_start():
    templates_api = _real("api.templates")
    config = asyncio.run(templates_api.get_creation_wizard_config(ctx=_ctx()))

    assert set(config) == {"agent_types", "skill_categories"}
    assert config["agent_types"] and config["skill_categories"]


def test_the_priority_enum_is_gone_with_its_last_reader():
    import core.models as models

    assert not hasattr(models, "PriorityLevel")


# --------------------------------------------------------------------------- the performance answer


def test_the_performance_answer_has_every_measured_number_and_no_placeholder():
    agent_endpoints = _real("api.agent_endpoints")

    agent = NS(name="Ada", status="active",
               performance_metrics={"success_rate": 0.5, "avg_execution_time_ms": 1250, "total_tasks_executed": 10,
                                    "avg_tokens_per_task": 500},
               model_usage_stats={"total_tokens": 5000, "total_cost": 0.5, "total_requests": 10})

    answer = agent_endpoints.get_agent_performance(AGENT_ID, ctx=_ctx(), db=_db_answering(agent))

    assert not set(PLACEHOLDERS) & set(answer)
    assert (answer["success_rate"], answer["average_response_time"], answer["total_tasks"]) == (50.0, 1.25, 10)
    assert (answer["completed_tasks"], answer["failed_tasks"], answer["overall_score"]) == (5, 5, 50)
    assert (answer["total_tokens_used"], answer["total_cost"], answer["total_requests"]) == (5000, 0.5, 10)
    assert answer["average_tokens_per_task"] == 500


@pytest.mark.parametrize("stored", ["active", "inactive"])
def test_the_performance_answer_gives_the_agents_stored_status(stored):
    agent_endpoints = _real("api.agent_endpoints")
    agent = NS(name="Ada", status=stored, performance_metrics=None, model_usage_stats=None)

    answer = agent_endpoints.get_agent_performance(AGENT_ID, ctx=_ctx(), db=_db_answering(agent))

    assert (answer["status"], answer["runtime"], answer["llm_info"]) == (stored, None, None)


# --------------------------------------------------------------------------- the heartbeat's channel_id


def _heartbeat_db(configuration: dict) -> NS:
    """The SQL the config routes issue: the ownership check, the stored configuration, the update."""
    updates = []

    def execute(stmt, params=None):
        sql = str(stmt)
        if "SELECT workspace_id FROM agents" in sql:
            return NS(fetchone=lambda: NS(workspace_id=WS))
        if "SELECT configuration FROM agents" in sql:
            return NS(fetchone=lambda: NS(configuration=configuration))
        updates.append(json.loads(params["cfg"]))
        return NS(fetchone=lambda: None)

    return NS(execute=execute, commit=lambda: None, updates=updates)


STORED_BLOCK = {"enabled": True, "interval_minutes": 30, "prompt": "check mail", "report_to": "auto",
                "channel_id": "C01ABC"}


def test_the_heartbeat_get_answers_no_channel_id_even_when_it_is_stored():
    heartbeat_api = _real("api.heartbeat")
    answer = heartbeat_api.get_agent_heartbeat_config(
        AGENT_ID, ctx=_ctx(), db=_heartbeat_db({"heartbeat": dict(STORED_BLOCK)}))

    assert "channel_id" not in answer
    assert (answer["enabled"], answer["interval_minutes"], answer["prompt"], answer["report_to"]) == (
        True, 30, "check mail", "auto")


def test_a_put_that_still_sends_channel_id_is_accepted_and_stores_the_rest_without_it(monkeypatch):
    heartbeat_api = _real("api.heartbeat")
    import services.heartbeat_service as heartbeat_service

    scheduled = []
    monkeypatch.setattr(heartbeat_service, "get_heartbeat_service", lambda: NS(
        schedule_agent_heartbeat=lambda agent_id, ws, hb: scheduled.append(hb), unschedule_heartbeat=lambda job: None))
    assert "channel_id" not in heartbeat_api.HeartbeatConfigPayload.model_fields
    payload = heartbeat_api.HeartbeatConfigPayload(**STORED_BLOCK)  # not refused: an undeclared field is ignored
    db = _heartbeat_db({"heartbeat": dict(STORED_BLOCK), "persona": "kept"})

    asyncio.run(heartbeat_api.save_agent_heartbeat_config(AGENT_ID, payload, ctx=_ctx(), db=db))

    [saved] = db.updates
    assert saved["persona"] == "kept"
    assert "channel_id" not in saved["heartbeat"]
    assert {key: saved["heartbeat"][key] for key in ("enabled", "interval_minutes", "prompt", "report_to")} == {
        "enabled": True, "interval_minutes": 30, "prompt": "check mail", "report_to": "auto"}
    assert scheduled == [saved["heartbeat"]]


# --------------------------------------------------------------------------- the registry, seeds and factory


@pytest.mark.parametrize("running, workload, available", [(0, 0.0, True), (3, 0.6, True), (4, 0.8, False),
                                                          (7, 1.0, False)])
def test_availability_counts_a_full_load_of_five_for_every_agent(running, workload, available):
    registry_module = _real("modules.agents.registry.agent_registry")
    db = MagicMock()
    db.query.return_value.filter.return_value.count.return_value = running
    db.query.return_value.filter.return_value.first.return_value = NS(status="active", max_concurrent_tasks=2)

    answer = registry_module.AgentRegistry(db)._get_agent_availability(AGENT_ID)

    assert registry_module.AGENT_TASK_CAPACITY == 5
    assert answer == {"status": "active", "current_tasks": running, "max_concurrent": 5,
                      "workload": workload, "is_available": available}


@pytest.mark.parametrize("script", ["seed_starter_agents.py", "seed_marketplace_agents_v2.py"])
def test_the_marketplace_seeds_write_none_of_the_three(script):
    source = (ORCH / "scripts" / script).read_text(encoding="utf-8")
    for key in GONE:
        assert f'"{key}"' not in source


def test_nothing_in_the_agents_module_passes_the_three_to_the_agent_model():
    sources = sorted((ORCH / "modules" / "agents").rglob("*.py"))
    assert sources, "the agents module has no source files to read"
    for path in sources:
        text = path.read_text(encoding="utf-8")
        for key in GONE:
            assert f"{key}=" not in text, f"{path.name} passes {key}"
