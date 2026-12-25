"""PRD-320 4.1: what an agent can do inside a workflow. It reads, and writes in the workspace. It changes nothing outside."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from modules.tools.discovery import get_action_registry, workflow_step_tools as gate
from modules.tools.discovery.handlers_workflows import list_workflows
from tests.test_prd320_w1_approvals import approve

pytest_plugins = ("tests.helpers_prd320",)

REFUSED = [
    "platform_execute_playbook", "platform_run_playbook", "platform_ask_agent", "platform_create_task", "platform_assign_task",
    "platform_update_task_status", "platform_approve_mission", "platform_create_mission", "platform_send_notification",
    "platform_publish_blog_post", "platform_connect_app", "platform_workspace_exec", "workspace_exec", "workspace_git", "http_request",
    "ssh_execute", "execute_command", "browser_navigate", "generate_image", "a_tool_nobody_knows",
]


@pytest.mark.parametrize("name", REFUSED)
def test_what_could_change_something_outside_is_refused(name):
    assert not gate.may_use(None, name, {}, composio=False)


def test_the_writes_are_a_short_list_that_exists():
    here = {action.name for action in get_action_registry().get_all()}
    assert {name for name in gate.WRITES if name.startswith("platform_")} <= here


def test_every_action_that_is_let_through_only_reads_or_is_on_the_list():
    for action in get_action_registry().get_all():
        if gate.may_use(None, action.name, {}, composio=False) and action.name not in gate.WRITES | gate.SEARCHES:
            assert str(getattr(action.permission_level, "value", action.permission_level)) == "read", action.name


class Executor:
    """The executor as far as the gate needs it."""

    db = None

    def _resolve_effective_call(self, name, parameters):
        if name == "platform_execute":
            return parameters["action"], parameters.get("params", {}), False
        return name, parameters, name == "composio_execute"

    @gate.nothing_outside_in_a_workflow
    async def execute_tool(self, tool_name, parameters, agent_id=None):
        return {"success": True}


def call(name, parameters=None, *, workflow=True):
    with gate.a_step_of(workflow):
        return asyncio.run(Executor().execute_tool(name, parameters or {}))


def test_the_gate_is_on_only_in_a_workflows_step():
    assert call("workspace_exec", workflow=False)["success"]
    refused = call("workspace_exec")
    assert not refused["success"] and "cannot use workspace_exec" in refused["error"]


def test_an_action_behind_the_dispatcher_is_judged_by_its_own_name():
    assert not call("platform_execute", {"action": "platform_create_mission"})["success"]
    assert call("platform_execute", {"action": "platform_store_memory"})["success"]


@pytest.mark.parametrize("level, ok", [("read", True), (None, False)])
def test_a_connected_app_only_reads(monkeypatch, level, ok):
    from modules.tools.execution import composio_reads

    monkeypatch.setattr(composio_reads, "read_level", lambda _db, _action, _parameters: level)
    assert call("composio_execute", {"action": "GITHUB_MERGE_A_PULL_REQUEST"})["success"] is ok


def test_the_agent_is_not_shown_what_it_cannot_use():
    schemas = [{"function": {"name": name}} for name in ("workspace_exec", "platform_store_memory", "platform_execute", "composio_execute")]
    assert gate.offered_in_a_step(schemas) == schemas
    with gate.a_step_of(True):
        assert [one["function"]["name"] for one in gate.offered_in_a_step(schemas)] == ["platform_store_memory", "platform_execute", "composio_execute"]


def test_the_real_executor_refuses_before_it_runs_anything():
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    executor = object.__new__(UnifiedToolExecutor)  # with nothing in it, so anything it ran would break
    with gate.a_step_of(True):
        refused = asyncio.run(executor.execute_tool("workspace_exec", {"command": "ls"}, agent_id=1))
    assert not refused["success"] and "cannot use workspace_exec" in refused["error"]


@pytest.mark.parametrize("workflow", [True, False])
def test_the_missions_tick_runs_a_workflows_steps_behind_the_gate(monkeypatch, workflow):
    from services import coordinator_service as tick

    seen = []

    async def execute(*_):
        seen.append(gate.in_a_workflow_step())

    async def nothing(*_):
        return None
    coordinator = object.__new__(tick.CoordinatorService)
    for name, stub in (("_execute_dispatched", execute), ("_ensure_mission_field", nothing), ("_joiner_checkpoint", nothing)):
        monkeypatch.setattr(coordinator, name, stub, raising=False)
    monkeypatch.setattr(tick.MissionDispatcher, "dispatch_ready", lambda *_: [])
    monkeypatch.setattr(tick.MissionReconciler, "reconcile", nothing)
    run = SimpleNamespace(id="run", workspace_id="ws", state="running", config={"workflow": {"run": "x"}} if workflow else {})
    asyncio.run(coordinator._process_run(MagicMock(), run))
    assert seen == [workflow] and not gate.in_a_workflow_step()


# --- US-109: what Auto says when it is asked about workflows ------------------------------------------------------------------

@pytest.mark.parametrize("asked", ["list my workflows", "Show my workflows please", "I want to create a workflow", "how many workflows"])
def test_a_question_about_workflows_is_not_one_about_playbooks(asked):
    from consumers.chatbot.auto import AutoBrain
    from consumers.chatbot.intent_classifier import SmartIntentClassifier

    assert AutoBrain._match_platform_query(asked.lower()) == "platform_list_workflows"
    hints = SmartIntentClassifier()._get_platform_tool_hints(asked.lower())
    assert "platform_list_workflows" in hints and not [one for one in hints if "playbook" in one]


def test_auto_reads_the_workflows_and_what_they_wait_for(world):
    run = world.start(approve())
    world.go(run)
    with world.sessions() as db:
        told = asyncio.run(list_workflows(db, world.id, {}))
    assert told["workflows"][0]["title"] == "Take a change live" and told["workflows"][0]["open_runs"] == 1
    assert told["open_runs"][0]["waits"][0]["why"] == "Waiting for a yes from an owner or admin"
    assert told["open_runs"][0]["link"].endswith(f"run={run}")
    # It names nothing that could answer the card or change the file.
    assert "card" not in str(told).lower()
