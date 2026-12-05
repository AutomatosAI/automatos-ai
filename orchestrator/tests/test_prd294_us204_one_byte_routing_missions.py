"""PRD-294 §4.5 (US-204, rows 14-21): rendered with the live text, a case is the call its call site makes today.

For each prompt the call site runs as production runs it, the store holding a live version and a fake model keeping
what it is sent; the same case, rendered with that live text, is the same messages, byte for byte:

* ``routing-classifier``: the router's Tier 3 (``UniversalRouter._classify_with_llm``).
* ``complexity-analyzer``: AutoBrain's Tier 3 (``AutoBrain._llm_classify``).
* ``agent-identity``: the identity section (``IdentitySection.render``) with the AI-identity rule after it, as
  ContextService appends it in the TASK_EXECUTION mode, then the task.
* ``task-decomposer`` / ``mission-replanner``: the planner's first attempt (``MissionPlanner.decompose`` / ``replan``).
* ``clarification-answer``: Auto's answer to a worker agent (``answer_clarification``).
* ``task-plan-questions`` / ``task-plan-refine``: the board's routes (``plan_task`` / ``refine_task``).

PURE: the store, the model and the workspace's reads are replaced; no database.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as NS
from typing import Mapping
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest

import services.orchestrator_answers as oa
from api import board_tasks
from consumers.chatbot.auto import AutoBrain
from core.models.orchestration import OrchestrationEvent, OrchestrationTask, OrchestrationTaskDependency
from core.models.routing import ChannelSource, RequestEnvelope
from core.routing import engine
from core.routing.engine import UniversalRouter
from core.services.prompt_renderers import RenderedCall, render_case
from modules.context.ai_identity_rule import with_rule_for_mode
from modules.context.modes import ContextMode
from modules.context.sections.base import SectionContext
from modules.context.sections.identity import IdentitySection
from modules.coordination import planner
from tests.helpers_prd294_renderers import (  # noqa: F401 - fixtures used by name
    WORKSPACE,
    live_text,
    offline,
    store,
)
from tests.test_prd229_orchestrator_answers import _dep, _FakeSession, _subject, _upstream_task

JIM = NS(id=7, name="Jim", configuration={"runtime": "api"}, description="Ships releases")
OPS = NS(id=267, name="OPS", job_title="Operations Manager")
ROUTE_REQUEST = 'Deploy {"env": "prod"} today'
GET_OPS = "Get OPS to reorder the green stock."
GOAL = "Draft the club newsletter"


class _Model:
    """Answers ``answer``; keeps each call's messages."""

    def __init__(self, answer: str = "No plan today.") -> None:
        self.answer = answer
        self.calls: list = []

    def __call__(self, *args, **kwargs) -> "_Model":
        return self

    async def generate_response(self, messages=None, **kwargs):
        self.calls.append(messages)
        return NS(content=self.answer, finish_reason="stop", usage=None)


def _rendered(slug: str, case_input: Mapping[str, str]) -> list:
    rendered = asyncio.run(render_case(slug, live_text(slug), case_input, workspace_id=WORKSPACE))
    assert isinstance(rendered, RenderedCall)
    return list(rendered.messages)


# ── routing-classifier ────────────────────────────────────────────────────────

class _RouterDb:
    def query(self, *_what):
        return self

    def filter(self, *_conds):
        return self

    def all(self):
        return [JIM]


def test_the_router_call_is_the_render(monkeypatch, offline):  # noqa: F811
    model = _Model('{"agent_id": 7, "confidence": 0.95}')
    monkeypatch.setattr(engine, "create_llm_manager", lambda **kwargs: model)
    router = UniversalRouter(_RouterDb(), cache=None)
    monkeypatch.setattr(router, "_build_agent_descriptions", lambda agents: [
        {"agent_id": a.id, "name": a.name, "description": a.description, "apps": [], "tags": []} for a in agents])
    envelope = RequestEnvelope(source=ChannelSource.CHATBOT, content=ROUTE_REQUEST, workspace_id=uuid4())
    asyncio.run(router._classify_with_llm(envelope, [JIM]))
    sent = model.calls[0]

    agents_line = "  - ID: 7, Name: Jim, Description: Ships releases, Apps: [none]"
    case_input = {"message": ROUTE_REQUEST, "available_routes": agents_line,
                  "semantic_hint": _hint_in(sent[1]["content"], agents_line, ROUTE_REQUEST)}

    assert sent[0] == {"role": "system", "content": "The router's system prompt."}
    assert _rendered("routing-classifier", case_input) == sent


def _hint_in(user: str, agents_line: str, message: str) -> str:
    """The semantic hint the router filled in: the live text is its marker, then the agents, the message and the
    hint (its names in sorted order), then the answer format."""
    head = f"LIVE[routing-classifier] {agents_line}{message}"
    assert user.startswith(head)
    return user[len(head):user.index(engine._ROUTING_ANSWER_FORMAT)]


# ── complexity-analyzer ───────────────────────────────────────────────────────

def test_the_assessor_call_is_the_render(store):  # noqa: F811
    db = MagicMock()
    db.query.return_value.filter.return_value.limit.return_value.all.return_value = [OPS]
    brain = AutoBrain(db=db, workspace_id="ws-us204")
    brain._redis = None
    model = _Model(json.dumps({"complexity": "atom", "action": "respond", "tool_hints": []}))
    with patch("core.llm.create_llm_manager", return_value=model):
        asyncio.run(brain._llm_classify(GET_OPS, 2))
    roster_block = asyncio.run(brain._planning_context_block(GET_OPS, [OPS]))

    case_input = {"message": GET_OPS, "conversation_turn": "2", "platform_context": roster_block}
    assert _rendered("complexity-analyzer", case_input) == model.calls[0]


# ── agent-identity ────────────────────────────────────────────────────────────

def test_the_identity_section_and_its_rule_are_the_render(offline):  # noqa: F811
    agent = NS(name="Nova", agent_type="researcher", description="Finds suppliers.", use_custom_persona=True,
               custom_persona_prompt="Calm and brief.", persona=None)
    section = SectionContext(agent=agent, workspace_id=str(WORKSPACE), workspace_name="Riverside Bakery")
    block = asyncio.run(IdentitySection().render(section))
    system = with_rule_for_mode(block, ContextMode.TASK_EXECUTION, None, str(WORKSPACE), False)

    case_input = {"agent_name": "Nova", "agent_type": "researcher", "workspace_name": "Riverside Bakery",
                  "description_block": "\n\nFinds suppliers.",
                  "persona_block": "\n\n## Persona & Communication Style\nCalm and brief.",
                  "task": "Find three flour suppliers."}
    assert block.startswith("LIVE[agent-identity] ")
    assert _rendered("agent-identity", case_input) == [{"role": "system", "content": system},
                                                       {"role": "user", "content": "Find three flour suppliers."}]


# ── task-decomposer, mission-replanner ────────────────────────────────────────

@pytest.fixture
def plan_model(monkeypatch):
    model = _Model()
    monkeypatch.setattr(planner, "create_llm_manager", lambda **kwargs: model)
    monkeypatch.setattr(planner, "match_template", lambda goal: None)
    monkeypatch.setattr(planner, "record_error", lambda **kwargs: None)
    return model


def _plan_size() -> dict:
    return {"min_tasks": str(planner.MIN_TASKS), "max_tasks": str(planner.MAX_TASKS)}


def test_the_planners_first_attempt_is_the_render(plan_model, store):  # noqa: F811
    with pytest.raises(planner.PlanValidationError):
        asyncio.run(planner.MissionPlanner.decompose(goal=GOAL, workspace_id=UUID(int=1), agents=[]))

    case_input = {**_plan_size(), "goal": GOAL, "agent_roster": "(No agents available)\n"}
    assert _rendered("task-decomposer", case_input) == plan_model.calls[0]


def test_the_replanners_first_attempt_is_the_render(plan_model, store):  # noqa: F811
    with pytest.raises(planner.PlanValidationError):
        asyncio.run(planner.MissionPlanner.replan(goal=GOAL, workspace_id=UUID(int=1), agents=[],
                                                  completed_outputs=[], failed_task_title="Draft",
                                                  failed_task_reason="cut"))

    case_input = {**_plan_size(), "goal": GOAL, "agent_roster": "(No agents available)\n",
                  "completed_tasks": "(No tasks completed yet)", "failed_task": "Draft", "failure_reason": "cut"}
    assert _rendered("mission-replanner", case_input) == plan_model.calls[0]


# ── clarification-answer ──────────────────────────────────────────────────────

def test_autos_answer_to_a_worker_agent_is_the_render(store, monkeypatch):  # noqa: F811
    async def _no_blocks(db, subject, question):
        return []

    monkeypatch.setattr(oa, "emit_event", lambda *args, **kwargs: NS(id=uuid4()))
    monkeypatch.setattr(oa, "_external_blocks", _no_blocks)
    model = _Model("Use the staging bucket (see [1]).")
    db = _FakeSession({OrchestrationTaskDependency: [_dep()], OrchestrationTask: [_upstream_task()],
                       OrchestrationEvent: []})
    question = "Which bucket do I write to?"
    asyncio.run(oa.answer_clarification(db, _subject(), question, llm_factory=model))
    sent = model.calls[0]

    context = sent[1]["content"].split("\n\nContext:\n", 1)[1]
    assert context.startswith("[1] (")
    case_input = {"no_answer": oa._NO_ANSWER, "question": question, "context": context}
    assert _rendered("clarification-answer", case_input) == sent


# ── task-plan-questions, task-plan-refine ─────────────────────────────────────

@pytest.mark.parametrize("slug", ["task-plan-questions", "task-plan-refine"])
def test_the_boards_planning_call_is_the_render(slug, store):  # noqa: F811
    model = _Model(json.dumps({"questions": [], "title": "t"}))
    request = MagicMock()
    request.json = AsyncMock(return_value={"raw_prompt": "Build a lead list",
                                           "answers": [{"question": "Scope?", "answer": "UK"}]})
    route = board_tasks.plan_task if slug == "task-plan-questions" else board_tasks.refine_task
    with patch.object(board_tasks, "_board_planning_context", AsyncMock(return_value="")), \
            patch("core.llm.manager.LLMManager", model):
        asyncio.run(route(request=request, ctx=NS(workspace_id=uuid4()), db=MagicMock()))

    case_input = {"raw_prompt": "Build a lead list"}
    if slug == "task-plan-refine":
        case_input["answers"] = "Q: Scope? -> A: UK"
    assert _rendered(slug, case_input) == model.calls[0]
