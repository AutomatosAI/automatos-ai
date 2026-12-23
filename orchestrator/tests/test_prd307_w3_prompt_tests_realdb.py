"""PRD-307 §4.3: a workspace tests its own prompt: the cases, starting a run, what it asks and who pays.

The runner is the stored prompts' own, with a fake model and a fake build of the call (``test_prd307_w3_prompt_render``
tests the real one). Postgres (``tests/helpers_prd307_prompts.py``).
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as NS

import pytest

from core.llm.call_map import Route
from core.llm.usage_context import current_usage_scope
from core.models.core import LLMUsage
from core.models.workspace_prompts import WorkspacePromptTestRun
from core.services import prompt_test_runner
from core.services.prompt_cases import NAME_TAKEN
from core.services.prompt_renderers.call import RenderedCall
from core.services.prompt_test_checks import JUDGE_SYSTEM_PROMPT
from core.services.prompt_test_runs import ALREADY_RUNNING, MODEL_NOT_USABLE, NO_CASES
from core.services.prompt_versions import DRAFT_BEING_TESTED
from services.budgets.errors import BudgetExceededError
from services.workspace_prompts import runner, runs
from services.workspace_prompts.speaker import STEP_HAS_NO_AGENT
from services.workspace_prompts.targets import AUTO
from tests.helpers_prd307_prompts import (  # noqa: F401 - fixtures used by name
    Kept, db_session, job_table, persona_url, queued, step_url, world,
)

FIRST = "You are Ada."
BRIEF = "You are Ada. Be brief."
OWN_MODEL = {"provider": "openai", "model_id": "adas-model"}
DEFAULT_MODEL = {"provider": "openai", "model_id": "default-model"}
CASE = {"name": "Greets", "input": {"message": "Hello"}, "must_contain": ["short"]}
CALL_COST = 0.02
LIMIT_REACHED = "This workspace has reached its daily limit of $1.00."


class FakeModel:
    """Answers by the words it speaks with, and books one usage row a call."""

    def __init__(self, bench: NS, **built) -> None:
        self.bench, self.built = bench, built
        bench.built.append(built)

    async def generate_response(self, messages, tools=None):
        if self.bench.fails is not None:
            raise self.bench.fails
        scope, db = current_usage_scope(), self.bench.db
        db.add(LLMUsage(
            workspace_id=self.built["workspace_id"], model_id=self.built["model"], provider=self.built["provider"],
            tier="direct", execution_id=scope.get("execution_id"), request_type=scope.get("request_type"),
            input_tokens=1, output_tokens=1, total_tokens=2, input_cost=0.0, output_cost=CALL_COST, total_cost=CALL_COST))
        db.flush()
        system = messages[0]["content"]
        if system == JUDGE_SYSTEM_PROMPT:
            return NS(content=json.dumps({"verdict": "pass", "why": "It greets."}), tool_calls=None)
        return NS(content="A short hello." if "brief" in system else "A long hello.", tool_calls=None)


@pytest.fixture
def bench(world, job_table, monkeypatch):  # noqa: F811
    """The world with Auto on the workspace's default model, a fake model and a call built from the words alone."""
    world.auto("I am Auto.", model_config=DEFAULT_MODEL)
    state = NS(world=world, db=world.db, built=[], fails=None, rendered=[])

    async def inline(fn, /, *args, **kwargs):
        return fn(*args, **kwargs)

    async def persona_call(agent_id, workspace_id, words, case):
        state.rendered.append((agent_id, workspace_id, words, dict(case)))
        return RenderedCall(messages=({"role": "system", "content": words}, {"role": "user", "content": case["message"]}))

    async def step_call(call, workspace_id, words, case):
        state.rendered.append((call, workspace_id, words, dict(case)))
        return RenderedCall(messages=({"role": "system", "content": words}, {"role": "user", "content": case["input"]}))

    monkeypatch.setattr(asyncio, "to_thread", inline)
    monkeypatch.setattr(prompt_test_runner, "_open_session", lambda: Kept(world.db))
    for module in (prompt_test_runner, runs):
        monkeypatch.setattr(module, "where_it_goes", lambda args: Route(args.provider, args.model, "on"))
    monkeypatch.setattr("core.services.prompt_test_runs.where_it_goes",
                        lambda args: Route(args.provider, args.model, "on"))
    monkeypatch.setattr(runner, "render_persona", persona_call)
    monkeypatch.setattr(runner, "render_step", step_call)
    monkeypatch.setattr(runner, "create_llm_manager", lambda **built: FakeModel(state, **built))
    return state


def _start(world, url, draft, status=202):  # noqa: F811
    answer = world.client.post(f"{url}/runs", json={"version_id": draft})
    assert answer.status_code == status, answer.text
    return answer.json()


def _add_case(world, url, **fields):  # noqa: F811
    added = world.client.post(f"{url}/cases", json={**CASE, **fields})
    assert added.status_code == 201, added.text
    return added.json()


def _run_the_queued(world):  # noqa: F811
    """The worker's turn: the workspace's last queued test."""
    [*_, job] = queued(world, runner.RUN_KIND)
    asyncio.run(runner.run_workspace_test_job(job))


# ── starting one ────────────────────────────────────────────────────────────

def test_a_test_is_queued_and_answered_at_once_and_one_runs_at_a_time(bench):
    world = bench.world  # noqa: F811
    url = persona_url(world.agent(FIRST, model_config=OWN_MODEL))
    draft = world.draft(url, BRIEF)
    assert _start(world, url, draft, 422)["detail"] == NO_CASES
    _add_case(world, url)

    started = _start(world, url, draft)

    assert (started["state"], started["started_by"], started["draft_version_number"], started["live_version_number"]) == (
        "queued", world.owner.pk, 2, 1)
    assert started["route"] == {"service": "orchestrator", "provider": "openai", "model": "adas-model"}
    [job] = queued(world, runner.RUN_KIND)
    assert job.payload == {"run_id": started["id"], "workspace_id": str(world.ws)}
    assert bench.built == [], "no model is asked while the person waits"
    assert _start(world, url, draft, 409)["detail"] == ALREADY_RUNNING
    kept = world.client.delete(f"{url}/versions/{draft}")
    assert (kept.status_code, kept.json()["detail"]) == (409, DRAFT_BEING_TESTED)


def test_what_cannot_be_tested_is_refused_with_its_reason(bench, monkeypatch):
    world = bench.world  # noqa: F811
    alone = step_url(world.playbook("Read the orders."), "s1")
    draft = world.draft(alone, "Read them all.")
    _add_case(world, alone, input={"input": "Two orders."})
    assert _start(world, alone, draft, 422)["detail"] == STEP_HAS_NO_AGENT

    url = persona_url(world.agent(FIRST, model_config=OWN_MODEL))
    draft = world.draft(url, BRIEF)
    _add_case(world, url)
    monkeypatch.setattr(runs, "where_it_goes", lambda args: Route(args.provider, args.model, "refused"))
    assert _start(world, url, draft, 422)["detail"] == MODEL_NOT_USABLE
    assert queued(world, runner.RUN_KIND) == []


def test_the_estimate_counts_the_calls_and_uses_what_earlier_runs_cost(bench):
    world = bench.world  # noqa: F811
    url = persona_url(world.agent(FIRST, model_config=OWN_MODEL))
    draft = world.draft(url, BRIEF)
    _add_case(world, url)
    _add_case(world, url, name="Is kind", must_contain=[], expectation="It is kind.")
    first = world.client.get(f"{url}/runs/estimate", params={"version_id": draft}).json()
    assert (first["cases"], first["answer_calls"], first["judge_calls"], first["model_calls"]) == (2, 4, 2, 6)
    assert (first["route"]["model"], first["judge_route"]["model"]) == ("adas-model", "default-model")
    assert (first["estimated_cost"], first["runs_used"]) == (None, 0)

    world.finished_run(draft, passed=2, failed=0, total_cost=0.4, route_model="adas-model")
    second = world.client.get(f"{url}/runs/estimate", params={"version_id": draft}).json()
    assert (second["estimated_cost"], second["runs_used"]) == (pytest.approx(0.4), 1)


def test_an_agent_that_works_as_a_session_is_tested_on_the_workspaces_model_and_the_estimate_says_so(bench):
    world = bench.world  # noqa: F811
    url = persona_url(world.agent(FIRST, model_config=OWN_MODEL, configuration={"runtime": "cli"}))
    draft = world.draft(url, BRIEF)
    _add_case(world, url)
    estimate = world.client.get(f"{url}/runs/estimate", params={"version_id": draft}).json()
    assert estimate["route"]["model"] == "default-model"
    assert estimate["basis"].startswith(runs.ASKED_HERE.format(model="default-model"))


# ── what a run does ─────────────────────────────────────────────────────────

def test_a_run_asks_both_versions_on_the_agents_model_and_the_workspace_pays(bench):
    world = bench.world  # noqa: F811
    ada = world.agent(FIRST, model_config=OWN_MODEL)
    url = persona_url(ada)
    draft = world.draft(url, BRIEF)
    _add_case(world, url, expectation="It greets.")
    started = _start(world, url, draft)

    _run_the_queued(world)

    done = world.client.get(f"{url}/runs/{started['id']}").json()
    assert (done["state"], done["error"], done["cases_run"], done["answers_changed"]) == ("done", None, 1, 1)
    assert (done["draft_passed"], done["draft_failed"], done["live_passed"], done["live_failed"]) == (1, 0, 0, 1)
    [result] = done["results"]
    assert (result["draft"]["answer"], result["live"]["answer"]) == ("A short hello.", "A long hello.")
    assert {(agent, ws, words, case["message"]) for agent, ws, words, case in bench.rendered} == {
        (ada.id, str(world.ws), BRIEF, "Hello"), (ada.id, str(world.ws), FIRST, "Hello")}
    assert {(b["request_type"], b["agent_id"], b["workspace_id"], b["service_name"]) for b in bench.built} == {
        ("workspace_prompt_test", ada.id, str(world.ws), "orchestrator")}
    assert sorted(b["model"] for b in bench.built) == ["adas-model"] * 2 + ["default-model"] * 2
    rows = world.db.query(LLMUsage).filter(LLMUsage.workspace_id == world.ws).all()
    assert {row.request_type for row in rows} == {runner.PURPOSE} and len(rows) == 4
    assert done["total_cost"] == pytest.approx(4 * CALL_COST)

    listed = world.client.get(f"{url}/versions").json()
    assert [(v["version_number"], (v["latest_run"] or {}).get("id")) for v in listed] == [(2, started["id"]), (1, None)]
    assert "results" not in world.client.get(f"{url}/runs").json()[0]


def test_a_steps_test_knows_its_place_and_what_the_earlier_steps_answered(bench):
    world = bench.world  # noqa: F811
    ada = world.agent(FIRST, model_config=OWN_MODEL)
    weekly = world.playbook("Read the orders.", "Write the note from {answer_1}.", agent=ada)
    url = step_url(weekly, "s2")
    draft = world.draft(url, "Write a brief note from {answer_1}.")
    _add_case(world, url, input={"input": "Monday", "previous_steps": "Two orders.", "answer_1": "Two orders."})
    _start(world, url, draft)

    _run_the_queued(world)

    call, workspace_id, _words, case = bench.rendered[0]
    assert (call.agent_id, call.playbook_name, call.place, call.order, len(call.steps)) == (ada.id, "Weekly", 1, 2, 2)
    assert (call.output_keys, workspace_id, case["answer_1"]) == (("answer_1",), str(world.ws), "Two orders.")
    assert world.client.get(f"{url}/runs").json()[0]["state"] == "done"


def test_a_call_the_spending_limit_stops_fails_its_case_in_the_limits_own_words(bench):
    world = bench.world  # noqa: F811
    url = persona_url(world.agent(FIRST, model_config=OWN_MODEL))
    draft = world.draft(url, BRIEF)
    _add_case(world, url)
    started = _start(world, url, draft)
    bench.fails = BudgetExceededError(LIMIT_REACHED)

    _run_the_queued(world)

    done = world.client.get(f"{url}/runs/{started['id']}").json()
    assert (done["state"], done["draft_failed"], done["results"][0]["draft"]["error"]) == ("done", 1, LIMIT_REACHED)


def test_a_run_whose_step_was_taken_out_meanwhile_ends_failed_and_asks_nothing(bench):
    world = bench.world  # noqa: F811
    weekly = world.playbook("Read the orders.", "Write the note.", agent=world.agent(FIRST, model_config=OWN_MODEL))
    url = step_url(weekly, "s2")
    draft = world.draft(url, "Write a brief note.")
    _add_case(world, url, input={"input": "Monday", "previous_steps": "Two orders."})
    started = _start(world, url, draft)
    weekly.steps = weekly.steps[:1]
    world.db.commit()

    _run_the_queued(world)

    world.db.expire_all()
    run = world.db.query(WorkspacePromptTestRun).filter(WorkspacePromptTestRun.id == started["id"]).one()
    assert (run.state, run.error, bench.built) == ("failed", STEP_HAS_NO_AGENT, [])


# ── the cases ───────────────────────────────────────────────────────────────

def test_a_case_gives_exactly_what_the_prompt_reads_and_a_draft_can_read_more(bench):
    world = bench.world  # noqa: F811
    url = step_url(world.playbook("Read the orders.", agent=world.agent(FIRST)), "s1")
    case = _add_case(world, url, input={"input": "Two orders."})
    assert (case["name"], case["created_by"], case["seeded"]) == ("Greets", world.owner.pk, False)
    world.draft(url, "Read the orders of {{shop}}.")

    for given, words in (({"input": "x"}, "it leaves out shop"), ({"input": "x", "shop": "y", "day": "z"}, "it fills in day")):
        refused = world.client.post(f"{url}/cases", json={**CASE, "name": "Other", "input": given})
        assert refused.status_code == 422 and words in refused.json()["detail"], refused.text
    again = world.client.post(f"{url}/cases", json={**CASE, "input": {"input": "x", "shop": ""}})
    assert (again.status_code, again.json()["detail"]) == (409, NAME_TAKEN)

    edited = world.client.put(f"{url}/cases/{case['id']}", json={**CASE, "input": {"input": "x", "shop": "Larder"}})
    assert edited.status_code == 200 and edited.json()["input"] == {"input": "x", "shop": "Larder"}
    assert world.client.delete(f"{url}/cases/{case['id']}").status_code == 204
    assert world.client.get(f"{url}/cases").json() == []


def test_autos_cases_are_the_same_by_its_name_and_by_its_id(bench):
    world = bench.world  # noqa: F811
    _add_case(world, persona_url(AUTO))
    auto_id = world.client.get(persona_url(AUTO)).json()["target_id"]
    assert [case["name"] for case in world.client.get(f"{persona_url(auto_id)}/cases").json()] == ["Greets"]
