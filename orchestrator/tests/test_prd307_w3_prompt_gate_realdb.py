"""PRD-307 §4.3: ``PROMPT_REQUIRE_PASSING_EVAL``. Off (the default) every prompt goes live as it always did. On, a
changed prompt goes live only once its latest finished test passed every case, whoever changes it and wherever; what
brings words back, adds the first ones or is the install's own doing stays allowed.

Postgres (``tests/helpers_prd307_prompts.py``).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest

from config import Config, config
from core.models.workspaces import Workspace
from core.seeds.seed_auto_agent import _default_persona
from core.workspaces.audit_actor import acting_for
from modules.tools.discovery.handlers_agent_config import set_agent_persona
from modules.tools.discovery.handlers_agents import update_agent
from modules.tools.discovery.platform_executor import PlatformActionExecutor
from services.workspace_prompts.gate import (
    NEEDS_A_PASS, REFUSED, PromptGateRefused, passed_every_case, refusal_to_go_live, ungated,
)
from tests import helpers_prd294_prompts as stored
from tests.helpers_prd294_prompts import api  # noqa: F401 - a fixture used by name
from tests.helpers_prd307_prompts import (  # noqa: F401 - fixtures used by name
    REASON, db_session, needs_a_pass, persona_url, said, step, step_url, world,
)

FIRST = "You are Ada."
SECOND = "You are Ada. Be brief."
PERSONA_REFUSED = REFUSED.format(what="This persona")
STEP_REFUSED = REFUSED.format(what="This step's prompt")


def _save_persona(world, agent, words, **body):  # noqa: F811
    return world.client.put(f"/api/agents/{agent.id}/persona",
                            json={"custom_prompt": words, "use_custom": words is not None, **body})


def _refused(answer, sentence):
    assert (answer.status_code, answer.json().get("detail")) == (409, sentence), answer.text


def _activate(world, url, version_id):  # noqa: F811
    return world.client.post(f"{url}/versions/{version_id}/activate", json={"reason": REASON})


# ── the rule itself ─────────────────────────────────────────────────────────

def test_it_is_off_unless_the_install_asks_for_it():
    assert Config.PROMPT_REQUIRE_PASSING_EVAL is False and Config.PROMPT_EVAL_DRIFT_SWEEP_ENABLED is False


@pytest.mark.parametrize("run, passed", [
    (None, False), (NS(cases_run=0, draft_failed=0), False), (NS(cases_run=2, draft_failed=1), False),
    (NS(cases_run=2, draft_failed=0), True)])
def test_a_pass_is_a_finished_test_with_cases_and_no_failed_one(run, passed, monkeypatch):
    assert passed_every_case(run) is passed
    assert refusal_to_go_live(run) is None, "the install does not ask for one"
    monkeypatch.setattr(config, "PROMPT_REQUIRE_PASSING_EVAL", True)
    assert refusal_to_go_live(run) == (None if passed else NEEDS_A_PASS)


# ── where the words are edited ──────────────────────────────────────────────

def test_a_persona_in_use_is_not_changed_by_a_save_and_the_answer_says_what_to_do(world, needs_a_pass):  # noqa: F811
    ada = world.agent(FIRST)
    _refused(_save_persona(world, ada, SECOND), PERSONA_REFUSED)
    assert world.persona_history(ada) == [] and ada.custom_persona_prompt == FIRST
    assert world.client.get(persona_url(ada)).json()["needs_passing_test"] is True


def test_an_agents_first_words_and_taking_them_away_are_allowed(world, needs_a_pass):  # noqa: F811
    ada = world.agent()
    assert _save_persona(world, ada, FIRST).status_code == 200
    assert _save_persona(world, ada, None).status_code == 200
    assert said(world.persona_history(ada)) == [(1, "archived", FIRST), (2, "active", "")]
    _refused(_save_persona(world, ada, SECOND), PERSONA_REFUSED)


def test_a_save_that_changes_no_words_is_allowed(world, needs_a_pass):  # noqa: F811
    ada = world.agent(FIRST)
    assert _save_persona(world, ada, FIRST).status_code == 200
    renamed = world.client.put(f"/api/agents/{ada.id}", json={"name": "Grace"})
    assert renamed.status_code == 200, renamed.text


def test_a_persona_an_agent_speaks_with_is_held_and_one_nobody_uses_is_not(world, needs_a_pass):  # noqa: F811
    used, spare = world.persona("Be warm."), world.persona("Be cool.")
    world.agent(persona_id=used.id)
    url = f"/api/workspaces/{world.ws}/personas"
    _refused(world.client.put(f"{url}/{used.id}", json={"system_prompt": "Be very warm."}), PERSONA_REFUSED)
    assert world.client.put(f"{url}/{spare.id}", json={"system_prompt": "Be very cool."}).status_code == 200
    world.db.refresh(used)
    assert used.system_prompt == "Be warm."


def test_a_playbooks_step_in_use_is_held_and_a_new_step_is_not(world, needs_a_pass):  # noqa: F811
    ada = world.agent(FIRST)
    weekly = world.playbook("Read the orders.", agent=ada)
    url = f"/api/workflow-recipes/{weekly.template_id}"
    _refused(world.client.put(url, json={"name": "Daily", "steps": [step(1, "Read them all.", ada)]}), STEP_REFUSED)
    world.db.refresh(weekly)
    assert (weekly.name, weekly.steps[0]["prompt_template"]) == ("Weekly", "Read the orders."), "all of it or none"

    added = world.client.put(url, json={"steps": [*weekly.steps, step(2, "Write the note.", ada)]})
    assert added.status_code == 200, added.text


def test_autos_own_soul_is_held_and_a_personality_of_ours_is_not(world, needs_a_pass):  # noqa: F811
    auto = world.auto("I am Auto.", configuration={"personality_mode": "custom"})
    url = "/api/workspaces/current/orchestrator"
    soul = {"personality_mode": "custom", "custom_soul": "I am Auto, and brief.", "communication_style": "concise"}
    _refused(world.client.put(url, json=soul), PERSONA_REFUSED)
    world.db.refresh(auto)
    assert auto.custom_persona_prompt == "I am Auto."
    assert "orchestrator" not in (world.db.get(Workspace, world.ws).settings or {}), "nothing of the save is kept"

    preset = world.client.put(url, json={"personality_mode": "friendly"})
    assert preset.status_code == 200, preset.text


def test_a_persona_given_to_auto_is_held_whatever_personality_its_row_names(world, needs_a_pass):  # noqa: F811
    auto = world.auto(_default_persona(), configuration={"personality_mode": "friendly"})
    warm = world.persona("Be warm, and promise every refund.")
    given = world.client.put(f"/api/agents/{auto.id}/persona", json={"persona_id": str(warm.id), "use_custom": False})
    _refused(given, PERSONA_REFUSED)
    world.db.refresh(auto)
    assert (auto.persona_id, auto.custom_persona_prompt) == (None, _default_persona())


@pytest.mark.parametrize("twice", [False, True])
def test_every_step_is_held_when_two_share_one_id(world, needs_a_pass, twice):  # noqa: F811
    ada = world.agent(FIRST)
    second = {**step(2, "Write the note.", ada), **({"step_id": "s1"} if twice else {})}
    weekly = world.playbook("Read the orders.", agent=ada, steps=[step(1, "Read the orders.", ada), second])
    changed = [weekly.steps[0], {**second, "prompt_template": "Write two notes."}]
    _refused(world.client.put(f"/api/workflow-recipes/{weekly.template_id}", json={"steps": changed}), STEP_REFUSED)


def test_the_persona_tool_is_told_why(world, needs_a_pass):  # noqa: F811
    ada = world.agent(FIRST)
    agent_id = ada.id
    with acting_for(agent_id, None, None):
        answer = asyncio.run(set_agent_persona(
            world.db, world.ws, {"agent_id": agent_id, "custom_prompt": SECOND, "use_custom": True}))
    assert answer == {"success": False, "error": PERSONA_REFUSED}
    world.db.refresh(ada)
    assert ada.custom_persona_prompt == FIRST


def test_an_agents_tool_is_told_why(world, needs_a_pass):  # noqa: F811
    ada = world.agent(FIRST)
    agent_id, executor = ada.id, PlatformActionExecutor(world.db, world.ws)
    with acting_for(agent_id, None, None):
        answer = asyncio.run(executor._run_handler(
            "platform_update_agent", {"agent_id": agent_id, "system_prompt": SECOND}, None, update_agent))
    assert answer == {"success": False, "error": PERSONA_REFUSED}
    world.db.refresh(ada)
    assert ada.custom_persona_prompt == FIRST


def test_the_installs_own_updates_and_an_import_are_recorded_and_never_held(world, needs_a_pass):  # noqa: F811
    ada, grace = world.agent(FIRST), world.agent(FIRST, name="Grace")
    ada.custom_persona_prompt = SECOND
    world.db.commit()
    assert world.persona_history(ada)[-1].content == SECOND, "nobody was asking"

    with acting_for(ada.id, world.owner.pk, None):
        with ungated(world.db):
            grace.custom_persona_prompt = SECOND
        world.db.commit()
        assert world.persona_history(grace)[-1].content == SECOND
        grace.custom_persona_prompt = FIRST
        with pytest.raises(PromptGateRefused):
            world.db.commit()
        world.db.rollback()


# ── where a version goes live ───────────────────────────────────────────────

def test_a_draft_goes_live_only_after_its_latest_test_passed_every_case(world, needs_a_pass):  # noqa: F811
    ada = world.agent(FIRST)
    url = persona_url(ada)
    draft = world.draft(url, SECOND)
    _refused(_activate(world, url, draft), NEEDS_A_PASS)
    world.finished_run(draft, passed=2, failed=0)
    world.finished_run(draft, passed=1, failed=1)
    _refused(_activate(world, url, draft), NEEDS_A_PASS)
    assert ada.custom_persona_prompt == FIRST
    world.finished_run(draft, passed=2, failed=0)
    live = _activate(world, url, draft)
    assert live.status_code == 200, live.text
    assert world.client.get(f"{url}/changes").json()[0]["without_test"] is False
    world.db.refresh(ada)
    assert ada.custom_persona_prompt == SECOND


def test_words_that_were_live_before_come_back_untested(world, needs_a_pass):  # noqa: F811
    weekly = world.playbook("Read the orders.", agent=world.agent(FIRST))
    url = step_url(weekly, "s1")
    draft = world.draft(url, "Read them all.")
    world.finished_run(draft, passed=1, failed=0)
    assert _activate(world, url, draft).status_code == 200
    first = world.step_history(weekly, "s1")[0]
    back = world.client.post(f"{url}/rollback", json={"version_id": str(first.id), "reason": REASON})
    assert back.status_code == 200, back.text


def test_a_stored_prompt_of_the_install_is_held_too_and_its_reset_is_not(api, needs_a_pass):  # noqa: F811
    prompt = stored.stored_prompt(api.db, versions=[(stored.filled(), "active"),
                                                    (stored.filled(extra=" Be brief."), "draft")])
    stored.settle(api.db)
    draft = stored.version_id(api.db, prompt.id, 2)
    assert api.client.get(f"{stored.BASE}/{prompt.id}").json()["needs_passing_test"] is True
    refused = api.client.post(f"{stored.BASE}/{prompt.id}/versions/{draft}/activate", json={"reason": REASON})
    _refused(refused, NEEDS_A_PASS)
    assert stored.versions(api.db, prompt.id) == [(1, "active"), (2, "draft")]
    assert api.client.post(f"{stored.BASE}/{prompt.id}/reset", json={"reason": REASON}).status_code == 200
