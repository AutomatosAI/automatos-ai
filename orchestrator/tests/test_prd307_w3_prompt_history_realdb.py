"""PRD-307 §4.3: every change of an agent's persona or of a Playbook step's prompt becomes a version, whoever makes
it and wherever, in the change's own transaction. Nothing else does, and no upgrade fills the tables.

Postgres (``tests/helpers_prd307_prompts.py``).
"""
from __future__ import annotations

import asyncio

from sqlalchemy import text, update

from core.models.core import Agent
from core.models.workspace_prompts import ACTION_EDIT
from core.workspaces.audit_capture import changes_to
from modules.tools.execution.acting_agent import records_as_its_agent
from services import personas
from services.workspace_prompts.capture import BEFORE_HISTORY, OUTSIDE_HISTORY
from tests.helpers_prd307_prompts import db_session, said, step, world  # noqa: F401 - fixtures used by name

FIRST = "You are Ada."
SECOND = "You are Ada. Be brief."
THIRD = "You are Ada. Be warm."


# ── an agent's persona ──────────────────────────────────────────────────────

def test_the_first_change_keeps_the_words_it_replaced_and_the_new_ones(world):  # noqa: F811
    ada = world.agent(FIRST)
    assert world.persona_history(ada) == [], "nothing is written until something changes"

    ada.custom_persona_prompt = SECOND
    world.db.commit()

    before, now = world.persona_history(ada)
    assert (before.version_number, before.status, before.content) == (1, "archived", FIRST)
    assert (before.change_note, before.action, before.made_live_at) == (BEFORE_HISTORY, None, None)
    assert (now.version_number, now.status, now.content) == (2, "active", SECOND)
    assert (now.action, now.from_version, now.without_test) == (ACTION_EDIT, 1, True)
    assert now.made_live_at is not None and (now.agent_id, now.playbook_id) == (ada.id, None)
    assert (now.made_live_by, now.made_live_by_agent_id) == (None, None), "nobody was asking"


def test_a_change_by_route_is_the_persons_and_later_ones_go_on_counting(world):  # noqa: F811
    ada = world.agent(FIRST)
    for words in (SECOND, THIRD):
        saved = world.client.put(f"/api/agents/{ada.id}/persona", json={"custom_prompt": words, "use_custom": True})
        assert saved.status_code == 200, saved.text

    history = world.persona_history(ada)
    assert said(history) == [(1, "archived", FIRST), (2, "archived", SECOND), (3, "active", THIRD)]
    assert [(v.made_live_by, v.created_by, v.from_version) for v in history[1:]] == [
        (world.owner.pk, world.owner.pk, 1), (world.owner.pk, world.owner.pk, 2)]


def test_a_change_an_agent_makes_with_its_tool_names_it_and_the_person_it_works_for(world):  # noqa: F811
    ada = world.agent(FIRST)

    @records_as_its_agent
    async def execute_tool(tool_name, parameters, agent_id=0, trace_id=None, caller_context=None):
        ada.custom_persona_prompt = SECOND
        world.db.commit()
        return {}

    asyncio.run(execute_tool("t", {}, agent_id=ada.id, caller_context={"driving_user_id": str(world.owner.pk)}))

    now = world.persona_history(ada)[-1]
    assert (now.content, now.made_live_by_agent_id, now.made_live_by) == (SECOND, ada.id, world.owner.pk)


def test_changes_made_in_bulk_or_in_sql_the_app_compares_are_versions_too(world):  # noqa: F811
    ada = world.agent(FIRST)
    world.db.execute(update(Agent).where(Agent.id == ada.id).values(custom_persona_prompt=SECOND))
    with changes_to(world.db, "agents", id=ada.id):
        world.db.execute(text("UPDATE agents SET custom_persona_prompt = :words WHERE id = :id"),
                         {"words": THIRD, "id": ada.id})
    world.db.commit()
    assert said(world.persona_history(ada)) == [(1, "archived", FIRST), (2, "archived", SECOND), (3, "active", THIRD)]


def test_words_changed_where_nothing_records_it_are_kept_at_the_next_change(world):  # noqa: F811
    ada = world.agent(FIRST)
    ada.custom_persona_prompt = SECOND
    world.db.commit()
    world.db.execute(text("UPDATE agents SET custom_persona_prompt = 'By hand.' WHERE id = :id"), {"id": ada.id})
    world.db.commit()
    world.db.expire_all()

    ada.custom_persona_prompt = THIRD
    world.db.commit()

    history = world.persona_history(ada)
    assert said(history)[2:] == [(3, "archived", "By hand."), (4, "active", THIRD)]
    assert (history[2].change_note, history[3].from_version) == (OUTSIDE_HISTORY, 3)


def test_taking_the_persona_away_and_giving_it_back_are_changes(world):  # noqa: F811
    ada = world.agent(FIRST)
    ada.use_custom_persona = False
    world.db.commit()
    ada.use_custom_persona = True
    world.db.commit()
    assert said(world.persona_history(ada)) == [(1, "archived", FIRST), (2, "archived", ""), (3, "active", FIRST)]


def test_what_leaves_the_words_as_they_are_is_no_change(world):  # noqa: F811
    ada = world.agent(FIRST)
    ada.name, ada.custom_persona_prompt, ada.configuration = "Grace", f"  {FIRST}\n", {"a": 1}
    world.db.commit()
    assert world.persona_history(ada) == []
    assert len(world.audit("agent")) == 2, "the audit log still has the agent made and changed"


def test_a_change_that_is_rolled_back_leaves_no_version(world):  # noqa: F811
    ada = world.agent(FIRST)
    ada.custom_persona_prompt = SECOND
    world.db.flush()
    world.db.rollback()
    assert world.persona_history(ada) == [] and ada.custom_persona_prompt == FIRST


def test_the_history_goes_with_its_agent(world):  # noqa: F811
    ada = world.agent(FIRST)
    ada.custom_persona_prompt = SECOND
    world.db.commit()
    agent_id = ada.id
    world.db.execute(text("DELETE FROM agents WHERE id = :id"), {"id": agent_id})
    world.db.commit()
    assert world.history("agent_persona", agent_id) == []


# ── a persona of the workspace's own, and one every workspace shares ────────

def test_a_workspace_persona_changes_the_words_of_every_agent_that_speaks_with_it(world):  # noqa: F811
    warm = world.persona("Be warm.")
    ada, grace = world.agent(persona_id=warm.id), world.agent(name="Grace", persona_id=warm.id)
    joan = world.agent("My own words.", name="Joan", persona_id=warm.id)

    personas.update_workspace_persona(world.db, world.ws, warm.id, {"system_prompt": "Be very warm."})

    for agent in (ada, grace):
        assert said(world.persona_history(agent)) == [(1, "archived", "Be warm."), (2, "active", "Be very warm.")]
    assert world.persona_history(joan) == [], "its own words come first"


def test_giving_an_agent_another_persona_is_a_change(world):  # noqa: F811
    warm, cold = world.persona("Be warm."), world.persona("Be cool.")
    ada = world.agent(persona_id=warm.id)
    ada.persona_id = cold.id
    world.db.commit()
    assert said(world.persona_history(ada)) == [(1, "archived", "Be warm."), (2, "active", "Be cool.")]


def test_a_shared_personas_edit_is_the_installs_and_the_agents_next_change_records_it(world):  # noqa: F811
    shared = world.persona("Be warm.", shared=True)
    ada = world.agent(persona_id=shared.id)
    shared.system_prompt = "Be warm and quick."
    world.db.commit()
    assert world.persona_history(ada) == []

    ada.custom_persona_prompt, ada.use_custom_persona = FIRST, True
    world.db.commit()
    assert said(world.persona_history(ada)) == [(1, "archived", "Be warm and quick."), (2, "active", FIRST)]


# ── a Playbook's steps ──────────────────────────────────────────────────────

def test_a_changed_step_has_its_own_history_and_the_others_have_none(world):  # noqa: F811
    weekly = world.playbook("Read the orders.", "Write the note.")
    first, second = weekly.steps
    weekly.steps = [first, {**second, "prompt_template": "Write a short note."}]
    world.db.commit()

    assert world.step_history(weekly, "s1") == []
    history = world.step_history(weekly, "s2")
    assert said(history) == [(1, "archived", "Write the note."), (2, "active", "Write a short note.")]
    assert {(v.agent_id, v.playbook_id) for v in history} == {(None, weekly.id)}


def test_adding_moving_and_removing_steps_changes_no_words(world):  # noqa: F811
    weekly = world.playbook("Read the orders.", "Write the note.")
    first, second = weekly.steps
    weekly.steps = [{**second, "order": 1}, {**first, "order": 2}, step(3, "Send it.")]
    world.db.commit()
    weekly.steps = [row for row in weekly.steps if row["step_id"] != "s1"]
    world.db.commit()
    assert [world.step_history(weekly, key) for key in ("s1", "s2", "s3")] == [[], [], []]

    weekly.steps = [weekly.steps[0], step(3, "Send it today.")]
    world.db.commit()
    assert said(world.step_history(weekly, "s3")) == [(1, "archived", "Send it."), (2, "active", "Send it today.")]


def test_a_step_changed_by_the_playbooks_route_is_the_persons(world):  # noqa: F811
    ada = world.agent(FIRST)
    weekly = world.playbook("Read the orders.", agent=ada)
    saved = world.client.put(f"/api/workflow-recipes/{weekly.template_id}",
                             json={"steps": [step(1, "Read them all.", ada)]})
    assert saved.status_code == 200, saved.text
    now = world.step_history(weekly, "s1")[-1]
    assert (now.content, now.made_live_by) == ("Read them all.", world.owner.pk)


def test_a_step_stored_without_an_id_is_named_by_its_place(world):  # noqa: F811
    weekly = world.playbook("Read the orders.")
    weekly.steps = [{"prompt_template": "Read them.", "order": 1}]
    world.db.commit()
    weekly.steps = [{"prompt_template": "Read them all.", "order": 1}]
    world.db.commit()
    assert said(world.step_history(weekly, "step-1")) == [(1, "archived", "Read them."), (2, "active", "Read them all.")]
