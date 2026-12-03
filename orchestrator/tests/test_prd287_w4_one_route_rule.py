"""PRD-287 US-401, US-405: one rule for "the model an agent runs on".

An agent is on a model of its own only when its ``model_config`` names BOTH a model id and a provider, as
the agent factory reads it; else it runs on the install's default. The cannot-run read and the limit's
preview both ask ``workspace_default_model.agent_runs_on``, and read the install's default once.
"""
from __future__ import annotations

import pytest

from services import agents_cannot_run, model_limit, model_limit_changes
from services.workspace_default_model import agent_runs_on, runs_on_own_model
from tests.helpers_prd287_w3_read import add_row
from tests.helpers_prd287_w4_limit import switch_on
from tests.helpers_prd287_w4_moves import ANTHROPIC, GPT, OPENAI, OTHER, add_agent, moves_world

DEFAULT = (OPENAI, GPT)


@pytest.fixture
def world(monkeypatch):
    built = moves_world(monkeypatch)
    yield built
    built.db.close()


def _half(world, name):
    """An agent that names a model id and no provider."""
    agent = add_agent(world.db, world.workspace, name, None, OTHER)
    agent.model_config = {"model_id": OTHER}
    world.db.commit()
    return agent


def test_both_keys_are_needed_for_a_model_of_its_own():
    assert runs_on_own_model({"provider": ANTHROPIC, "model_id": OTHER}) is True
    assert runs_on_own_model({"model_id": OTHER}) is False
    assert runs_on_own_model({"provider": ANTHROPIC}) is False
    assert runs_on_own_model(None) is False
    assert agent_runs_on({"model_id": OTHER}, DEFAULT) == DEFAULT
    assert agent_runs_on({"provider": ANTHROPIC, "model_id": OTHER}, DEFAULT) == (ANTHROPIC, OTHER)


def test_the_cannot_run_read_judges_a_model_id_with_no_provider_on_the_default(world):
    _half(world, "Half")

    _read, states = agents_cannot_run.judge_agents(world.db, world.workspace)

    assert [(s.agent.provider, s.agent.model_id) for s in states] == [DEFAULT]


def test_the_limits_preview_judges_a_model_id_with_no_provider_on_the_default(world):
    add_row(world.db, world.workspace, world.other)  # the list: OTHER only
    switch_on(world.db, world.workspace)
    half = _half(world, "Half")
    allowed = model_limit.allowed_routes(model_limit.listed_routes(world.db, world.workspace))

    stopping = model_limit_changes.stopping_agents(world.db, world.workspace, allowed)

    assert [(agent.id, named.provider, named.model_id) for agent, named in stopping] == [(half.id, *DEFAULT)]


def test_the_install_default_is_read_once_for_many_agents(world, monkeypatch):
    for name in ("A1", "A2", "A3"):
        add_agent(world.db, world.workspace, name, None, None)
    reads = []
    monkeypatch.setattr("core.llm.new_agent_model.default_route", lambda: reads.append(1) or DEFAULT)
    allowed = model_limit.allowed_routes(frozenset({(ANTHROPIC, OTHER)}))

    model_limit_changes.stopping_agents(world.db, world.workspace, allowed)
    assert len(reads) == 1
    del reads[:]
    agents_cannot_run.judge_agents(world.db, world.workspace)
    assert len(reads) == 1
