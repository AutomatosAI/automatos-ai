"""PRD-287 US-401 (§4.5 item 5, D21, D23): the owner's limit, its routes, and nothing stops unseen.

- Read: the switch, the list and the workspace's default; an editor reads it and may not change it.
- Switching on: the list starts as the models the workspace had added, and no ``workspace_models`` row is
  written. Without the confirm nothing changes, and the preview names exactly the agents that would stop
  (by name and model; never a session agent, never another workspace's). The confirm moves them, when asked,
  through the ordinary checked save; one refused move changes nothing at all, and says which agent and why.
- The workspace's default (the model Auto runs on, else the install's) is the move's target only when it is
  on the list; when it is not, the preview says so and offers no move.
- Adding to the list and taking off it: an unknown model, or one not on the list, is refused with a plain
  sentence and nothing is written; taking a model off is a preview and a confirm, as switching on is.
- An editor is refused on every write. Every write touches the caller's workspace only.

In-memory SQLite over the real tables, the real callable rule and the real permission gate
(``helpers_prd287_w4_limit``).
"""
from __future__ import annotations

import pytest
from fastapi import HTTPException

import api.agent_model_config as agent_model_config
from core.cli_runtime import CONFIG_RUNTIME_KEY, RUNTIME_CLI
from core.llm.no_key import no_key_sentence
from core.models.core import Agent
from core.models.workspaces import Workspace
from services import model_limit
from services.model_limit_changes import MOVE_FAILED, NO_MOVE, NOTHING_CHANGED
from services.model_limit_list import NOT_IN_CATALOGUE, NOT_ON_LIST
from services.workspace_default_model import workspace_default_route
from tests.helpers_prd287_w3_read import add_model, add_row, add_workspace
from tests.helpers_prd287_w4_limit import (
    ANTHROPIC,
    IN,
    LIMIT,
    OPENROUTER,
    OUT,
    REMOVE,
    SWITCH,
    add_agent,
    add_auto,
    agent_route,
    as_editor,
    client_for,
    limit_world,
    switch_on,
    workspace_model_rows,
)

LABEL = "OpenRouter"


@pytest.fixture
def world(monkeypatch):
    built = limit_world(monkeypatch)
    yield built
    built.db.close()


def _owner(world):
    return client_for(world.sessions, world.workspace)


def _named(*agents):
    return [{"agent_id": agent.id, "name": agent.name, "provider": OPENROUTER, "model_id": OUT} for agent in agents]


def _route(model_id, provider=OPENROUTER):
    return {"provider": provider, "model_id": model_id}


def _limited(world, workspace=None):
    world.db.expire_all()
    return model_limit.is_limited(world.db, workspace or world.workspace)


# ── reading it ──────────────────────────────────────────────────────────────


def test_the_read_says_the_switch_the_list_and_the_default(world):
    answer = _owner(world).get(LIMIT)

    assert answer.status_code == 200, answer.text
    assert answer.json() == {
        "limited": False, "can_change": True,
        "models": [{"provider": OPENROUTER, "provider_label": LABEL, "model_id": IN, "display_name": IN}],
        "default": {"provider": OPENROUTER, "model_id": IN, "inside": True},
    }


def test_the_workspaces_default_is_the_model_auto_runs_on_else_the_installs(world, monkeypatch):
    fresh = add_workspace(world.db, name="Fresh")
    monkeypatch.setattr("core.llm.new_agent_model.default_route", lambda: (ANTHROPIC, "claude-x"))

    assert workspace_default_route(world.db, world.workspace) == (OPENROUTER, IN)
    assert workspace_default_route(world.db, fresh) == (ANTHROPIC, "claude-x")  # no Auto row yet


# ── switching on ────────────────────────────────────────────────────────────


def test_without_the_confirm_the_preview_names_exactly_the_agents_that_would_stop(world, monkeypatch):
    monkeypatch.setattr("core.llm.new_agent_model.default_route", lambda: (OPENROUTER, OUT))
    analyst = add_agent(world.db, world.workspace, "Analyst", OPENROUTER, OUT)
    blank = add_agent(world.db, world.workspace, "Blank", None, None)  # runs on the install's default
    add_agent(world.db, world.workspace, "Writer", OPENROUTER, IN)
    add_agent(world.db, world.workspace, "Session", OPENROUTER, OUT, configuration={CONFIG_RUNTIME_KEY: RUNTIME_CLI})
    other = add_workspace(world.db, name="Other")
    add_agent(world.db, other, "Elsewhere", OPENROUTER, OUT)
    rows = workspace_model_rows(world.db, world.workspace)

    answer = _owner(world).put(SWITCH, json={"limited": True})

    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert body["done"] is False and body["moved"] == []
    assert body["preview"] == {"would_stop": _named(analyst, blank),
                               "default": {"provider": OPENROUTER, "model_id": IN, "inside": True},
                               "move_offered": True, "no_move_reason": None}
    assert (_limited(world), body["limit"]["limited"]) == (False, False)
    assert workspace_model_rows(world.db, world.workspace) == rows
    assert agent_route(world.db, analyst.id) == (OPENROUTER, OUT)


def test_switched_on_the_list_is_what_the_workspace_had_added_and_no_row_is_written(world):
    add_row(world.db, world.workspace, world.off_list, active=False)  # added once, then taken off
    analyst = add_agent(world.db, world.workspace, "Analyst", OPENROUTER, OUT)
    rows = workspace_model_rows(world.db, world.workspace)

    answer = _owner(world).put(SWITCH, json={"limited": True, "confirm": True})

    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert (body["done"], body["moved"], body["preview"]["would_stop"]) == (True, [], _named(analyst))
    assert body["limit"]["limited"] is True and [m["model_id"] for m in body["limit"]["models"]] == [IN]
    assert _limited(world) is True
    assert workspace_model_rows(world.db, world.workspace) == rows
    assert agent_route(world.db, analyst.id) == (OPENROUTER, OUT)  # it now stops: the owner saw it first


def test_the_confirm_moves_them_to_the_default_through_the_checked_save(world):
    analyst = add_agent(world.db, world.workspace, "Analyst", OPENROUTER, OUT)

    answer = _owner(world).put(SWITCH, json={"limited": True, "confirm": True, "move_agents": True})

    assert answer.status_code == 200, answer.text
    assert answer.json()["moved"] == [{"agent_id": analyst.id, "name": "Analyst", "provider": OPENROUTER,
                                       "model_id": IN}]
    assert _limited(world) is True
    assert agent_route(world.db, analyst.id) == (OPENROUTER, IN)


def test_a_move_the_checked_save_refuses_changes_nothing_and_says_which_and_why(world):
    claude = add_model(world.db, ANTHROPIC, "claude-in")
    add_row(world.db, world.workspace, claude)
    world.db.query(Agent).filter(Agent.slug == f"auto-{world.workspace}").update(
        {"model_config": {"provider": ANTHROPIC, "model_id": "claude-in"}})  # the default: no Anthropic key
    world.db.commit()
    analyst = add_agent(world.db, world.workspace, "Analyst", OPENROUTER, OUT)

    answer = _owner(world).put(SWITCH, json={"limited": True, "confirm": True, "move_agents": True})

    reason = MOVE_FAILED.format(name="Analyst", model="claude-in", reason=no_key_sentence(ANTHROPIC, "claude-in"))
    assert (answer.status_code, answer.json()["detail"]) == (409, NOTHING_CHANGED.format(reason=reason))
    assert _limited(world) is False
    assert agent_route(world.db, analyst.id) == (OPENROUTER, OUT)


def test_one_refused_move_undoes_the_moves_before_it(world, monkeypatch):
    alpha = add_agent(world.db, world.workspace, "Alpha", OPENROUTER, OUT)
    beta = add_agent(world.db, world.workspace, "Beta", OPENROUTER, OUT)
    real = agent_model_config.checked_model_config

    def refuses_beta(db, workspace_id, agent, body):
        if agent.name == "Beta":
            raise HTTPException(status_code=422, detail="made-up refusal")
        return real(db, workspace_id, agent, body)

    monkeypatch.setattr(agent_model_config, "checked_model_config", refuses_beta)

    answer = _owner(world).put(SWITCH, json={"limited": True, "confirm": True, "move_agents": True})

    reason = MOVE_FAILED.format(name="Beta", model=IN, reason="made-up refusal")
    assert (answer.status_code, answer.json()["detail"]) == (409, NOTHING_CHANGED.format(reason=reason))
    assert _limited(world) is False
    assert (agent_route(world.db, alpha.id), agent_route(world.db, beta.id)) == ((OPENROUTER, OUT), (OPENROUTER, OUT))


def test_a_default_off_the_list_is_not_offered_as_the_move(world):
    world.db.query(Agent).filter(Agent.slug == f"auto-{world.workspace}").update(
        {"model_config": {"provider": OPENROUTER, "model_id": OUT}})
    world.db.commit()
    analyst = add_agent(world.db, world.workspace, "Analyst", OPENROUTER, OUT)
    no_move = NO_MOVE.format(model=OUT, provider=LABEL)

    preview = _owner(world).put(SWITCH, json={"limited": True}).json()["preview"]
    refused = _owner(world).put(SWITCH, json={"limited": True, "confirm": True, "move_agents": True})

    assert [agent["name"] for agent in preview["would_stop"]] == ["Analyst", "Auto"]  # Auto stops too
    assert (preview["default"]["inside"], preview["move_offered"], preview["no_move_reason"]) == (
        False, False, no_move)
    assert (refused.status_code, refused.json()["detail"]) == (409, NOTHING_CHANGED.format(reason=no_move))
    assert _limited(world) is False and agent_route(world.db, analyst.id) == (OPENROUTER, OUT)


def test_switching_off_stops_nobody(world):
    switch_on(world.db, world.workspace)
    add_agent(world.db, world.workspace, "Analyst", OPENROUTER, OUT)

    answer = _owner(world).put(SWITCH, json={"limited": False, "confirm": True})

    assert answer.json()["preview"]["would_stop"] == [] and _limited(world) is False


# ── the list ────────────────────────────────────────────────────────────────


def test_adding_puts_a_model_on_the_list(world):
    answer = _owner(world).post(LIMIT, json={"models": [_route(OUT), _route(OUT)]})

    assert answer.status_code == 200, answer.text
    assert [model["model_id"] for model in answer.json()["models"]] == [IN, OUT]
    assert workspace_model_rows(world.db, world.workspace) == sorted(
        [(world.on_list.id, True), (world.off_list.id, True)])


@pytest.mark.parametrize("body", [
    {"models": [_route(OUT), _route("claude-none", ANTHROPIC)]},
    {"models": [_route("claude-none", ANTHROPIC)]},
])
def test_an_unknown_model_is_refused_and_nothing_is_added(world, body):
    rows = workspace_model_rows(world.db, world.workspace)

    answer = _owner(world).post(LIMIT, json=body)

    assert (answer.status_code, answer.json()["detail"]) == (
        422, NOT_IN_CATALOGUE.format(model="claude-none", provider="Anthropic"))
    assert workspace_model_rows(world.db, world.workspace) == rows


@pytest.mark.parametrize("body", [{"models": []}, {"models": [{"provider": OPENROUTER}]}, {"models": [], "x": 1}])
def test_a_body_out_of_shape_is_refused(world, body):
    assert _owner(world).post(LIMIT, json=body).status_code == 422


def test_taking_a_model_off_is_a_preview_then_a_confirm(world):
    switch_on(world.db, world.workspace)
    add_row(world.db, world.workspace, world.off_list)
    analyst = add_agent(world.db, world.workspace, "Analyst", OPENROUTER, OUT)
    rows = workspace_model_rows(world.db, world.workspace)

    preview = _owner(world).post(REMOVE, json={"models": [_route(OUT)]})
    assert preview.status_code == 200, preview.text
    assert (preview.json()["done"], preview.json()["preview"]["would_stop"]) == (False, _named(analyst))
    assert workspace_model_rows(world.db, world.workspace) == rows

    done = _owner(world).post(REMOVE, json={"models": [_route(OUT)], "confirm": True, "move_agents": True})
    assert done.status_code == 200, done.text
    assert [model["model_id"] for model in done.json()["limit"]["models"]] == [IN]
    assert workspace_model_rows(world.db, world.workspace) == sorted(
        [(world.on_list.id, True), (world.off_list.id, False)])  # made inactive, kept
    assert agent_route(world.db, analyst.id) == (OPENROUTER, IN)


def test_taking_the_default_off_offers_no_move(world):
    switch_on(world.db, world.workspace)

    preview = _owner(world).post(REMOVE, json={"models": [_route(IN)]}).json()["preview"]

    assert [agent["name"] for agent in preview["would_stop"]] == ["Auto"]
    assert (preview["move_offered"], preview["no_move_reason"]) == (False, NO_MOVE.format(model=IN, provider=LABEL))


def test_with_the_limit_off_taking_a_model_off_stops_nobody(world):
    add_agent(world.db, world.workspace, "Writer", OPENROUTER, IN)

    answer = _owner(world).post(REMOVE, json={"models": [_route(IN)], "confirm": True})

    assert answer.json()["preview"]["would_stop"] == []
    assert workspace_model_rows(world.db, world.workspace) == [(world.on_list.id, False)]


def test_a_model_not_on_the_list_is_refused(world):
    answer = _owner(world).post(REMOVE, json={"models": [_route(OUT)], "confirm": True})

    assert (answer.status_code, answer.json()["detail"]) == (422, NOT_ON_LIST.format(model=OUT, provider=LABEL))


# ── who may change it ───────────────────────────────────────────────────────


def test_an_editor_reads_the_state_and_is_refused_on_every_write(world, monkeypatch):
    as_editor(monkeypatch)
    switch_on(world.db, world.workspace)
    add_agent(world.db, world.workspace, "Analyst", OPENROUTER, OUT)
    editor = client_for(world.sessions, world.workspace, editor=True)
    rows = workspace_model_rows(world.db, world.workspace)

    read = editor.get(LIMIT)
    writes = [
        editor.put(SWITCH, json={"limited": False}),
        editor.put(SWITCH, json={"limited": False, "confirm": True}),
        editor.post(LIMIT, json={"models": [_route(OUT)]}),
        editor.post(REMOVE, json={"models": [_route(IN)]}),
        editor.post(REMOVE, json={"models": [_route(IN)], "confirm": True}),
    ]

    assert read.status_code == 200 and (read.json()["limited"], read.json()["can_change"]) == (True, False)
    assert [answer.status_code for answer in writes] == [403] * len(writes)
    assert _limited(world) is True and workspace_model_rows(world.db, world.workspace) == rows


# ── one workspace only ──────────────────────────────────────────────────────


def test_another_workspace_is_untouched(world):
    other = add_workspace(world.db, name="Other")
    add_row(world.db, other, world.off_list)
    add_auto(world.db, other, OPENROUTER, OUT)
    theirs = add_agent(world.db, other, "Analyst", OPENROUTER, OUT)
    ours = add_agent(world.db, world.workspace, "Analyst", OPENROUTER, OUT)
    owner = _owner(world)

    switched = owner.put(SWITCH, json={"limited": True, "confirm": True, "move_agents": True})
    refused = owner.post(REMOVE, json={"models": [_route(OUT)], "confirm": True})  # on their list, not ours
    owner.post(REMOVE, json={"models": [_route(IN)], "confirm": True})

    assert switched.json()["preview"]["would_stop"] == _named(ours)
    assert refused.status_code == 422
    assert agent_route(world.db, ours.id) == (OPENROUTER, IN)
    assert agent_route(world.db, theirs.id) == (OPENROUTER, OUT)
    assert _limited(world, other) is False
    assert workspace_model_rows(world.db, other) == [(world.off_list.id, True)]
    assert (world.db.get(Workspace, other).settings or {}).get(model_limit.LIMIT_SETTING) is None
