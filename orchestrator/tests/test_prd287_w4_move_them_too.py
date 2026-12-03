"""PRD-287 US-403 (§4.6, R15, D9): "Move them too".

- A passing key's answer names the workspace's agents whose model still cannot be called (id, name, model,
  provider, reason): never Auto (its move is ``auto_move``), never a session agent, never another
  workspace's; at most ``AGENTS_LISTED_MAX``, and the answer says how many more.
- ``POST /api/models/agents/move`` with ``to: "default"`` moves each named agent of the caller's workspace to
  the workspace's default, the model Auto runs on (D23), through the ordinary checked save. An agent the save
  refuses is left as it was and named with the save's reason; an id from another workspace is answered "not
  found" and nothing changes for it; a session agent is never moved.
- Moving needs what the agent model save needs (``agents:update``): a viewer is refused, and nothing moves.

In-memory SQLite over the real tables and the real callable rule (``helpers_prd287_w4_moves``).
"""
from __future__ import annotations

import pytest

from core.cli_runtime import CONFIG_RUNTIME_KEY, RUNTIME_CLI
from core.llm.no_key import no_key_sentence
from services import agent_model_moves, key_follow_up
from services.agents_cannot_run import REASON_NOT_CALLABLE
from tests.helpers_prd287_w3_read import add_row, add_workspace, own_key
from tests.helpers_prd287_w4_moves import (
    ANTHROPIC,
    GPT,
    KEY,
    KEYS,
    MOVE,
    OPENAI,
    OTHER,
    SUGGESTED,
    add_agent,
    add_auto,
    as_role,
    client_for,
    key_check_passes,
    moves_world,
    route_of,
)

SESSION = {CONFIG_RUNTIME_KEY: RUNTIME_CLI}


@pytest.fixture
def world(monkeypatch):
    built = moves_world(monkeypatch)
    yield built
    built.db.close()


def _listed(offer):
    return [(state.agent.name, state.agent.provider, state.agent.model_id, state.reason.code)
            for state in offer.agents]


# ── the key's answer names them ─────────────────────────────────────────────


def test_the_answer_names_the_agents_whose_model_cannot_be_called(world):
    add_auto(world.db, world.workspace, OPENAI, GPT)
    writer = add_agent(world.db, world.workspace, "Writer", OPENAI, GPT)
    add_agent(world.db, world.workspace, "Reader", ANTHROPIC, OTHER)          # runs on the new key
    blank = add_agent(world.db, world.workspace, "Blank", None, None)          # runs on the install's default
    add_agent(world.db, world.workspace, "Session", OPENAI, GPT, configuration=SESSION)
    other = add_workspace(world.db, name="Other")
    add_agent(world.db, other, "Elsewhere", OPENAI, GPT)
    own_key(world.db, world.workspace, ANTHROPIC)

    follow_up = key_follow_up.after_a_passing_key(world.db, world.workspace, ANTHROPIC)

    offer = follow_up.agents_to_move
    assert _listed(offer) == [("Blank", OPENAI, GPT, REASON_NOT_CALLABLE), ("Writer", OPENAI, GPT, REASON_NOT_CALLABLE)]
    assert [state.agent.agent_id for state in offer.agents] == [blank.id, writer.id]
    assert offer.agents[1].reason.message == no_key_sentence(OPENAI, GPT)
    assert (offer.total, offer.more, offer.error) == (2, 0, None)
    assert follow_up.auto_move.moved is True  # Auto is in auto_move, never in the list


def test_the_list_is_bounded_and_says_how_many_more(world, monkeypatch):
    monkeypatch.setattr(key_follow_up, "AGENTS_LISTED_MAX", 1)
    for name in ("Ann", "Bea", "Cy"):
        add_agent(world.db, world.workspace, name, OPENAI, GPT)
    own_key(world.db, world.workspace, ANTHROPIC)

    offer = key_follow_up.agents_to_offer(world.db, world.workspace)

    assert [state.agent.name for state in offer.agents] == ["Ann"]
    assert (offer.total, offer.more) == (3, 2)


def test_the_saves_answer_carries_the_list_with_its_reason(world, monkeypatch):
    key_check_passes(monkeypatch)
    add_auto(world.db, world.workspace, OPENAI, GPT)
    writer = add_agent(world.db, world.workspace, "Writer", OPENAI, GPT)

    answer = client_for(world.sessions, world.workspace).post(KEYS, json={"provider": ANTHROPIC, "api_key": KEY})

    assert answer.status_code == 201, answer.text
    assert answer.json()["agents_to_move"] == {
        "agents": [{"agent_id": writer.id, "name": "Writer", "provider": OPENAI, "provider_label": "OpenAI",
                    "model_id": GPT, "is_auto": False,
                    "reason": {"code": REASON_NOT_CALLABLE, "message": no_key_sentence(OPENAI, GPT)}}],
        "total": 1, "more": 0, "listed_max": key_follow_up.AGENTS_LISTED_MAX, "error": None,
    }


# ── one press moves them, through the checked save ──────────────────────────


def _move(world, ids, **kwargs):
    return client_for(world.sessions, world.workspace, **kwargs).post(MOVE, json={"agent_ids": ids, "to": "default"})


def test_move_them_too_moves_only_the_callers_agents_to_the_default(world):
    add_auto(world.db, world.workspace, ANTHROPIC, SUGGESTED)
    own_key(world.db, world.workspace, ANTHROPIC)
    writer = add_agent(world.db, world.workspace, "Writer", OPENAI, GPT)
    session = add_agent(world.db, world.workspace, "Session", OPENAI, GPT, configuration=SESSION)
    other = add_workspace(world.db, name="Other")
    theirs = add_agent(world.db, other, "Elsewhere", OPENAI, GPT)

    answer = _move(world, [writer.id, theirs.id, session.id])

    assert answer.status_code == 200, answer.text
    assert answer.json() == {
        "moved": [{"agent_id": writer.id, "name": "Writer", "provider": ANTHROPIC, "provider_label": "Anthropic",
                   "model_id": SUGGESTED}],
        "not_moved": [{"agent_id": theirs.id, "name": None, "reason": agent_model_moves.NOT_FOUND},
                      {"agent_id": session.id, "name": "Session", "reason": agent_model_moves.SESSION_AGENT}],
    }
    assert route_of(world.db, writer.id) == (ANTHROPIC, SUGGESTED)
    assert route_of(world.db, theirs.id) == (OPENAI, GPT)
    assert route_of(world.db, session.id) == (OPENAI, GPT)


def test_an_agent_the_save_refuses_is_left_and_named_with_the_saves_reason(world):
    auto_id = add_auto(world.db, world.workspace, ANTHROPIC, SUGGESTED).id
    own_key(world.db, world.workspace, ANTHROPIC)
    add_row(world.db, world.workspace, world.suggested, approval_status="quarantined")  # the save refuses it
    writer = add_agent(world.db, world.workspace, "Writer", OPENAI, GPT)

    answer = _move(world, [writer.id, auto_id])

    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert body["moved"] == []
    refused, auto = body["not_moved"]
    assert (refused["agent_id"], refused["name"]) == (writer.id, "Writer")
    assert refused["reason"].startswith("Model rejected")
    assert auto == {"agent_id": auto_id, "name": "Auto", "reason": agent_model_moves.AUTO_IS_THE_DEFAULT}
    assert route_of(world.db, writer.id) == (OPENAI, GPT)


def test_a_viewer_cannot_move_agents(world, monkeypatch):
    add_auto(world.db, world.workspace, ANTHROPIC, SUGGESTED)
    own_key(world.db, world.workspace, ANTHROPIC)
    writer = add_agent(world.db, world.workspace, "Writer", OPENAI, GPT)
    as_role(monkeypatch, "viewer")

    answer = _move(world, [writer.id], member=True)

    assert answer.status_code == 403
    assert route_of(world.db, writer.id) == (OPENAI, GPT)


def test_a_refused_agent_keeps_nothing_its_lookup_began_and_a_moved_one_is_saved(world, monkeypatch):
    from core.models.core import LLMModel
    from services import model_limit_changes

    add_auto(world.db, world.workspace, ANTHROPIC, SUGGESTED)
    own_key(world.db, world.workspace, ANTHROPIC)
    refused = add_agent(world.db, world.workspace, "Refused", OPENAI, GPT)
    moved = add_agent(world.db, world.workspace, "Moved", OPENAI, GPT)
    real = model_limit_changes.move_agent

    def lookup_then_refuse(db, workspace_id, agent, provider, model_id):
        if agent.id != refused.id:
            return real(db, workspace_id, agent, provider, model_id)
        db.add(LLMModel(provider=provider, serving_provider=provider, model_id="made-on-the-way",
                        display_name="made-on-the-way", context_window=8_192, max_output_tokens=1_024,
                        input_cost_per_1k_tokens=0.001, output_cost_per_1k_tokens=0.002, status="active"))
        db.flush()  # a row a refused lookup made
        raise model_limit_changes.MoveRefused("no", reason="no")

    monkeypatch.setattr(agent_model_moves, "move_agent", lookup_then_refuse)
    rows = world.db.query(LLMModel).count()

    answer = _move(world, [refused.id, moved.id])

    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert [item["agent_id"] for item in body["moved"]] == [moved.id]
    assert body["not_moved"] == [{"agent_id": refused.id, "name": "Refused", "reason": "no"}]
    assert route_of(world.db, moved.id) == (ANTHROPIC, SUGGESTED)
    assert route_of(world.db, refused.id) == (OPENAI, GPT)
    assert world.db.query(LLMModel).count() == rows
