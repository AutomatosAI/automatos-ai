"""PRD-287 US-405 (§4.7, R6): agents that cannot run, their fix, and the fallback named.

- ``GET /api/models/agents/cannot-run`` lists each agent of the caller's workspace that cannot run, with its
  model, a stable reason code and the sentence the saves and call checks already use, for all four reasons:
  ``not_callable`` (no key, no fallback), ``key_refused`` (D26, where the edition bills), ``retired``, and
  ``outside_limit``. Never a session agent, never another workspace's agent.
- An agent the OpenRouter fallback serves can run: it is not listed, and ``running_by_fallback`` says which
  provider serves it: "running through OpenRouter (no OpenAI key)".
- The fix is a callable provider's suggested model, offered only when the save would take it; a fix the save
  would refuse (a quarantine, the limit) is not offered. Auto's fix is judged for Auto's seat.
- ``POST /api/models/agents/move`` with ``to: "fix"`` applies it through the checked save; Auto's only for
  an owner or admin, through Auto's own save's check. An agent that can run is not moved.
- The read is bounded: the same statements for one agent as for four.

In-memory SQLite over the real tables and the real callable rule (``helpers_prd287_w4_moves``).
"""
from __future__ import annotations

import pytest

from config import config
from core.cli_runtime import CONFIG_RUNTIME_KEY, RUNTIME_CLI
from core.llm.auto_model_sync import SOURCE_KEY, WORKSPACE_CHOICE_SOURCE
from core.llm.model_refusals import unavailable_sentence
from core.llm.no_key import no_key_sentence
from core.llm.refused_key import refused_key_sentence
from services import agent_model_moves, model_limit
from tests.helpers_prd287_w3_read import add_model, add_row, add_workspace, install_key, own_key, statements
from tests.helpers_prd287_w4_limit import switch_on
from tests.helpers_prd287_w4_moves import (
    ANTHROPIC,
    CANNOT_RUN,
    GPT,
    MOVE,
    OPENAI,
    OPENROUTER,
    OTHER,
    SUGGESTED,
    add_agent,
    add_auto,
    as_role,
    client_for,
    model_config_of,
    moves_world,
    route_of,
)

GONE = "claude-gone"
SESSION = {CONFIG_RUNTIME_KEY: RUNTIME_CLI}
FIX = {"provider": ANTHROPIC, "provider_label": "Anthropic", "model_id": SUGGESTED, "display_name": SUGGESTED}


@pytest.fixture
def world(monkeypatch):
    built = moves_world(monkeypatch)
    yield built
    built.db.close()


def _read(world, **kwargs):
    answer = client_for(world.sessions, world.workspace, **kwargs).get(CANNOT_RUN)
    assert answer.status_code == 200, answer.text
    return answer.json()


def _reasons(body):
    return [(agent["name"], agent["reason"]["code"], agent["reason"]["message"]) for agent in body["agents"]]


# ── the four reasons ────────────────────────────────────────────────────────


def test_the_read_gives_each_reason_with_the_sentence_the_checks_use(world):
    own_key(world.db, world.workspace, ANTHROPIC)
    add_model(world.db, ANTHROPIC, GONE, status="deprecated")
    add_row(world.db, world.workspace, world.other)  # the limit's list: OTHER only
    switch_on(world.db, world.workspace)
    add_agent(world.db, world.workspace, "Writer", OPENAI, GPT)        # no OpenAI key, no fallback
    add_agent(world.db, world.workspace, "Old", ANTHROPIC, GONE)       # retired
    add_agent(world.db, world.workspace, "Wide", ANTHROPIC, SUGGESTED)  # off the list
    add_agent(world.db, world.workspace, "Fine", ANTHROPIC, OTHER)     # runs
    add_agent(world.db, world.workspace, "Session", OPENAI, GPT, configuration=SESSION)
    add_agent(world.db, add_workspace(world.db, name="Other"), "Elsewhere", OPENAI, GPT)

    body = _read(world)

    assert _reasons(body) == [
        ("Old", "retired", unavailable_sentence("Old", GONE)),
        ("Wide", "outside_limit", model_limit.outside_limit_sentence(ANTHROPIC, SUGGESTED)),
        ("Writer", "not_callable", no_key_sentence(OPENAI, GPT)),
    ]
    assert (body["total"], body["more"], body["limited"], body["running_by_fallback"]) == (3, 0, True, [])
    # The suggested model is outside the limit, so a save would refuse it: no fix is offered.
    assert [agent["fix"] for agent in body["agents"]] == [None, None, None]


def test_a_refused_key_is_its_own_reason_where_the_edition_bills(world, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    own_key(world.db, world.workspace, ANTHROPIC, check_status="refused")
    agent = add_agent(world.db, world.workspace, "Claude", ANTHROPIC, OTHER)

    body = _read(world)

    assert body["agents"] == [{
        "agent_id": agent.id, "name": "Claude", "provider": ANTHROPIC, "provider_label": "Anthropic",
        "model_id": OTHER, "is_auto": False,
        "reason": {"code": "key_refused", "message": refused_key_sentence(ANTHROPIC, "Own key")},
        "fix": None,  # no provider can be called
    }]


# ── the fallback is named, never listed ─────────────────────────────────────


def test_an_agent_the_fallback_serves_is_not_listed_and_says_what_serves_it(world, monkeypatch):
    install_key(monkeypatch, OPENROUTER)
    writer = add_agent(world.db, world.workspace, "Writer", OPENAI, GPT)

    body = _read(world)

    assert body["agents"] == [] and body["total"] == 0
    assert body["running_by_fallback"] == [{
        "agent_id": writer.id, "name": "Writer", "provider": OPENAI, "provider_label": "OpenAI", "model_id": GPT,
        "is_auto": False, "served_by": OPENROUTER, "served_by_label": "OpenRouter",
        "message": "running through OpenRouter (no OpenAI key)",
    }]


# ── the fix ─────────────────────────────────────────────────────────────────


def test_the_fix_is_a_callable_providers_suggested_model(world):
    own_key(world.db, world.workspace, ANTHROPIC)
    add_auto(world.db, world.workspace, OPENAI, GPT)
    add_agent(world.db, world.workspace, "Writer", OPENAI, GPT)

    body = _read(world)

    assert [(agent["name"], agent["is_auto"], agent["fix"]) for agent in body["agents"]] == [
        ("Auto", True, FIX), ("Writer", False, FIX)]


def test_a_fix_the_save_would_refuse_is_not_offered(world):
    own_key(world.db, world.workspace, ANTHROPIC)
    add_row(world.db, world.workspace, world.suggested, approval_status="quarantined")
    add_agent(world.db, world.workspace, "Writer", OPENAI, GPT)

    assert [agent["fix"] for agent in _read(world)["agents"]] == [None]


def _fix(world, ids, **kwargs):
    return client_for(world.sessions, world.workspace, **kwargs).post(MOVE, json={"agent_ids": ids, "to": "fix"})


def test_one_press_applies_the_fix_through_the_checked_save(world):
    own_key(world.db, world.workspace, ANTHROPIC)
    auto = add_auto(world.db, world.workspace, OPENAI, GPT)
    writer = add_agent(world.db, world.workspace, "Writer", OPENAI, GPT)
    fine = add_agent(world.db, world.workspace, "Fine", ANTHROPIC, OTHER)

    answer = _fix(world, [writer.id, fine.id, auto.id])

    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert [(agent["name"], agent["provider"], agent["model_id"]) for agent in body["moved"]] == [
        ("Writer", ANTHROPIC, SUGGESTED), ("Auto", ANTHROPIC, SUGGESTED)]
    assert body["not_moved"] == [{"agent_id": fine.id, "name": "Fine", "reason": agent_model_moves.CAN_RUN}]
    assert route_of(world.db, writer.id) == (ANTHROPIC, SUGGESTED)
    assert route_of(world.db, fine.id) == (ANTHROPIC, OTHER)
    assert model_config_of(world.db, auto.id)[SOURCE_KEY] == WORKSPACE_CHOICE_SOURCE
    assert _read(world)["agents"] == []


def test_autos_fix_needs_an_owner_or_admin(world, monkeypatch):
    own_key(world.db, world.workspace, ANTHROPIC)
    auto = add_auto(world.db, world.workspace, OPENAI, GPT)
    as_role(monkeypatch, "editor")

    answer = _fix(world, [auto.id], member=True)

    assert answer.status_code == 200, answer.text
    assert answer.json()["not_moved"] == [{"agent_id": auto.id, "name": "Auto",
                                           "reason": agent_model_moves.AUTO_NEEDS_MANAGER}]
    assert route_of(world.db, auto.id) == (OPENAI, GPT)


# ── bounded reads ───────────────────────────────────────────────────────────


def test_the_read_runs_the_same_statements_for_one_agent_as_for_four(world):
    own_key(world.db, world.workspace, ANTHROPIC)
    add_agent(world.db, world.workspace, "A1", OPENAI, GPT)
    seen = statements(world.sessions)
    _read(world)
    one = len(seen)
    for name in ("A2", "A3", "A4"):  # A2 runs on the workspace's key; A3 and A4 are on OpenAI, which has none
        add_agent(world.db, world.workspace, name, *((ANTHROPIC, OTHER) if name == "A2" else (OPENAI, GPT)))
    del seen[:]

    body = _read(world)

    assert body["total"] == 3 and len(seen) == one


# ── the routes ──────────────────────────────────────────────────────────────


def test_the_routes_are_plain_defs_registered_and_listed():
    import inspect
    import json
    from pathlib import Path

    import api.agent_model_moves as moves_api
    from router_manifest import MANIFEST_ROUTERS, RouterSpec

    assert not inspect.iscoroutinefunction(moves_api.agents_that_cannot_run)
    assert not inspect.iscoroutinefunction(moves_api.move_named_agents)
    assert RouterSpec("api.agent_model_moves") in MANIFEST_ROUTERS
    manifest = json.loads((Path(__file__).resolve().parents[1] / "reports" / "route-manifest.json").read_text())
    assert {"method": "GET", "path": CANNOT_RUN} in manifest["routes"]
    assert {"method": "POST", "path": MOVE} in manifest["routes"]
    assert manifest["route_count"] == len(manifest["routes"])


def test_a_viewer_reads_the_list(world, monkeypatch):
    add_agent(world.db, world.workspace, "Writer", OPENAI, GPT)
    as_role(monkeypatch, "viewer")

    assert [agent["name"] for agent in _read(world, member=True)["agents"]] == ["Writer"]
