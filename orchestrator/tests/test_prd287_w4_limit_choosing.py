"""PRD-287 US-401 (§4.5 item 5, D2): the owner's limit decides what can be CHOSEN.

- Off, which is the default, no read of ``workspace_models`` decides a choice: the catalogue's only read of
  that table is the page's rows Wave 3 already read (``is_installed`` and the quarantine), the saves' limit
  rule reads the switch alone, and a model the workspace never added is choosable.
- On, the catalogue lists only the list for ``auto`` and ``agent`` (and counts only it), and for ``list``
  shows every model with those off the list not choosable, with the reason; the answer says it is limited.
- On, the two model saves and Auto's tools refuse a model off the list with the reason; a save that keeps
  the agent's (or Auto's) current model still passes.
- A row's quarantine and the install lock still apply first; another workspace's limit changes nothing here.

In-memory SQLite over the real tables, the real callable rule (``helpers_prd287_w4_limit``).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from config import config
from core.llm.model_policy_install import check_install_chat_model
from modules.tools.discovery.handlers_agents import create_agent, update_agent
from services import model_limit
from tests.helpers_prd287_w3_read import add_model, add_row, add_workspace, by_id, catalog, routes, statements
from tests.helpers_prd287_w4_limit import IN, OPENROUTER, OUT, add_agent, limit_world, switch_on

OUTSIDE = model_limit.outside_limit_sentence(OPENROUTER, OUT)


@pytest.fixture
def world(monkeypatch):
    built = limit_world(monkeypatch)
    yield built
    built.db.close()


def _agent(provider, model_id, name="Analyst"):
    return SimpleNamespace(name=name, is_system_agent=False,
                           model_config={"provider": provider, "model_id": model_id, "temperature": 0.2})


def _save_agent(world, agent, model_id, workspace=None):
    from api.agent_model_config import checked_model_config

    return checked_model_config(world.db, workspace or world.workspace, agent,
                                {"provider": OPENROUTER, "model_id": model_id, "temperature": 0.9})


def _save_auto(world, model_id):
    from api.orchestrator_model_check import validate_orchestrator_model

    validate_orchestrator_model(world.db, world.workspace, {"provider": OPENROUTER, "model_id": model_id})


# ── off, the default ────────────────────────────────────────────────────────


def test_off_by_default_and_the_answer_says_so(world):
    assert model_limit.is_limited(world.db, world.workspace) is False
    answer = catalog(world.sessions, world.workspace, purpose="agent")
    assert answer["limited"] is False
    assert by_id(answer)[OUT]["choosable"] is True  # never added, still choosable


@pytest.mark.parametrize("purpose", ["auto", "agent", "list"])
def test_off_the_catalogue_reads_no_workspace_models_but_the_pages_rows(world, purpose):
    seen = statements(world.sessions)

    catalog(world.sessions, world.workspace, purpose=purpose)

    naming = [statement for statement in seen if "workspace_models" in statement]
    assert len(naming) == 1 and "workspace_models.approval_status" in naming[0]  # Wave 3's page rows


def test_off_the_saves_limit_rule_reads_the_switch_alone(world):
    seen = statements(world.sessions)

    assert model_limit.refusal(world.db, world.workspace, OPENROUTER, OUT) is None

    assert len(seen) == 1 and "workspaces" in seen[0] and "workspace_models" not in seen[0]


def test_off_a_save_and_auto_take_a_model_never_added(world):
    assert _save_agent(world, _agent(OPENROUTER, IN), OUT)["model_id"] == OUT
    _save_auto(world, OUT)


# ── on: the catalogue ───────────────────────────────────────────────────────


@pytest.mark.parametrize("purpose", ["auto", "agent"])
def test_on_for_auto_and_an_agent_only_the_list_is_listed_and_counted(world, purpose):
    switch_on(world.db, world.workspace)

    answer = catalog(world.sessions, world.workspace, purpose=purpose)

    assert routes(answer) == [(OPENROUTER, IN)]
    assert (answer["total"], answer["providers"], answer["limited"]) == (1, {OPENROUTER: 1}, True)
    groups = {group["provider"]: group for group in answer["provider_groups"]}
    assert groups[OPENROUTER]["model_count"] == 1


def test_on_a_list_shows_every_model_and_marks_those_off_it(world):
    switch_on(world.db, world.workspace)

    answer = catalog(world.sessions, world.workspace, purpose="list")
    models = by_id(answer)

    assert sorted(models) == [IN, OUT] and answer["limited"] is True
    assert models[IN]["choosable"] is True
    assert (models[OUT]["callable"], models[OUT]["choosable"]) == (True, False)
    assert models[OUT]["not_choosable_reason"] == {"code": "outside_limit", "message": OUTSIDE}


def test_on_an_inactive_row_is_off_the_list(world):
    add_row(world.db, world.workspace, world.off_list, active=False)
    switch_on(world.db, world.workspace)

    assert routes(catalog(world.sessions, world.workspace, purpose="agent")) == [(OPENROUTER, IN)]


def test_on_still_no_query_per_model(world):
    switch_on(world.db, world.workspace)
    for number in range(4):
        add_row(world.db, world.workspace, add_model(world.db, OPENROUTER, f"vendor/more-{number}"))

    def statements_for_a_page(limit, purpose):
        seen = statements(world.sessions)
        catalog(world.sessions, world.workspace, purpose=purpose, limit=limit)
        return len(seen)

    for purpose in ("agent", "list"):
        assert statements_for_a_page(5, purpose) == statements_for_a_page(1, purpose)


# ── on: the saves and Auto's tools ──────────────────────────────────────────


def test_on_an_agent_moved_off_the_list_is_refused_with_the_reason(world):
    switch_on(world.db, world.workspace)

    with pytest.raises(HTTPException) as refused:
        _save_agent(world, _agent(OPENROUTER, IN), OUT)

    assert (refused.value.status_code, refused.value.detail) == (422, OUTSIDE)
    assert _save_agent(world, _agent(OPENROUTER, OUT), IN)["model_id"] == IN  # onto the list: passes


def test_on_a_save_that_keeps_the_agents_model_still_passes(world):
    switch_on(world.db, world.workspace)

    saved = _save_agent(world, _agent(OPENROUTER, OUT), OUT)

    assert (saved["model_id"], saved["temperature"]) == (OUT, 0.9)


def test_on_auto_moved_off_the_list_is_refused_and_keeping_it_passes(world):
    switch_on(world.db, world.workspace)

    with pytest.raises(HTTPException) as refused:
        _save_auto(world, OUT)
    assert (refused.value.status_code, refused.value.detail) == (422, OUTSIDE)
    _save_auto(world, IN)  # Auto's own model: its other settings can still be saved


def test_on_autos_tool_refuses_to_move_an_agent_off_the_list_and_lets_it_keep_its_model(world):
    switch_on(world.db, world.workspace)
    agent = add_agent(world.db, world.workspace, "Analyst", OPENROUTER, OUT)

    moved = asyncio.run(update_agent(world.db, world.workspace, {"agent_id": agent.id, "model_id": OUT,
                                                                 "temperature": 0.4}))
    assert moved["success"] is True  # keeps the model it holds

    other = add_agent(world.db, world.workspace, "Writer", OPENROUTER, IN)
    refused = asyncio.run(update_agent(world.db, world.workspace, {"agent_id": other.id, "model_id": OUT}))
    assert refused == {"success": False, "error": OUTSIDE}
    world.db.expire_all()
    assert other.model_config["model_id"] == IN


def test_on_autos_tool_creates_no_agent_on_a_model_off_the_list(world):
    switch_on(world.db, world.workspace)

    refused = asyncio.run(create_agent(world.db, world.workspace, {"name": "Scout", "model_id": OUT}))
    made = asyncio.run(create_agent(world.db, world.workspace, {"name": "Scribe", "model_id": IN}))

    assert refused == {"success": False, "error": OUTSIDE}
    assert (made["success"], made["agent"]["model_id"]) == (True, IN)


# ── what applies first; other workspaces ────────────────────────────────────


def test_a_quarantine_still_blocks_first(world):
    switch_on(world.db, world.workspace)
    add_row(world.db, world.workspace, world.off_list, approval_status="quarantined", active=False)

    reason = by_id(catalog(world.sessions, world.workspace, purpose="list"))[OUT]["not_choosable_reason"]

    assert reason["code"] == "quarantined"  # off the list too, but the quarantine is the first rule
    with pytest.raises(HTTPException) as refused:
        _save_agent(world, _agent(OPENROUTER, IN), OUT)
    assert refused.value.detail.startswith("Model rejected:") and refused.value.detail != OUTSIDE


def test_the_install_lock_still_applies_first(world, monkeypatch):
    switch_on(world.db, world.workspace)
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "own_server")
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", "locked-one")
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", "locked-one")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "http://model-server:8000/v1")
    from api.agent_model_config import checked_model_config

    with pytest.raises(HTTPException) as refused:
        checked_model_config(world.db, world.workspace, _agent(OPENROUTER, OUT),
                             {"provider": OPENROUTER, "model_id": OUT})

    assert refused.value.detail == f"Model rejected: {check_install_chat_model(OPENROUTER, OUT)[1]}"


def test_another_workspaces_limit_changes_nothing_here(world):
    other = add_workspace(world.db, name="Other")
    switch_on(world.db, other)

    assert catalog(world.sessions, world.workspace, purpose="agent")["limited"] is False
    assert sorted(by_id(catalog(world.sessions, world.workspace, purpose="agent"))) == [IN, OUT]
    assert _save_agent(world, _agent(OPENROUTER, IN), OUT)["model_id"] == OUT
    # and the limited one sees its own empty list: nothing it may list for an agent
    assert catalog(world.sessions, other, purpose="agent")["models"] == []
    with pytest.raises(HTTPException):
        _save_agent(world, _agent(OPENROUTER, IN), OUT, workspace=other)
