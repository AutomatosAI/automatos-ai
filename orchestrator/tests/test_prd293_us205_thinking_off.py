"""PRD-293 US-205: Auto's thinking level is off unless a workspace chooses one (D23).

* Every default is ``off``: the orchestrator route's defaults (a new workspace reads off), a newly
  seeded Auto row, and the chat's settings loader. Activation sends nothing for a newly seeded Auto.
* The route takes the dial's four levels and no other: ``minimal`` is refused.
* The revision ``prd293_w2_thinking_off_20261205`` turns every stored level, in a workspace's settings
  and in an agent's configuration, to ``off``, keeps every other key, leaves a row with no level as it
  is, and changes nothing on a second run. Its updates use bound parameters; the downgrade does nothing.

The revision's parent (``prd293_w1_spend_limit_20261205``) is chained by the lead at merge, with the
two head pins. The Postgres tests run in ``db_session``'s transaction, rolled back after; rows other
tests left are not asserted on.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from fastapi import HTTPException
from sqlalchemy import text

import api.workspaces as ws
import core.seeds.seed_auto_agent as auto_seed
from consumers.chatbot import personality
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.reasoning_request import OFF, THINKING_LEVELS, with_thinking_level
from core.thinking_level import stored_thinking_level

ORCH = Path(__file__).resolve().parents[1]
REVISION, PARENT = "prd293_w2_thinking_off_20261205", "prd293_w1_spend_limit_20261205"
MIGRATION = ORCH / "alembic" / "versions" / f"{REVISION}.py"
MIGRATION_LOGGER = "alembic.runtime.migration"


def _migration():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── the defaults ─────────────────────────────────────────────────────────────


def test_a_new_workspace_reads_off():
    assert ws._ORCHESTRATOR_DEFAULTS["thinking_level"] == OFF
    assert ws._orchestrator_view(None)["thinking_level"] == OFF
    assert ws._orchestrator_view({"orchestrator": {"personality_mode": "friendly"}})["thinking_level"] == OFF


def test_the_chats_settings_loader_defaults_to_off():
    assert personality._ORCHESTRATOR_DEFAULTS["thinking_level"] == OFF


def test_a_newly_seeded_auto_is_off_and_activation_keeps_off_without_enlarging_budget(monkeypatch):
    monkeypatch.setattr(auto_seed, "ensure_builtin_skill", lambda db, name: None)
    monkeypatch.setattr(auto_seed, "seed_brand_designer", lambda db, workspace: None)
    monkeypatch.setattr(auto_seed, "_get_default_model_config", dict)
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = None

    agent = auto_seed.seed_auto_agent(db, uuid.uuid4())

    assert agent.configuration["thinking_level"] == OFF
    assert stored_thinking_level(agent) == OFF
    config = LLMConfig(provider=LLMProvider.OPENROUTER, model="m", max_tokens=4000)
    activated = with_thinking_level(config, stored_thinking_level(agent))
    assert activated.reasoning_effort == OFF
    assert activated.max_tokens == 4000 and activated.max_tokens_level_off is None


def test_the_route_takes_the_dials_four_levels_and_no_other():
    assert ws._VALID_THINKING_LEVELS == set(THINKING_LEVELS) == {"off", "low", "medium", "high"}
    for level in THINKING_LEVELS:
        ws._validate_orchestrator_payload({"thinking_level": level})
    with pytest.raises(HTTPException) as refused:
        ws._validate_orchestrator_payload({"thinking_level": "minimal"})
    assert refused.value.status_code == 400


# ── the revision, the file ───────────────────────────────────────────────────


def test_the_revision_names_its_parent():
    mig = _migration()
    assert (mig.revision, mig.down_revision) == (REVISION, PARENT)
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_each_update_uses_bound_parameters():
    mig = _migration()
    for statement in (mig.SETTINGS_OFF, mig.CONFIGURATION_OFF):
        assert ":path" in statement and ":off" in statement and "'off'" not in statement
        assert statement.count("{") == statement.count("}") == 1  # only the column's own JSON type


def test_the_downgrade_does_nothing():
    mig = _migration()
    calls: list = []
    mig.op = SimpleNamespace(get_bind=lambda: calls.append("get_bind"), execute=calls.append)
    mig.downgrade()
    assert calls == []


# ── the revision, on Postgres (CI) ───────────────────────────────────────────


def _set_settings(db, workspace, settings):
    db.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:id AS uuid)"),
               {"s": json.dumps(settings), "id": workspace})


def _agent(db, workspace, configuration, *, slug=None, system=True):
    from core.models.core import Agent

    agent = Agent(name="Auto", agent_type="system", status="active", workspace_id=UUID(workspace),
                  slug=slug or f"auto-{workspace}", is_system_agent=system, configuration=configuration,
                  model_config={})
    db.add(agent)
    db.flush()
    return agent.id


def _settings(db, workspace):
    return db.execute(text("SELECT settings FROM workspaces WHERE id = CAST(:id AS uuid)"),
                      {"id": workspace}).scalar() or {}


def _configuration(db, agent_id):
    from core.models.core import Agent

    return db.get(Agent, agent_id).configuration


@pytest.fixture
def world(db_session, seed_workspace, caplog):
    """Workspaces at medium, high and off, one with no level and one with no orchestrator block, each
    with an Auto row; ``run()`` runs the upgrade on db_session's connection and returns its log."""
    spaces = {key: seed_workspace(name=f"thinking-{key}") for key in ("medium", "high", "off", "none", "bare")}
    _set_settings(db_session, spaces["medium"], {"orchestrator": {"thinking_level": "medium",
                                                                   "personality_mode": "friendly"},
                                                  "brand_kit": {"tone": "warm"}})
    _set_settings(db_session, spaces["high"], {"orchestrator": {"thinking_level": "high"}})
    _set_settings(db_session, spaces["off"], {"orchestrator": {"thinking_level": "off"}})
    _set_settings(db_session, spaces["none"], {"orchestrator": {"personality_mode": "custom"}})
    _set_settings(db_session, spaces["bare"], {"brand_kit": {"tone": "warm"}})
    rows = {
        "medium": _agent(db_session, spaces["medium"], {"thinking_level": "medium", "personality_mode": "friendly"}),
        "minimal": _agent(db_session, spaces["high"], {"thinking_level": "minimal"}),
        "off": _agent(db_session, spaces["off"], {"thinking_level": "off"}),
        "none": _agent(db_session, spaces["none"], {"proactive_level": "notify"}),
        "namesake": _agent(db_session, spaces["bare"], {"thinking_level": "high"}, system=False),
        "other": _agent(db_session, spaces["bare"], {"thinking_level": "high"}, slug=f"writer-{spaces['bare']}"),
    }
    mig = _migration()
    mig.op = SimpleNamespace(get_bind=db_session.connection)
    caplog.set_level(logging.INFO, logger=MIGRATION_LOGGER)

    def run() -> str:
        caplog.clear()
        mig.upgrade()
        db_session.expire_all()
        return caplog.text

    return db_session, spaces, rows, run


def test_every_stored_level_in_a_workspaces_settings_becomes_off(world):
    db, spaces, _, run = world

    run()

    assert _settings(db, spaces["medium"]) == {"orchestrator": {"thinking_level": OFF, "personality_mode": "friendly"},
                                               "brand_kit": {"tone": "warm"}}
    assert _settings(db, spaces["high"]) == {"orchestrator": {"thinking_level": OFF}}
    assert _settings(db, spaces["off"]) == {"orchestrator": {"thinking_level": OFF}}
    assert _settings(db, spaces["none"]) == {"orchestrator": {"personality_mode": "custom"}}
    assert _settings(db, spaces["bare"]) == {"brand_kit": {"tone": "warm"}}


def test_every_stored_level_on_an_auto_row_becomes_off(world):
    db, _, rows, run = world

    run()

    assert _configuration(db, rows["medium"]) == {"thinking_level": OFF, "personality_mode": "friendly"}
    assert _configuration(db, rows["minimal"]) == {"thinking_level": OFF}
    assert _configuration(db, rows["off"]) == {"thinking_level": OFF}
    assert _configuration(db, rows["none"]) == {"proactive_level": "notify"}


def test_an_agent_that_is_not_a_workspaces_auto_is_left_as_it_is(world):
    db, _, rows, run = world

    run()

    assert _configuration(db, rows["namesake"]) == {"thinking_level": "high"}
    assert _configuration(db, rows["other"]) == {"thinking_level": "high"}


def test_a_second_run_changes_nothing(world):
    db, spaces, rows, run = world
    run()

    assert "0 workspace setting(s), 0 agent configuration(s)" in run()
    assert _settings(db, spaces["medium"])["orchestrator"]["thinking_level"] == OFF
    assert _configuration(db, rows["minimal"]) == {"thinking_level": OFF}
