"""PRD-293 US-117 (D18): top P and the two penalties leave Auto's settings and the two model tiers.

* Auto's save (``PUT /api/workspaces/current/orchestrator``) takes its body as a plain dict, so a request
  that still names them is accepted; the save writes only ``LLM_KEYS`` and drops them. The LLM block the
  routes return leaves them out, also when Auto's row still stores a value from before.
* A value stored on Auto's row before is not sent in Auto's next request: activation builds the config
  from the provider, model, temperature and output budget, so the request carries the provider's own
  defaults for the three. The same holds on the orchestrator tier read from settings.
* The seed holds none of the six rows (``orchestrator_llm`` and ``system_llm`` ``top_p``,
  ``frequency_penalty``, ``presence_penalty``).
* The revision ``prd293_w2_sampling_rows_20261205`` deletes exactly the six rows by category and key,
  with bound parameters, touches only ``system_settings``, and does nothing on downgrade. On Postgres (a
  database ``create_all`` built, inside ``db_session``'s transaction): it deletes the six rows and keeps
  their neighbours, and a second run deletes nothing.

The revision's place under the one head is the lead's to pin (``test_prd209_alembic_single_head.py``,
``test_prd236_w1_routes.py``).
"""
from __future__ import annotations

import asyncio
import importlib.util
import logging
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text

import api.workspaces as ws
import core.seeds.seed_system_settings as seed_module
import services.orchestrator_auto_agent as auto
from core.llm.clients.openai_chat_request import chat_kwargs
from tests.test_prd293_us101_seed_settings import _Session

SAMPLING_KEYS = ("top_p", "frequency_penalty", "presence_penalty")
TIERS = ("orchestrator_llm", "system_llm")
REMOVED = tuple((tier, key) for tier in TIERS for key in SAMPLING_KEYS)
STORED = {"top_p": 0.3, "frequency_penalty": 1.2, "presence_penalty": 0.8}
ROUTE = {"provider": "openrouter", "model_id": "google/gemini-2.5-flash"}
WS = uuid.UUID("5d1f0c8e-3b0a-4f7e-9d61-2c4f1a7b9e03")
MESSAGES = [{"role": "user", "content": "Summarise the week."}]

ORCH = Path(__file__).resolve().parents[1]
REVISION, PARENT = "prd293_w2_sampling_rows_20261205", "prd293_w2_thinking_off_20261205"
MIGRATION = ORCH / "alembic" / "versions" / f"{REVISION}.py"
MIGRATION_LOGGER = "alembic.runtime.migration"
MARK = "prd293-us117-test"
# Rows the upgrade keeps: another key in each tier, and a removed key's name in another category. None is a
# seeded key, so an earlier seed in the test database never holds one already.
KEPT_ROWS = (
    ("orchestrator_llm", "us117_neighbour"),
    ("system_llm", "us117_neighbour"),
    ("decision_engine", "top_p"),
)


@pytest.fixture
def flagged(monkeypatch):
    monkeypatch.setattr("sqlalchemy.orm.attributes.flag_modified", lambda obj, key: None)
    monkeypatch.setattr("core.llm.new_agent_model.default_route", lambda: ("anthropic", "claude-haiku-5-5"))


# ── Auto's save and read ─────────────────────────────────────────────────────


def test_the_save_keys_name_none_of_the_three():
    assert not set(SAMPLING_KEYS) & set(auto.LLM_KEYS)


def test_the_llm_block_leaves_them_out_even_when_the_row_stores_them():
    view = auto.auto_llm_view({**ROUTE, "temperature": 0.4, **STORED})
    assert not set(SAMPLING_KEYS) & set(view)
    assert view["temperature"] == 0.4


def test_a_save_that_carries_them_is_accepted_and_stores_nothing_for_them(flagged):
    body = {"llm": {**ROUTE, "temperature": 0.2, **STORED}}
    ws._validate_orchestrator_payload(body)  # a plain dict body: the extra keys never fail validation
    agent = SimpleNamespace(model_config={})

    auto.sync_auto_llm(None, agent, body["llm"])

    assert agent.model_config["temperature"] == 0.2
    assert not set(SAMPLING_KEYS) & set(agent.model_config)


# ── Auto's next request ──────────────────────────────────────────────────────


def _auto():
    return SimpleNamespace(name="Auto", is_system_agent=True, slug=f"auto-{WS}", workspace_id=WS,
                           configuration={"thinking_level": "off"},
                           model_config={**ROUTE, "temperature": 0.4, "max_tokens": 4000, **STORED})


@pytest.fixture
def factory(monkeypatch):
    from core.llm import budget_snapshot
    from core.llm.key_resolver import ResolvedKey
    from modules.agents.factory.agent_factory import AgentFactory

    monkeypatch.setattr(budget_snapshot, "model_facts", lambda model: budget_snapshot.NOT_THINKING)
    made = AgentFactory(db_session=MagicMock())
    key = ResolvedKey(api_key="sk-or-test", source="platform", is_byok=False, provider="openrouter")

    async def resolve(provider, agent_name="", workspace_id=None, own_keys_only=False):
        return key

    monkeypatch.setattr(made, "_resolve_api_key", resolve)
    monkeypatch.setattr(made, "_platform_unfunded", lambda _ws: None)
    monkeypatch.setattr(made, "_model_ceiling", lambda *a, **k: None)
    monkeypatch.setattr(made, "_seat_policy_config", lambda agent, agent_id, built: built)
    monkeypatch.setattr(made, "_get_default_llm_config_from_settings", lambda *a, **k: {
        "provider": ROUTE["provider"], "model": ROUTE["model_id"], "temperature": 0.7, "max_tokens": 4000})
    return made


@pytest.mark.parametrize("on_the_tier", [False, True], ids=["autos-own-model", "the-orchestrator-tier"])
def test_a_value_stored_before_is_not_sent_in_autos_next_request(factory, on_the_tier):
    agent = _auto()
    built = factory._activation_llm_config(agent, 1, on_the_tier, None, workspace_id=WS)
    manager, _, _ = asyncio.run(factory._activation_llm_manager(built, agent, 1, WS))

    sent = chat_kwargs(manager.config, MESSAGES, sampling=True, completion_tokens=False)

    assert (manager.config.top_p, manager.config.frequency_penalty, manager.config.presence_penalty) == (
        None, None, None)
    assert not set(SAMPLING_KEYS) & set(sent)
    assert "temperature" in sent


# ── the seed ─────────────────────────────────────────────────────────────────


def test_the_seed_holds_none_of_the_six_rows(monkeypatch):
    monkeypatch.setattr(seed_module, "active_seed_policy", lambda: None)
    db = _Session()
    seed_module.seed_system_settings(db)
    seeded = {(row.category, row.key) for row in db.added}

    assert seeded & set(REMOVED) == set()
    assert {("orchestrator_llm", "temperature"), ("system_llm", "temperature")} <= seeded


# ── the revision ─────────────────────────────────────────────────────────────


def _migration():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_revision_chains_onto_the_thinking_revision():
    mig = _migration()
    assert (mig.revision, mig.down_revision) == (REVISION, PARENT)
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_the_revision_deletes_exactly_the_six_rows_from_system_settings_only():
    mig = _migration()
    assert len(mig.REMOVED_SETTINGS) == len(set(mig.REMOVED_SETTINGS)) == 6
    assert set(mig.REMOVED_SETTINGS) == set(REMOVED)
    assert mig.DELETE_ONE == "DELETE FROM system_settings WHERE category = :category AND key = :key"
    assert "%" not in mig.DELETE_ONE and "{" not in mig.DELETE_ONE


def test_the_downgrade_does_nothing():
    mig = _migration()
    calls: list = []
    mig.op = SimpleNamespace(get_bind=lambda: calls.append("get_bind"), execute=calls.append)
    mig.downgrade()
    assert calls == []


def _insert(db, rows) -> None:
    for category, key in rows:
        db.execute(text(
            "INSERT INTO system_settings (category, key, value, default_value, created_by) "
            "VALUES (:c, :k, 'v', 'v', :m)"), {"c": category, "k": key, "m": MARK})


def _count(db, rows) -> int:
    return sum(db.execute(text(
        "SELECT COUNT(*) FROM system_settings WHERE category = :c AND key = :k"), {"c": c, "k": k}).scalar()
        for c, k in rows)


def _marked(db) -> set:
    rows = db.execute(text("SELECT category, key FROM system_settings WHERE created_by = :m"), {"m": MARK}).all()
    return {(category, key) for category, key in rows}


@pytest.fixture
def run(db_session, caplog):
    """Runs the upgrade on db_session's connection; returns what it logged."""
    mig = _migration()
    mig.op = SimpleNamespace(get_bind=db_session.connection)
    caplog.set_level(logging.INFO, logger=MIGRATION_LOGGER)

    def _run() -> str:
        caplog.clear()
        mig.upgrade()
        return caplog.text

    return _run


def test_the_upgrade_deletes_the_six_rows_and_keeps_their_neighbours(db_session, run):
    run()  # whatever an earlier seed left in the test database goes first
    _insert(db_session, KEPT_ROWS + REMOVED)

    assert "6 top P and penalty row(s) deleted" in run()
    assert _count(db_session, REMOVED) == 0
    assert _marked(db_session) == set(KEPT_ROWS)


def test_a_second_run_deletes_nothing(db_session, run):
    _insert(db_session, KEPT_ROWS + REMOVED)
    run()

    assert "0 top P and penalty row(s) deleted" in run()
    assert _marked(db_session) == set(KEPT_ROWS)
