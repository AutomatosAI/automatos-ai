"""PRD-285 US-103: the install's list of models (``OWN_MODEL_MODELS``), zero cost, and two small fixes.

- The setting seeds rows with no workspace and zero prices, installed for the active workspaces; a row
  it no longer names is set inactive, never deleted; a malformed setting or a bad entry is logged and
  skipped without stopping start-up; a name a workspace already holds gets the install's row beside
  the workspace's (Wave 4, §5.12); the seed fingerprint changes with the setting.
- A call on your own server books 0: the usage record (tokens still recorded), the credit meter, the
  audit estimate, the board's estimate and the policy gate's budget estimate, even when another
  provider has a priced row of the same name.
- The operator workspace's key is never used for your own model server (kind ``own``).
- A key saved for your own model server with no name is named "Your own model server".
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
import types
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from config import config
from core.llm.own_server_catalog import sync_own_server_catalog
from core.llm.providers import NO_KEY_PLACEHOLDER
from core.models.core import LLMModel, WorkspaceModel
from tests.helpers_prd285_w1_own_server import (
    INSTALL_ADDRESS,
    OWN,
    SAVED,
    add_install_model,
    add_workspace,
    add_workspace_model,
    sqlite_sessions,
)

MODEL = "gpt-oss-20b"
PAID = "openrouter"


@pytest.fixture
def db():
    session = sqlite_sessions()()
    yield session
    session.close()


def _install_rows(db):
    db.expire_all()
    return {row.model_id: row for row in db.query(LLMModel).filter(LLMModel.serving_provider == OWN,
                                                                   LLMModel.workspace_id.is_(None))}


# ── seeding OWN_MODEL_MODELS ───────────────────────────────────────────────


def test_the_setting_seeds_free_rows_with_no_workspace_installed_for_each_workspace(db):
    first, second = add_workspace(db), add_workspace(db, name="Second")
    raw = json.dumps([{"model_id": MODEL, "context_window": 131_072},
                      {"model_id": "qwen3-8b", "context_window": 32_768, "max_output_tokens": 1_000,
                       "supports_functions": False}])

    counts = sync_own_server_catalog(db, raw)

    rows = _install_rows(db)
    assert set(rows) == {MODEL, "qwen3-8b"}
    for row in rows.values():
        assert (row.workspace_id, row.status, row.sourcing) == (None, "active", "own")
        assert (row.input_cost_per_1k_tokens, row.output_cost_per_1k_tokens) == (0.0, 0.0)
    assert (rows[MODEL].max_output_tokens, rows[MODEL].supports_functions) == (4_096, True)
    assert (rows["qwen3-8b"].max_output_tokens, rows["qwen3-8b"].supports_functions) == (1_000, False)
    for workspace in (first, second):
        assert db.query(WorkspaceModel).filter_by(workspace_id=workspace).count() == 2
    assert counts == {"upserted": 2, "deactivated_models": 0, "workspace_installed": 4, "skipped": 0}


def test_a_row_the_setting_no_longer_names_is_set_inactive_not_deleted(db):
    sync_own_server_catalog(db, json.dumps([{"model_id": MODEL, "context_window": 32_768},
                                            {"model_id": "qwen3-8b", "context_window": 32_768}]))

    counts = sync_own_server_catalog(db, json.dumps([{"model_id": "qwen3-8b", "context_window": 32_768}]))

    rows = _install_rows(db)
    assert {name: row.status for name, row in rows.items()} == {MODEL: "inactive", "qwen3-8b": "active"}
    assert counts["deactivated_models"] == 1
    sync_own_server_catalog(db, json.dumps([{"model_id": MODEL, "context_window": 32_768}]))
    assert _install_rows(db)[MODEL].status == "active"  # named again: active again


@pytest.mark.parametrize("raw", ["not json", '{"model_id": "x"}'])
def test_a_malformed_setting_is_logged_and_changes_nothing(db, caplog, raw):
    add_install_model(db, MODEL)
    with caplog.at_level(logging.WARNING, logger="core.llm.own_server_catalog"):
        counts = sync_own_server_catalog(db, raw)
    assert counts["upserted"] == 0 and counts["deactivated_models"] == 0
    assert _install_rows(db)[MODEL].status == "active"
    assert "OWN_MODEL_MODELS" in caplog.text


def test_a_bad_entry_is_logged_and_skipped_and_the_rest_seed(db, caplog):
    raw = json.dumps([
        {"model_id": MODEL},  # no context window
        {"model_id": "too-big", "context_window": 4_096, "max_output_tokens": 4_096},  # no room to read
        {"model_id": "", "context_window": 32_768},
        "qwen3-8b",
        {"model_id": "flagged", "context_window": 32_768, "supports_vision": "yes"},
        {"model_id": "good", "context_window": 32_768},
    ])
    with caplog.at_level(logging.WARNING, logger="core.llm.own_server_catalog"):
        counts = sync_own_server_catalog(db, raw)
    assert set(_install_rows(db)) == {"good"}
    assert counts["skipped"] == 5
    assert "must be less than its context window" in caplog.text and "context window must be" in caplog.text


def test_a_name_a_workspace_already_added_gets_the_installs_row_beside_it(db):
    workspace = add_workspace(db, own_server=True)
    theirs = add_workspace_model(db, workspace, MODEL)
    counts = sync_own_server_catalog(db, json.dumps([{"model_id": MODEL, "context_window": 65_536}]))
    db.expire_all()
    rows = {row.workspace_id: row for row in db.query(LLMModel).filter(LLMModel.model_id == MODEL).all()}
    assert set(rows) == {workspace, None}  # PRD-285 W4 (§5.12): one row per server, never a takeover
    assert (rows[workspace].id, rows[workspace].context_window) == (theirs.id, theirs.context_window)
    assert rows[None].context_window == 65_536 and counts["upserted"] == 1 and counts["skipped"] == 0


def test_the_seed_fingerprint_changes_with_the_setting():
    from core.seeds import fingerprint as fp

    assert "OWN_MODEL_MODELS" in fp.CONFIG_NAMES
    assert {"core/llm/own_server_catalog.py", "core/llm/own_server_models.py"} <= set(fp.INPUT_FILES)
    settings = {name: f"value-of-{name}" for name in fp.CONFIG_NAMES}
    before = fp.seed_fingerprint(fp.LEADER, settings=settings)
    after = fp.seed_fingerprint(fp.LEADER, settings={**settings, "OWN_MODEL_MODELS": '[{"model_id": "x"}]'})
    assert before != after


def test_the_leader_stage_seeds_the_setting(monkeypatch):
    from core.seeds import leader_stage

    seen = []
    monkeypatch.setattr(config, "OWN_MODEL_MODELS", '[{"model_id": "x", "context_window": 8000}]')
    monkeypatch.setattr("core.llm.own_server_catalog.sync_own_server_catalog",
                        lambda db, raw, **kw: seen.append((raw, kw)))

    class _Session:
        def __enter__(self):
            return "db"

        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr("core.database.database.get_db_session", lambda: _Session())
    leader_stage._seed_own_server_models()
    assert seen == [(config.OWN_MODEL_MODELS, {"default_workspace_id": config.DEFAULT_WORKSPACE_ID})]


# ── zero cost ──────────────────────────────────────────────────────────────


class _UsageQuery:
    """Rows filtered in Python on ``Column == value`` (as ``test_prd236_provider_registry`` does)."""

    def __init__(self, rows):
        self._rows = list(rows)

    def filter(self, *clauses, **_kw):
        rows = self._rows
        for clause in clauses:
            try:
                column, value = clause.left.name, clause.right.value
            except AttributeError:
                continue
            rows = [r for r in rows if getattr(r, column, None) == value]
        return _UsageQuery(rows)

    def first(self):
        return self._rows[0] if self._rows else None


class _UsageSession:
    def __init__(self, rows, added):
        self._rows, self.added = rows, added

    def query(self, _model):
        return _UsageQuery(self._rows)

    def add(self, row):
        self.added.append(row)

    def commit(self):
        pass

    def close(self):
        pass


def _priced_row(provider):
    return SimpleNamespace(model_id=MODEL, serving_provider=provider, sourcing="aggregator",
                           input_cost_per_1k_tokens=0.01, output_cost_per_1k_tokens=0.03)


def _own_row():
    return SimpleNamespace(model_id=MODEL, serving_provider=OWN, sourcing="own",
                           input_cost_per_1k_tokens=0.0, output_cost_per_1k_tokens=0.0)


@pytest.mark.parametrize("rows", [[_own_row()], [_priced_row(PAID)], [_priced_row(PAID), _own_row()], []])
def test_the_usage_record_books_zero_with_the_tokens(monkeypatch, rows):
    from uuid import uuid4

    from core.llm.usage_tracker import UsageTracker

    added = []
    monkeypatch.setitem(sys.modules, "core.database.database",
                        types.SimpleNamespace(SessionLocal=lambda: _UsageSession(rows, added)))

    UsageTracker.track(workspace_id=uuid4(), model_id=MODEL, provider=OWN, input_tokens=1_000, output_tokens=500)

    (usage,) = added
    assert (usage.provider, usage.input_tokens, usage.output_tokens, usage.total_tokens) == (OWN, 1_000, 500, 1_500)
    assert (usage.input_cost, usage.output_cost, usage.total_cost) == (0.0, 0.0, 0.0)


def test_the_credit_meter_bills_nothing():
    from services.credits.meter import PendingCall, billable_cost

    call = PendingCall(usage_id=1, workspace_id="ws", model_id=MODEL, provider=OWN, tier=None,
                       request_type="chat", input_tokens=1_000, output_tokens=500, total_cost=0.0, is_byok=False)
    assert billable_cost(call) == 0.0


def test_the_audit_estimate_is_zero_whatever_the_name_costs_elsewhere():
    from core.llm.clients.base import LLMConfig, LLMProvider
    from core.llm.manager import LLMManager, estimate_cost_usd

    manager = LLMManager.__new__(LLMManager)
    manager.config = LLMConfig(provider=LLMProvider.OWN_SERVER, model="gpt-4o", api_key=NO_KEY_PLACEHOLDER)
    assert estimate_cost_usd("gpt-4o", 1_000, 500) > 0
    assert manager._estimate_cost(1_000, 500) == 0.0
    assert manager.call_cost(1_000, 500) == (0.0, "estimate")


def test_the_route_estimate_is_zero_for_own_server_and_by_name_for_others(monkeypatch):
    from modules.policy import pricing

    monkeypatch.setattr(pricing, "estimate_cost_usd", lambda db, model, i, o: 0.5)
    assert pricing.estimate_route_cost_usd("db", MODEL, OWN, 1_000, 500) == 0.0
    assert pricing.estimate_route_cost_usd("db", MODEL, "nvidia", 1_000, 500) == 0.0
    assert pricing.estimate_route_cost_usd("db", MODEL, PAID, 1_000, 500) == 0.5
    assert pricing.estimate_route_cost_usd("db", MODEL, None, 1_000, 500) == 0.5


def test_the_board_estimate_is_zero_for_an_agent_on_its_own_server(monkeypatch):
    board_tasks = pytest.importorskip("api.board_tasks")
    monkeypatch.setattr("modules.policy.pricing.estimate_cost_usd", lambda db, model, i, o: 0.42)

    def _estimate(provider):
        task = SimpleNamespace(raw_prompt="Do the quarterly numbers " * 50, title="t", description="d")
        agent = SimpleNamespace(model_config={"provider": provider, "model_id": MODEL, "max_tokens": 500})
        db = MagicMock()
        db.query.return_value.get.side_effect = [task, agent]
        return board_tasks._estimate_board_task_cost_usd(db, 7, 1)

    assert _estimate(OWN) == 0.0
    assert _estimate(PAID) == 0.42


def test_the_policy_gates_budget_estimate_is_zero_on_your_own_server(monkeypatch):
    from modules.policy import gate as gate_mod
    from modules.policy.budget import BudgetDecision
    from modules.policy.gate import PolicyGate, ToolCall

    projected = []
    monkeypatch.setattr(gate_mod._pricing, "estimate_cost_usd", lambda db, m, i, o: 0.5)
    monkeypatch.setattr(gate_mod._budget, "check_budget",
                        lambda db, ws, **kw: projected.append(kw["projected_cost_usd"]) or BudgetDecision(True, "ok"))
    gate = PolicyGate(db="fake-db")

    for provider in (OWN, PAID):
        gate._budget_gate(ToolCall(tool_name="t", parameters={}, workspace_id="ws", model_id=MODEL,
                                   model_provider=provider, est_input_tokens=1_000, est_output_tokens=500))
    assert projected == [0.0, 0.5]


def test_the_turn_estimate_carries_the_route_to_the_tool_call():
    from core.context_guard import estimate_turn_budget
    from core.llm.clients.base import LLMConfig, LLMProvider

    manager = SimpleNamespace(config=LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, max_tokens=500))
    assert estimate_turn_budget(manager, [{"role": "user", "content": "hi"}])["model_provider"] == OWN
    try:
        from consumers.chatbot.service import build_tool_caller_context
    except Exception as exc:  # pragma: no cover - environment-dependent, as test_p2w2_budget_pricing
        pytest.skip(f"chat service unavailable (CI-gated): {type(exc).__name__}")
    ctx = build_tool_caller_context(user_query="q", conversation_id="c", turn_id="t", driving_clerk="user_1",
                                    prior_action=None, model_id=MODEL, est_input_tokens=10, est_output_tokens=500,
                                    model_provider=OWN)
    assert ctx["model_provider"] == OWN


# ── fix: the operator workspace's key is never your own server's ───────────


@pytest.fixture
def operator_workspace_has_keys(monkeypatch):
    """The operator workspace holds a key for every provider; the credential store holds none. The key
    store itself is faked (its session and decryption), so the rule in ``get_platform_workspace_key``
    is the one under test."""
    session = MagicMock()
    session.query.return_value.filter.return_value.order_by.return_value.first.return_value = SimpleNamespace(
        encrypted_key="enc-example")
    monkeypatch.setattr(config, "PLATFORM_KEY_WORKSPACE_ID", "operator-workspace")
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: session)
    monkeypatch.setattr("core.credentials.encryption.get_encryption_service",
                        lambda: SimpleNamespace(decrypt=lambda _blob: "operator-example"))
    monkeypatch.setitem(sys.modules, "core.credentials.resolver", types.SimpleNamespace(
        get_credential_resolver=lambda: SimpleNamespace(get_credential_field=lambda *a, **k: None)))
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", INSTALL_ADDRESS)
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", None)


def test_the_operator_workspaces_key_is_never_sent_to_the_installs_own_server(operator_workspace_has_keys):
    import core.llm.key_resolver as kr

    resolved = kr._platform_key(OWN, "agent")
    assert (resolved.api_key, resolved.source) == (NO_KEY_PLACEHOLDER, "env")
    assert kr._platform_key(PAID, "agent").source == "platform_workspace"  # other providers: as before


# ── fix: the default name of your own model server's key ───────────────────


def test_a_key_for_your_own_server_saved_without_a_name_is_named_after_the_provider(monkeypatch):
    import api.user_api_keys as uak
    from api.user_api_keys import ApiKeyCreate, ApiKeyValidation
    from core.llm.key_check import KEY_VALID

    assert uak._default_key_name(OWN, OWN) == "Your own model server"
    assert uak._default_key_name(PAID, PAID) == "My Openrouter Key"

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "")

    async def _valid(provider, key, base_url=None, workspace_id=None):
        return ApiKeyValidation(valid=True, message=KEY_VALID, tested_at=datetime.utcnow())

    monkeypatch.setattr(uak, "validate_provider_key", _valid)
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(uak, "get_encryption_service", lambda: SimpleNamespace(
        encrypt=lambda s: f"enc::{s}", decrypt=lambda s: s[5:]))
    added = []

    class _KeysDB:
        def query(self, _model):
            return SimpleNamespace(get=lambda _id: None)

        def add(self, row):
            row.id, row.created_at = 1, datetime.utcnow()
            added.append(row)

        def commit(self):
            pass

        def refresh(self, _row):
            pass

    body = ApiKeyCreate(provider=OWN, api_key="", base_url=SAVED)
    asyncio.run(uak.add_api_key(body, ctx=SimpleNamespace(workspace_id="ws-1"), db=_KeysDB()))
    assert added[0].display_name == "Your own model server"
