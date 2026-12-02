"""PRD-284 US-104 & US-102: Bedrock catalog seeding & system settings reconciliation tests.

Uses an in-memory SQLite database over the real ORM tables (``llm_models``,
``workspace_models``, ``system_settings``, ``audit_logs``, ``workspaces``,
``agents``) — zero external dependencies.
"""
from __future__ import annotations

import logging
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from core.llm.bedrock_catalog import (
    DEFAULT_BEDROCK_CONTEXT_WINDOW,
    DEFAULT_BEDROCK_INPUT_COST_PER_1K,
    DEFAULT_BEDROCK_MAX_OUTPUT_TOKENS,
    DEFAULT_BEDROCK_OUTPUT_COST_PER_1K,
    resolve_bedrock_model_metadata,
    sync_locked_bedrock_catalog,
)
from core.llm.manager import estimate_cost_usd
from core.llm.model_policy_install import policy_from_values
from core.models.core import Agent, LLMModel, WorkspaceModel
from core.models.system_settings import SystemSetting
from core.models.workspaces import Workspace
from core.seeds.install_policy_seed import AUDIT_ACTION
from core.seeds.seed_system_settings import seed_system_settings
from core.workspaces.audit import AuditLog


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(_type, _compiler, **_kw):
    return "JSON"


@compiles(PG_UUID, "sqlite")
def _compile_uuid_sqlite(_type, _compiler, **_kw):
    return "CHAR(36)"


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_conn, _conn_record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=OFF")
        cursor.close()

    @event.listens_for(engine, "before_cursor_execute", retval=True)
    def _strip_pg_casts(conn, cursor, statement, parameters, context, executemany):
        return statement.replace("::jsonb", "").replace("::json", ""), parameters

    tables = [
        Workspace.__table__,
        LLMModel.__table__,
        WorkspaceModel.__table__,
        SystemSetting.__table__,
        AuditLog.__table__,
        Agent.__table__,
    ]
    for tbl in tables:
        tbl.create(bind=engine, checkfirst=True)
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
    finally:
        session.close()


class TestBedrockCatalogMetadata:
    @pytest.mark.parametrize("model_id,expected_ctx,expected_fn", [
        ("amazon.nova-lite-v1:0", 300_000, True),
        ("amazon.nova-pro-v1:0", 300_000, True),
        ("amazon.nova-micro-v1:0", 128_000, True),
        ("amazon.nova-2-lite-v1:0", 1_000_000, True),
        ("eu.amazon.nova-2-lite-v1:0", 1_000_000, True),
        ("amazon.ergo-1.0", 1_000_000, True),
        ("global.amazon.ergo-1.0", 1_000_000, True),
        ("eu.anthropic.claude-haiku-4-5-20251001-v1:0", 200_000, True),
        ("us.anthropic.claude-sonnet-4-6", 200_000, True),
        ("global.anthropic.claude-opus-4-6-v1", 200_000, True),
        ("amazon.titan-embed-text-v2:0", 8_192, False),
    ])
    def test_known_models_and_profiles_resolve(self, model_id, expected_ctx, expected_fn):
        meta = resolve_bedrock_model_metadata(model_id)
        assert meta.context_window == expected_ctx
        assert meta.supports_functions is expected_fn
        assert meta.input_cost_per_1k_tokens > 0

    def test_profile_display_name_includes_region(self):
        meta = resolve_bedrock_model_metadata("eu.anthropic.claude-haiku-4-5-20251001-v1:0")
        assert "Bedrock EU" in meta.display_name
        ergo = resolve_bedrock_model_metadata("global.amazon.ergo-1.0")
        assert ergo.display_name == "Amazon Ergo 1.0 (Bedrock Global)"
        assert ergo.model_family == "ergo"
        assert ergo.max_output_tokens == 131_072
        assert ergo.supports_vision is False
        assert ergo.supports_reasoning is True
        nova2_eu = resolve_bedrock_model_metadata("eu.amazon.nova-2-lite-v1:0")
        assert nova2_eu.display_name == "Amazon Nova 2 Lite (Bedrock EU)"
        assert nova2_eu.supports_reasoning is False

    def test_unlisted_future_bedrock_model_uses_safe_defaults(self):
        meta = resolve_bedrock_model_metadata("eu.amazon.nova-next-ultra-v3:0")
        assert meta.context_window == DEFAULT_BEDROCK_CONTEXT_WINDOW
        assert meta.max_output_tokens == DEFAULT_BEDROCK_MAX_OUTPUT_TOKENS
        assert meta.input_cost_per_1k_tokens == DEFAULT_BEDROCK_INPUT_COST_PER_1K
        assert meta.output_cost_per_1k_tokens == DEFAULT_BEDROCK_OUTPUT_COST_PER_1K
        assert meta.supports_functions is True
        assert "Bedrock EU" in meta.display_name

    def test_estimate_cost_usd_uses_bedrock_catalog_rates(self):
        # Nova Lite: $0.00006 in / $0.00024 out per 1k; Nova 2 Lite: $0.00030 / $0.00250 per 1k;
        # Ergo 1.0: $0.001 in / $0.003 out per 1k.
        cost = estimate_cost_usd("amazon.nova-lite-v1:0", 10_000, 1_000)
        assert cost == pytest.approx(10 * 0.00006 + 1 * 0.00024)
        ergo_cost = estimate_cost_usd("global.amazon.ergo-1.0", 2_000, 1_000)
        assert ergo_cost == pytest.approx(2 * 0.001 + 1 * 0.003)
        nova2 = resolve_bedrock_model_metadata("amazon.nova-2-lite-v1:0")
        assert nova2.context_window == 1_000_000
        assert nova2.max_output_tokens == 65_535
        assert nova2.input_cost_per_1k_tokens == pytest.approx(0.00030)
        assert nova2.output_cost_per_1k_tokens == pytest.approx(0.00250)

    def test_resolve_price_falls_back_to_bedrock_catalog_without_db_row(self, db_session):
        from core.llm.usage_tracker import resolve_price

        ergo_price = resolve_price(db_session, "global.amazon.ergo-1.0", "bedrock")
        assert ergo_price["source"] == "estimate"
        assert ergo_price["input_per_1k"] == pytest.approx(0.001)
        assert ergo_price["output_per_1k"] == pytest.approx(0.003)

        nova2_price = resolve_price(db_session, "eu.amazon.nova-2-lite-v1:0", "bedrock")
        assert nova2_price["source"] == "estimate"
        assert nova2_price["input_per_1k"] == pytest.approx(0.00030)
        assert nova2_price["output_per_1k"] == pytest.approx(0.00250)


class TestBedrockCatalogSync:
    def test_upserts_allowed_models_installs_workspace_and_deactivates_others(self, db_session):
        ws = Workspace(id=uuid4(), name="Default workspace", slug="default-ws")
        db_session.add(ws)
        stale_model = LLMModel(
            provider="anthropic",
            serving_provider="anthropic",
            model_id="claude-haiku-5-5",
            display_name="Claude Haiku 5.5",
            context_window=200_000,
            max_output_tokens=8_000,
            status="active",
        )
        db_session.add(stale_model)
        db_session.flush()
        db_session.add(WorkspaceModel(workspace_id=ws.id, model_id=stale_model.id, is_active=True))
        db_session.commit()

        policy = policy_from_values(
            "bedrock",
            "amazon.nova-lite-v1:0,eu.anthropic.claude-haiku-4-5-20251001-v1:0",
            "amazon.nova-lite-v1:0",
            "",
            "amazon.titan-embed-text-v2:0",
        )
        stats = sync_locked_bedrock_catalog(db_session, policy, default_workspace_id=str(ws.id))

        assert stats["upserted"] == 2
        assert stats["deactivated_models"] == 1
        assert stats["workspace_installed"] == 2
        assert stats["workspace_deactivated"] == 1

        active = db_session.query(LLMModel).filter(LLMModel.status == "active").all()
        assert {(m.serving_provider, m.model_id) for m in active} == {
            ("bedrock", "amazon.nova-lite-v1:0"),
            ("bedrock", "eu.anthropic.claude-haiku-4-5-20251001-v1:0"),
        }
        db_session.refresh(stale_model)
        assert stale_model.status == "inactive"

        ws_active = db_session.query(WorkspaceModel).filter(WorkspaceModel.is_active.is_(True)).all()
        assert len(ws_active) == 2

    def test_sync_deactivates_without_default_ws_and_seeds_all_active_workspaces(self, db_session):
        ws1 = Workspace(id=uuid4(), name="Primary", slug="primary", is_active=True)
        ws2 = Workspace(id=uuid4(), name="Secondary", slug="secondary", is_active=True)
        db_session.add_all([ws1, ws2])
        stale = LLMModel(
            provider="openai",
            serving_provider="openai",
            model_id="gpt-4o",
            display_name="GPT-4o",
            context_window=128_000,
            max_output_tokens=4_096,
            status="active",
        )
        db_session.add(stale)
        db_session.flush()
        db_session.add(WorkspaceModel(workspace_id=ws2.id, model_id=stale.id, is_active=True))
        db_session.commit()

        policy = policy_from_values(
            "bedrock", "amazon.nova-lite-v1:0", "amazon.nova-lite-v1:0", "", "amazon.titan-embed-text-v2:0",
        )
        # default_workspace_id=None still deactivates stale rows AND seeds every active workspace
        stats = sync_locked_bedrock_catalog(db_session, policy, default_workspace_id=None)
        assert stats["workspace_deactivated"] == 1
        assert stats["workspace_installed"] == 2
        active_ws_ids = {
            row.workspace_id
            for row in db_session.query(WorkspaceModel).filter(WorkspaceModel.is_active.is_(True)).all()
        }
        assert active_ws_ids == {ws1.id, ws2.id}

    def test_unlocked_sync_is_noop(self, db_session):
        stats = sync_locked_bedrock_catalog(db_session, None)
        assert stats["upserted"] == 0

    def test_sync_persists_ergo_and_nova_2_lite_columns(self, db_session):
        ws = Workspace(id=uuid4(), name="EU Enterprise", slug="eu-enterprise", is_active=True)
        db_session.add(ws)
        db_session.commit()

        policy = policy_from_values(
            "bedrock",
            "global.amazon.ergo-1.0,eu.amazon.nova-2-lite-v1:0",
            "global.amazon.ergo-1.0",
            "eu.amazon.nova-2-lite-v1:0",
            "amazon.titan-embed-text-v2:0",
        )
        stats = sync_locked_bedrock_catalog(db_session, policy, default_workspace_id=str(ws.id))
        assert stats["upserted"] == 2

        rows = {
            row.model_id: row
            for row in db_session.query(LLMModel).filter(LLMModel.status == "active").all()
        }
        ergo = rows["global.amazon.ergo-1.0"]
        assert ergo.display_name == "Amazon Ergo 1.0 (Bedrock Global)"
        assert ergo.model_family == "ergo"
        assert ergo.context_window == 1_000_000
        assert ergo.max_output_tokens == 131_072
        assert ergo.supports_vision is False
        assert ergo.supports_functions is True
        assert ergo.is_default is True
        assert ergo.input_cost_per_1k_tokens == pytest.approx(0.001)
        assert ergo.output_cost_per_1k_tokens == pytest.approx(0.003)

        nova2 = rows["eu.amazon.nova-2-lite-v1:0"]
        assert nova2.display_name == "Amazon Nova 2 Lite (Bedrock EU)"
        assert nova2.model_family == "nova-2"
        assert nova2.context_window == 1_000_000
        assert nova2.max_output_tokens == 65_535
        assert nova2.supports_vision is True
        assert nova2.supports_functions is True
        assert nova2.is_default is False


class TestSeedSystemSettingsReconciliation:
    def _enable_lock(self, monkeypatch, ws_id: str, models="amazon.nova-lite-v1:0,amazon.nova-pro-v1:0"):
        from config import config

        monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "bedrock")
        monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", models)
        monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", "amazon.nova-lite-v1:0")
        monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", "amazon.nova-lite-v1:0")
        monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0")
        monkeypatch.setattr(config, "DEFAULT_WORKSPACE_ID", ws_id)

    def test_fresh_locked_install_seeds_bedrock_defaults_and_options(self, db_session, monkeypatch):
        ws = Workspace(id=uuid4(), name="Enterprise", slug="enterprise")
        db_session.add(ws)
        db_session.commit()
        self._enable_lock(monkeypatch, str(ws.id))

        seed_system_settings(db_session)

        def get_row(cat, key):
            return db_session.query(SystemSetting).filter(
                SystemSetting.category == cat, SystemSetting.key == key,
            ).first()

        assert get_row("orchestrator_llm", "provider").value == "bedrock"
        assert get_row("orchestrator_llm", "provider").default_value == "bedrock"
        assert get_row("orchestrator_llm", "model").value == "amazon.nova-lite-v1:0"
        assert get_row("system_llm", "provider").value == "bedrock"
        assert get_row("system_llm", "model").value == "amazon.nova-lite-v1:0"
        assert get_row("decision_engine", "provider").value == "bedrock"
        assert get_row("decision_engine", "model").value == "amazon.nova-lite-v1:0"
        assert get_row("embeddings", "provider").value == "bedrock"
        assert "bedrock" in get_row("embeddings", "provider").validation_rules["options"]
        assert get_row("embeddings", "model").value == "amazon.titan-embed-text-v2:0"
        assert get_row("embeddings", "dimensions").value == "1024"
        assert get_row("recipe", "empty_completion_fallback_model").value == ""

    def test_reconciles_disallowed_rows_writes_audit_log_and_restamps_inheriting_auto_only(
        self, db_session, monkeypatch, caplog,
    ):
        ws = Workspace(id=uuid4(), name="Enterprise", slug="enterprise")
        db_session.add(ws)
        db_session.commit()

        # Seed unlocked first so rows hold legacy anthropic/openrouter defaults.
        from config import config

        monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
        seed_system_settings(db_session)

        # Add three agents: inheriting Auto, pinned workspace_choice Auto, and regular non-Auto.
        inheriting_auto = Agent(
            name="Auto Inheriting",
            slug="auto-ws1",
            agent_type="orchestrator",
            workspace_id=ws.id,
            is_system_agent=True,
            model_config={
                "provider": "anthropic",
                "model_id": "claude-haiku-5-5",
                "source": "platform_default",
                "platform_route": {"provider": "anthropic", "model_id": "claude-haiku-5-5"},
            },
        )
        pinned_auto = Agent(
            name="Auto Pinned",
            slug="auto-ws2",
            agent_type="orchestrator",
            workspace_id=ws.id,
            is_system_agent=True,
            model_config={
                "provider": "openai",
                "model_id": "gpt-4o",
                "source": "workspace_choice",
            },
        )
        regular_agent = Agent(
            name="Analyst",
            slug="analyst-1",
            agent_type="specialist",
            workspace_id=ws.id,
            is_system_agent=False,
            model_config={"provider": "anthropic", "model_id": "claude-haiku-5-5"},
        )
        db_session.add_all([inheriting_auto, pinned_auto, regular_agent])
        db_session.commit()

        # Turn on install lock and re-run seed_system_settings.
        self._enable_lock(monkeypatch, str(ws.id))

        # Point default_route's settings reader at our in-memory session.
        def _read_setting(cat, key, default=None):
            row = db_session.query(SystemSetting).filter(
                SystemSetting.category == cat, SystemSetting.key == key,
            ).first()
            return row.value if row and row.value is not None else default

        monkeypatch.setattr("core.llm.manager.get_system_setting", _read_setting)

        with caplog.at_level(logging.WARNING, logger="core.seeds.install_policy_seed"):
            seed_system_settings(db_session)

        # Disallowed rows reconciled
        orch_prov = db_session.query(SystemSetting).filter_by(category="orchestrator_llm", key="provider").first()
        orch_model = db_session.query(SystemSetting).filter_by(category="orchestrator_llm", key="model").first()
        assert (orch_prov.value, orch_model.value) == ("bedrock", "amazon.nova-lite-v1:0")

        # Structured log emitted + admin AuditLog entry persisted with previous & new values
        assert "reconciled" in caplog.text.lower()
        audit = db_session.query(AuditLog).filter(AuditLog.action == AUDIT_ACTION).first()
        assert audit is not None
        assert audit.actor_type == "system"
        reconciled_keys = {(item["category"], item["key"]): item for item in audit.details["reconciled"]}
        assert reconciled_keys[("orchestrator_llm", "provider")]["previous"] == "anthropic"
        assert reconciled_keys[("orchestrator_llm", "provider")]["new"] == "bedrock"
        assert reconciled_keys[("embeddings", "provider")]["previous"] == "openrouter"
        assert reconciled_keys[("embeddings", "provider")]["new"] == "bedrock"

        # Inheriting Auto restamped; pinned Auto and non-Auto untouched
        db_session.refresh(inheriting_auto)
        db_session.refresh(pinned_auto)
        db_session.refresh(regular_agent)
        assert inheriting_auto.model_config["provider"] == "bedrock"
        assert inheriting_auto.model_config["model_id"] == "amazon.nova-lite-v1:0"
        assert pinned_auto.model_config["provider"] == "openai"
        assert pinned_auto.model_config["model_id"] == "gpt-4o"
        assert regular_agent.model_config["provider"] == "anthropic"

    def test_valid_locked_choice_is_preserved_without_overwrite(self, db_session, monkeypatch):
        ws = Workspace(id=uuid4(), name="Enterprise", slug="enterprise")
        db_session.add(ws)
        db_session.commit()
        self._enable_lock(monkeypatch, str(ws.id))
        seed_system_settings(db_session)

        # Admin picks second allowed Bedrock model
        orch_model = db_session.query(SystemSetting).filter_by(category="orchestrator_llm", key="model").first()
        orch_model.value = "amazon.nova-pro-v1:0"
        db_session.commit()

        seed_system_settings(db_session)
        db_session.refresh(orch_model)
        assert orch_model.value == "amazon.nova-pro-v1:0"
        assert db_session.query(AuditLog).filter(AuditLog.action == AUDIT_ACTION).count() == 0

    def test_reconciliation_rolls_back_atomically_if_restamp_fails(self, db_session, monkeypatch):
        ws = Workspace(id=uuid4(), name="Enterprise", slug="enterprise", is_active=True)
        db_session.add(ws)
        db_session.commit()

        from config import config

        monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
        seed_system_settings(db_session)

        self._enable_lock(monkeypatch, str(ws.id))

        def _boom(_db, *, target=None):
            raise RuntimeError("restamp failed")

        monkeypatch.setattr("core.llm.auto_model_sync.restamp_inheriting_auto_agents", _boom)

        with pytest.raises(RuntimeError, match="restamp failed"):
            seed_system_settings(db_session)

        orch_prov = db_session.query(SystemSetting).filter_by(category="orchestrator_llm", key="provider").first()
        assert orch_prov.value == "anthropic"
        assert db_session.query(AuditLog).filter(AuditLog.action == AUDIT_ACTION).count() == 0
