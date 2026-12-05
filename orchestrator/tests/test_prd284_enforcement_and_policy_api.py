"""PRD-284 US-103 & US-302: policy enforcement, settings write chokepoint, caller disposition,
and ``GET /api/models/policy`` endpoint tests.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api import models_endpoints, system_settings as system_settings_api, user_api_keys as user_api_keys_api
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.llm import failover, vendor_fit
from core.llm.clients.base import EmbeddingConfig, EmbeddingProvider, LLMConfig, LLMProvider
from core.llm.clients.openrouter_embedding import OpenRouterEmbeddingProvider
from core.llm.decisions.engine import DecisionEngine, Dials
from core.llm.decisions.typesafe_client import TypeSafeDecisionClient
from core.llm.embedding_manager import EmbeddingChoice, EmbeddingManager
from core.llm.manager import LLMManager
from core.llm.model_policy import check_model_for_agent, check_orchestrator_model
from core.llm.model_policy_install import DisallowedModelError
from core.llm.openrouter_analytics import OpenRouterAnalyticsService
from core.llm.rerank_manager import RerankManager
from core.models.core import User, UserApiKey
from core.models.system_settings import SystemSetting
from core.services.anthropic_catalog_sync import run_anthropic_sync
from core.services.openrouter_sync_service import OpenRouterSyncService
from core.services.plugin_security_scanner import llm_security_scan
from core.services.provider_catalog_sync import ProviderCatalogSync
from modules.rag.ingestion.multimodal.processors import create_multimodal_processor
from modules.tools.discovery.handlers_blog import _image_from_model
from modules.tools.discovery.handlers_workspace import update_system_setting as tool_update_setting
from services.themes import llm_stage


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(_type, _compiler, **_kw):
    return "JSON"


@compiles(PG_UUID, "sqlite")
def _compile_uuid_sqlite(_type, _compiler, **_kw):
    return "CHAR(36)"


@pytest.fixture
def lock_enabled(monkeypatch):
    from config import config

    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "bedrock")
    monkeypatch.setattr(
        config,
        "ENTERPRISE_ALLOWED_MODELS",
        "amazon.nova-lite-v1:0,eu.anthropic.claude-haiku-4-5-20251001-v1:0",
    )
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", "amazon.nova-lite-v1:0")
    monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", "amazon.nova-lite-v1:0")
    monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0")


@pytest.fixture
def sqlite_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _pragma(dbapi_conn, _conn_record):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=OFF")
        cur.close()

    SystemSetting.__table__.create(bind=engine, checkfirst=True)
    UserApiKey.__table__.create(bind=engine, checkfirst=True)
    User.__table__.create(bind=engine, checkfirst=True)  # a saved setting answers who set it (PRD-293 §4.7)
    Session = sessionmaker(bind=engine)
    db = Session()
    try:
        yield db
    finally:
        db.close()


def _admin_ctx(ws_id=None) -> RequestContext:
    user = SimpleNamespace(id=1, system_role="super_admin", email="admin@example.com")
    return RequestContext(user=user, workspace_id=ws_id or uuid4(), auth_type="jwt")


# ---------------------------------------------------------------------------
# 1. Outermost PRD-223 integration (ALWAYS fail-closed)
# ---------------------------------------------------------------------------


class TestOutermostModelPolicy:
    def test_check_orchestrator_model_fails_closed_even_if_storage_unreadable(self, lock_enabled):
        with patch("core.llm.manager.get_system_setting", side_effect=RuntimeError("db down")):
            allowed, reason = check_orchestrator_model("claude-haiku-5-5")
        assert allowed is False
        assert "install model policy" in reason

    def test_check_model_for_agent_fails_closed_even_if_db_raises(self, lock_enabled):
        db = MagicMock()
        db.query.side_effect = RuntimeError("db down")
        allowed_orch, _ = check_model_for_agent(
            db, uuid4(), "claude-haiku-5-5", orchestrator_seat=True, provider="anthropic",
        )
        allowed_reg, _ = check_model_for_agent(
            db, uuid4(), "gpt-4o", orchestrator_seat=False, provider="openai",
        )
        assert allowed_orch is False
        assert allowed_reg is False

    def test_allowed_bedrock_model_still_subject_to_workspace_quarantine(self, lock_enabled):
        db = MagicMock()
        row = SimpleNamespace(approval_status="quarantined", approved_roles=None)
        db.query.return_value.join.return_value.filter.return_value.filter.return_value.first.return_value = row
        with patch("core.llm.manager.get_system_setting", return_value="[]"):
            allowed, reason = check_model_for_agent(
                db, uuid4(), "amazon.nova-lite-v1:0", orchestrator_seat=True, provider="bedrock",
            )
        assert allowed is False
        assert "quarantined in this workspace" in reason


# ---------------------------------------------------------------------------
# 2. Single settings-write chokepoint across EVERY writer (HTTP 422)
# ---------------------------------------------------------------------------


class TestSystemSettingsWriteChokepoint:
    def _client(self, sqlite_db):
        app = FastAPI()
        app.include_router(system_settings_api.router)
        app.include_router(user_api_keys_api.router)
        ctx = _admin_ctx()
        app.dependency_overrides[get_db] = lambda: sqlite_db
        app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
        for route in app.routes:
            for dep in getattr(route, "dependant", SimpleNamespace(dependencies=[])).dependencies:
                if dep.call is not None and dep.call.__name__ == "_check_permission":
                    app.dependency_overrides[dep.call] = lambda: None
        return TestClient(app)

    def test_every_system_settings_mutation_route_enforces_422(self, sqlite_db, lock_enabled):
        client = self._client(sqlite_db)

        # Seed a valid locked row + a stale-default row to test reset-to-defaults.
        s_prov = SystemSetting(
            category="orchestrator_llm",
            key="provider",
            value="bedrock",
            default_value="bedrock",
            value_type="string",
            is_required=False,
        )
        s_stale_default = SystemSetting(
            category="orchestrator_llm",
            key="model",
            value="amazon.nova-lite-v1:0",
            default_value="claude-haiku-5-5",
            value_type="string",
            is_required=False,
        )
        s_temp = SystemSetting(
            category="orchestrator_llm",
            key="temperature",
            value="0.7",
            default_value="0.7",
            value_type="number",
            is_required=False,
        )
        sqlite_db.add_all([s_prov, s_stale_default, s_temp])
        sqlite_db.commit()

        # Enumerate every write route on system_settings_api.router
        write_routes = {
            (method, route.path)
            for route in system_settings_api.router.routes
            for method in (route.methods or set())
            if method in {"POST", "PUT", "PATCH", "DELETE"}
        }
        assert write_routes == {
            ("PUT", "/api/system-settings/{setting_id}"),
            ("POST", "/api/system-settings/"),
            ("POST", "/api/system-settings/bulk-update"),
            ("POST", "/api/system-settings/reset-to-defaults"),
        }

        # 1) PUT /{setting_id} -> 422
        r_put = client.put(f"/api/system-settings/{s_prov.id}", json={"value": "openai"})
        assert r_put.status_code == 422

        # 2) POST / -> 422
        r_post = client.post(
            "/api/system-settings/",
            json={"category": "system_llm", "key": "provider", "value": "anthropic"},
        )
        assert r_post.status_code == 422

        # 3) POST /bulk-update -> 422 AND atomic (temperature not mutated)
        r_bulk = client.post(
            "/api/system-settings/bulk-update",
            json=[
                {"id": s_temp.id, "value": "0.2"},
                {"id": s_prov.id, "value": "openrouter"},
            ],
        )
        assert r_bulk.status_code == 422
        sqlite_db.refresh(s_temp)
        assert s_temp.value == "0.7"

        # 4) POST /reset-to-defaults -> 422 when a default_value is disallowed
        r_reset = client.post("/api/system-settings/reset-to-defaults?category=orchestrator_llm")
        assert r_reset.status_code == 422

        # Allowed write still succeeds (200)
        r_ok = client.put(f"/api/system-settings/{s_temp.id}", json={"value": "0.5"})
        assert r_ok.status_code == 200

    @pytest.mark.asyncio
    async def test_platform_update_system_setting_tool_enforces_chokepoint(self, sqlite_db, lock_enabled):
        row = SystemSetting(
            category="orchestrator_llm",
            key="model",
            value="amazon.nova-lite-v1:0",
            default_value="amazon.nova-lite-v1:0",
            value_type="string",
        )
        sqlite_db.add(row)
        sqlite_db.commit()

        result = await tool_update_setting(
            sqlite_db,
            uuid4(),
            {"category": "orchestrator_llm", "key": "model", "value": "claude-haiku-5-5"},
        )
        assert result["success"] is False
        assert result["status_code"] == 422
        sqlite_db.refresh(row)
        assert row.value == "amazon.nova-lite-v1:0"

    def test_byok_and_platform_key_endpoints_refuse_non_locked_and_static_bedrock_with_422(
        self, sqlite_db, lock_enabled,
    ):
        client = self._client(sqlite_db)
        r_byok = client.post("/api/keys", json={"provider": "openai", "api_key": "aaaaaaaa"})
        assert r_byok.status_code == 422

        r_plat = client.put("/api/keys/platform", json={"provider": "anthropic", "api_key": "bbbbbbbb"})
        assert r_plat.status_code == 422

        # Workload-identity-only invariant: static Bedrock keys also refused under Bedrock lock
        r_bedrock_byok = client.post("/api/keys", json={"provider": "bedrock", "api_key": "cccccccc"})
        assert r_bedrock_byok.status_code == 422
        assert "workload identity" in r_bedrock_byok.json()["detail"].lower()

        r_bedrock_plat = client.put("/api/keys/platform", json={"provider": "bedrock", "api_key": "dddddddd"})
        assert r_bedrock_plat.status_code == 422
        assert "workload identity" in r_bedrock_plat.json()["detail"].lower()


# ---------------------------------------------------------------------------
# 3. Runtime gates & §4.2 non-LLMManager caller dispositions
# ---------------------------------------------------------------------------


class TestRuntimeGatesAndCallerDisposition:
    def test_llm_manager_create_provider_fails_closed(self, lock_enabled):
        with pytest.raises(DisallowedModelError):
            LLMManager._create_provider(LLMConfig(provider=LLMProvider.OPENAI, model="gpt-4o", api_key="k"))
        with pytest.raises(DisallowedModelError):
            LLMManager._create_provider(LLMConfig(provider=LLMProvider.AWS_BEDROCK, model="amazon.nova-pro-v1:0"))

    def test_llm_manager_preserves_workload_identity_without_stored_credential_lookup(self, lock_enabled):
        cfg = LLMConfig(
            provider=LLMProvider.AWS_BEDROCK,
            model="amazon.nova-lite-v1:0",
            api_key=None,
            base_url="eu-north-1",
            workload_identity=True,
        )
        with patch.object(LLMManager, "_with_stored_credential") as mock_cred:
            mgr = LLMManager(config=cfg)
        mock_cred.assert_not_called()
        assert mgr.config.workload_identity is True
        assert mgr.config.api_key is None

    def test_key_resolver_short_circuits_bedrock_to_role_under_lock(self, lock_enabled, monkeypatch):
        from config import config
        from core.llm.key_resolver import SOURCE_WORKLOAD_IDENTITY, resolve_provider_key

        monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", True)
        db = MagicMock()
        with patch("core.llm.key_resolver._own_key") as mock_own, patch(
            "core.llm.key_resolver._platform_key"
        ) as mock_plat:
            resolved = resolve_provider_key(db, "bedrock", workspace_id=uuid4(), agent_name="Auto")
            disallowed = resolve_provider_key(db, "openai", workspace_id=uuid4(), agent_name="Auto")
        mock_own.assert_not_called()
        mock_plat.assert_not_called()
        assert resolved is not None
        assert resolved.source == SOURCE_WORKLOAD_IDENTITY
        assert disallowed is None

    def test_embedding_manager_fails_closed_without_swallowing(self, lock_enabled):
        mgr = EmbeddingManager()
        assert mgr.get_dimension() == 1024
        with pytest.raises(DisallowedModelError):
            mgr._create_provider(EmbeddingConfig(
                provider=EmbeddingProvider.OPENROUTER,
                model="qwen/qwen3-embedding-8b",
                dimension=1024,
                api_key="k",
            ))
        with pytest.raises(DisallowedModelError):
            mgr._set_provider(EmbeddingChoice(
                provider="openrouter",
                model="qwen/qwen3-embedding-8b",
                dimension=1024,
                dimension_setting="env",
                cache_dir="./cache",
            ))

    def test_openrouter_embedding_provider_fails_closed(self, lock_enabled):
        with pytest.raises(DisallowedModelError):
            OpenRouterEmbeddingProvider(EmbeddingConfig(
                provider=EmbeddingProvider.OPENROUTER,
                model="qwen/qwen3-embedding-8b",
                dimension=1024,
                api_key="k",
            ))

    def test_failover_and_vendor_fit_never_escape_lock(self, lock_enabled, monkeypatch):
        from config import config

        monkeypatch.setattr(config, "LLM_FAILOVER_MODEL", "openai/gpt-4o")
        exc = type("ProviderRateLimitError", (Exception,), {})("429")
        assert failover.failover_for(exc, "amazon.nova-lite-v1:0") is None
        assert vendor_fit.fitted("system_llm", "openai/gpt-4o") == (None, "openai/gpt-4o")

    def test_themes_llm_stage_returns_non_raising_policy_reason_under_lock(self, lock_enabled):
        caller, reason = llm_stage._client_call()
        assert caller is None
        assert reason is not None and "install model policy" in reason

    @pytest.mark.asyncio
    async def test_plugin_security_scanner_returns_failed_scan_result_under_lock(self, lock_enabled):
        result = await llm_security_scan({"a.py": "print(1)"}, model="claude-haiku-5-5")
        assert result.status == "failed"
        assert "install model policy" in result.summary

    def test_multimodal_processor_and_image_processor_enforce_lock(self, lock_enabled):
        from PIL import Image
        from modules.rag.ingestion.multimodal.processors import ImageProcessor

        with pytest.raises(DisallowedModelError):
            create_multimodal_processor(openai_key="placeholder")
        # Direct ImageProcessor(openai_client=...) cannot bypass the lock either
        img_proc = ImageProcessor(openai_client=MagicMock())
        with pytest.raises(DisallowedModelError):
            img_proc._generate_image_description(Image.new("RGB", (4, 4)))

    @pytest.mark.asyncio
    async def test_memory_stats_summarise_refused_with_422_under_lock(self, lock_enabled):
        from fastapi import HTTPException
        from api import memory_stats

        with pytest.raises(DisallowedModelError):
            await memory_stats._consolidated_content("summarise", ["fact one", "fact two"])

        fake_service = MagicMock()
        body = memory_stats.ConsolidateRequest(memory_ids=["a", "b"], strategy="summarise")
        ctx = _admin_ctx()
        targets = [{"id": "a", "memory": "fact one"}, {"id": "b", "memory": "fact two"}]

        async def _fake_targets(*_args, **_kwargs):
            return targets

        with patch.object(memory_stats, "_get_memory_service", return_value=fake_service), \
             patch.object(memory_stats, "_find_targets", side_effect=_fake_targets):
            with pytest.raises(HTTPException) as exc_info:
                await memory_stats.consolidate_memories(body, ctx=ctx, db=MagicMock())
        assert exc_info.value.status_code == 422

    @pytest.mark.asyncio
    async def test_rerank_manager_disabled_under_lock(self, lock_enabled):
        mgr = RerankManager()
        mgr._api_key = "cohere-key"
        mgr._loaded = True
        assert mgr.is_available() is False
        res = await mgr.rerank("query", ["doc a", "doc b"], top_n=2)
        assert [(r.index, r.relevance_score) for r in res] == [(0, 0.0), (1, 0.0)]

    @pytest.mark.asyncio
    async def test_openrouter_analytics_disabled_under_lock(self, lock_enabled):
        svc = OpenRouterAnalyticsService()
        sync_res = await svc.sync_activity("or-key", uuid4())
        assert sync_res["status"] == "skipped"
        assert await svc.get_credits("or-key") is None
        assert await svc.get_key_info("or-key") is None

    def test_catalog_syncs_skipped_under_lock(self, lock_enabled):
        db = MagicMock()
        assert run_anthropic_sync(SimpleNamespace(db=db))["status"] == "skipped"
        assert OpenRouterSyncService(db).run_full_sync()["status"] == "skipped"
        assert ProviderCatalogSync(db).sync_nvidia()["status"] == "skipped"

    @pytest.mark.asyncio
    async def test_decision_engine_never_raises_and_gates_external_routes(self, lock_enabled, monkeypatch):
        engine = DecisionEngine()
        assert engine._build_backend(Dials(provider="openrouter")) is None
        assert engine._build_backend(Dials(provider="typesafe")) is None
        adapter = engine._build_backend(Dials(provider="bedrock", model="amazon.nova-lite-v1:0"))
        assert adapter is not None
        assert adapter.provider == "bedrock"
        assert adapter.model == "amazon.nova-lite-v1:0"
        # Disallowed Bedrock model returns None (never raises out of decide())
        assert engine._build_backend(Dials(provider="bedrock", model="amazon.nova-pro-v1:0")) is None
        bad_engine = DecisionEngine(
            settings_reader=lambda _c, k, _d: "bedrock" if k == "provider" else ("amazon.nova-pro-v1:0" if k == "model" else None),
        )
        assert await bad_engine.decide(state={}, questions={}, workspace_id=uuid4()) is None

        client = TypeSafeDecisionClient(provider="openrouter")
        with pytest.raises(DisallowedModelError):
            await client.decide(state={}, questions={}, workspace_id=uuid4())

        # Unlocked + provider=bedrock + blank model -> returns None cleanly
        from config import config

        monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
        assert engine._build_backend(Dials(provider="bedrock", model="")) is None

    @pytest.mark.asyncio
    async def test_image_generation_raises_image_not_made_under_lock(self, lock_enabled):
        from modules.tools.discovery.handlers_blog import ImageNotMade

        with pytest.raises(ImageNotMade, match="install model policy"):
            await _image_from_model(uuid4(), "a cat", "test")

    @pytest.mark.asyncio
    async def test_credential_tester_blocks_disallowed_llm_providers(self, lock_enabled):
        from core.credentials.tester import CredentialTester

        tester = CredentialTester()
        for cred_type in ("openai_api", "anthropic_api", "huggingface_api", "xai_api"):
            res = await tester.test_credential(cred_type, {"api_key": "aaaaaaaa", "api_token": "aaaaaaaa"})
            assert res["success"] is False
            assert "install model policy" in res["message"]

    def test_web_search_openrouter_unavailable_under_lock(self, lock_enabled, monkeypatch):
        from config import config
        from services.web_search import openrouter_key_available

        monkeypatch.setattr(config, "OPENROUTER_API_KEY", "aaaaaaaa")
        assert openrouter_key_available(None, None) is False

    @pytest.mark.asyncio
    async def test_the_catalogue_lookup_and_the_model_save_enforce_policy(self, lock_enabled):
        """Auto's install-a-model action went with PRD-287 US-501 (a model is never installed), so the lock
        is proved on the two paths that remain: the catalogue lookup and the model save."""
        from api.llm_marketplace import _get_or_create_from_cache

        db = MagicMock()
        q = db.query.return_value
        q.filter.return_value = q
        q.first.return_value = None
        # _get_or_create_from_cache never auto-creates OpenRouter rows under Bedrock lock
        assert _get_or_create_from_cache(db, "openai/gpt-4o", "openrouter") is None

        from fastapi import HTTPException

        from api.agent_model_config import _refuse_a_model_the_policy_bars  # the model-config save's check

        fake_agent = SimpleNamespace(is_system_agent=False, slug="analyst-1")
        fake_model = SimpleNamespace(provider="openai", serving_provider="openai")
        with pytest.raises(HTTPException) as save_exc:
            _refuse_a_model_the_policy_bars(db, uuid4(), fake_agent, fake_model, "gpt-4o")
        assert save_exc.value.status_code == 422


# ---------------------------------------------------------------------------
# 4. GET /api/models/policy (US-302)
# ---------------------------------------------------------------------------


def _prd284_shape(body: dict) -> dict:
    """The answer without the lock facts PRD-293 US-216 adds beside it (``model_policy_locks``, tested in
    ``test_prd293_us216_lock_reasons.py``); they are always there."""
    from core.llm.model_policy_locks import LOCK_FACT_KEYS

    assert set(LOCK_FACT_KEYS) <= set(body)
    return {key: value for key, value in body.items() if key not in LOCK_FACT_KEYS}


class TestModelsPolicyEndpoint:
    def _client(self):
        app = FastAPI()
        app.include_router(models_endpoints.router)
        ctx = _admin_ctx()
        app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
        for route in app.routes:
            for dep in getattr(route, "dependant", SimpleNamespace(dependencies=[])).dependencies:
                if dep.call is not None and dep.call.__name__ == "_check_permission":
                    app.dependency_overrides[dep.call] = lambda: None
        return TestClient(app)

    def test_no_model_id_route_takes_the_policy_path(self):
        paths = [route.path for route in models_endpoints.router.routes]
        assert "/api/models/policy" in paths and "/api/models/{model_id}" not in paths  # PRD-287 US-306

    def test_policy_endpoint_unlocked(self, monkeypatch):
        from config import config

        monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
        resp = self._client().get("/api/models/policy")
        assert resp.status_code == 200
        assert _prd284_shape(resp.json()) == {
            "locked": False,
            "provider": None,
            "allowed_models": [],
            "default_model": None,
            "system_model": None,
            "embedding_model": None,
        }

    def test_policy_endpoint_locked(self, lock_enabled):
        resp = self._client().get("/api/models/policy")
        assert resp.status_code == 200
        assert _prd284_shape(resp.json()) == {
            "locked": True,
            "provider": "bedrock",
            "allowed_models": [
                "amazon.nova-lite-v1:0",
                "eu.anthropic.claude-haiku-4-5-20251001-v1:0",
            ],
            "default_model": "amazon.nova-lite-v1:0",
            "system_model": "amazon.nova-lite-v1:0",
            "embedding_model": "amazon.titan-embed-text-v2:0",
        }
