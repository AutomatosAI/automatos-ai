"""Shared set-up for the PRD-287 US-204 tests (``test_prd287_w2_azure_*``): named models for Azure.

An in-memory SQLite database over the real ORM tables (``helpers_prd285_w1_own_server``'s engine, which
compiles JSONB and UUID for SQLite), with OpenRouter's cache table added so a deployment can borrow its
model's facts. No install lock, no network: which providers a workspace can call is stubbed, and the
request context is the platform super-admin, whom the ``workspace:manage`` gate lets through.
"""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

import api.azure_deployments as azure_api
import api.llm_marketplace as mp
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.core import Agent, LLMModel, UserApiKey, WorkspaceModel
from core.models.openrouter_cache import OpenRouterModelCache
from core.models.workspaces import Workspace
from services.provider_access import ProviderAccess
from tests.helpers_prd285_w1_own_server import keys_read_as_stored, permitted_context, sqlite_engine

AZURE = "azure"
DEPLOYMENTS = "/api/marketplace/llm/azure/deployments"
MARKETPLACE = "/api/marketplace/llm"
GPT_4O = {"model_id": "openai/gpt-4o", "prompt_cost": 0.0000025, "completion_cost": 0.00001,
          "context_length": 120_000, "max_completion_tokens": 16_384, "supports_tools": True,
          "supports_vision": True, "input_modalities": ["text", "image"], "supports_json_mode": True,
          "supports_reasoning": False}
GPT_4O_MINI = {"model_id": "openai/gpt-4o-mini", "prompt_cost": 0.00000015, "completion_cost": 0.0000006,
               "context_length": 64_000, "max_completion_tokens": 8_192, "supports_tools": True,
               "supports_vision": False, "input_modalities": ["text"], "supports_json_mode": True,
               "supports_reasoning": False}


def sqlite_sessions() -> sessionmaker:
    """A session factory over a fresh in-memory database with the tables these tests use."""
    engine = sqlite_engine()
    for table in (Workspace.__table__, LLMModel.__table__, WorkspaceModel.__table__, UserApiKey.__table__,
                  Agent.__table__, OpenRouterModelCache.__table__):
        table.create(bind=engine, checkfirst=True)
    return sessionmaker(bind=engine, expire_on_commit=False)


def azure_callable(monkeypatch, is_callable: bool = True) -> None:
    """No install lock, and whether every workspace can call Azure now (``workspace_provider_access``)."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "")
    keys_read_as_stored(monkeypatch)
    access = (ProviderAccess(provider=AZURE, is_callable=True, lane="own_key", pays="own_key") if is_callable
              else ProviderAccess(provider=AZURE, is_callable=False, reason="no_key"))
    monkeypatch.setattr(azure_api, "workspace_provider_access", lambda _db, _ws: {AZURE: access})
    callable_now = {AZURE} if is_callable else set()
    for module in (azure_api, mp):
        monkeypatch.setattr(module, "callable_providers", lambda _db, _ws: callable_now)


def client_for(sessions: sessionmaker, workspace_id: Any) -> TestClient:
    """A test client for the Azure routes and the marketplace's, as ``workspace_id``'s owner."""
    app = FastAPI()
    app.include_router(azure_api.router)
    app.include_router(mp.router)

    def _db():
        session = sessions()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_request_context_hybrid] = lambda: permitted_context(workspace_id)
    return TestClient(app)


def add_catalogue_entry(db: Any, entry: dict) -> None:
    """OpenRouter's cache row for a model: what a deployment of it borrows."""
    db.add(OpenRouterModelCache(display_name=entry["model_id"], provider=entry["model_id"].split("/")[0],
                                description="OpenRouter's words", supports_streaming=True, category="premium",
                                status="active", **entry))
    db.commit()


def deployments_named(db: Any, model_id: str) -> list:
    """Every Azure row of ``model_id``, whoever named it."""
    db.expire_all()
    return db.query(LLMModel).filter(LLMModel.serving_provider == AZURE, LLMModel.model_id == model_id).all()
