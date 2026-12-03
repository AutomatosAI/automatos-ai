"""Shared set-up for the PRD-287 US-204 tests (``test_prd287_w2_azure_*``): named models for Azure.

An in-memory SQLite database over the real ORM tables (``helpers_prd285_w1_own_server``'s engine, which
compiles JSONB and UUID for SQLite), with OpenRouter's cache table added so a deployment can borrow its
model's facts, and the sync-job table the catalogue's ``last_synced`` reads. No install lock, no network. A workspace names deployments only on its own Azure key: a
real key row, switched on (``add_azure_workspace``), read through the real own-key rule; which providers
a workspace can call, shown on each row, is stubbed. The request context is the platform super-admin,
whom the ``workspace:manage`` gate lets through.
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
from core.models.openrouter_cache import OpenRouterModelCache, OpenRouterSyncJob
from core.models.workspaces import Workspace
from services import provider_access
from tests.helpers_prd285_w1_own_server import add_workspace, keys_read_as_stored, permitted_context, sqlite_engine

AZURE = "azure"
DEPLOYMENTS = "/api/marketplace/llm/azure/deployments"
MARKETPLACE = "/api/marketplace/llm"
AZURE_KEY_VALUE = "az-" + "k1"  # made up
AZURE_ENDPOINT = "https://example.openai.azure.com/openai/v1/"
BYOK_OVERRIDES = "byok_overrides"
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
                  Agent.__table__, OpenRouterModelCache.__table__, OpenRouterSyncJob.__table__):
        table.create(bind=engine, checkfirst=True)
    return sessionmaker(bind=engine, expire_on_commit=False)


def azure_callable(monkeypatch, is_callable: bool = True) -> None:
    """No install lock, a workspace's own keys read (``WORKSPACE_KEYS_ALLOWED`` on), and whether every
    workspace can call Azure now as each row shows it (``callable_providers``)."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "")
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", True)
    keys_read_as_stored(monkeypatch)
    callable_now = {AZURE} if is_callable else set()
    monkeypatch.setattr(azure_api, "callable_providers", lambda _db, _ws: callable_now)
    # PRD-287 US-301: an agent's model save asks the callable rule itself; the install's stores hold nothing
    # here (the credential table is not built), so a workspace's own Azure key is what opens Azure.
    monkeypatch.setattr(provider_access, "operator_workspace_slugs", lambda _db: [])
    monkeypatch.setattr(provider_access, "credential_store_slugs", lambda _db, _slugs: [])


def give_own_azure_key(db: Any, workspace_id: Any, *, switched_on: bool = True, provider: str = AZURE) -> None:
    """The workspace's own key for ``provider`` with its endpoint, as Settings → Model keys saves it, and
    its "use my key" switch set to ``switched_on``."""
    db.add(UserApiKey(workspace_id=workspace_id, provider=provider, encrypted_key=AZURE_KEY_VALUE,
                      base_url=AZURE_ENDPOINT, display_name="Our Azure", is_active=True))
    db.commit()
    set_switch(db, workspace_id, provider, switched_on)


def set_switch(db: Any, workspace_id: Any, provider: str, switched_on: bool) -> None:
    """Set the workspace's "use my key" switch for ``provider`` (a new settings dict, never edited in place)."""
    workspace = db.get(Workspace, workspace_id)
    settings = dict(workspace.settings or {})
    workspace.settings = {**settings, BYOK_OVERRIDES: {**settings.get(BYOK_OVERRIDES, {}), provider: switched_on}}
    db.commit()


def add_azure_workspace(db: Any, *, name: str = "Studio", own_key: bool = True) -> Any:
    """A workspace; with ``own_key`` it calls Azure on its own key, switched on."""
    workspace_id = add_workspace(db, name=name)
    if own_key:
        give_own_azure_key(db, workspace_id)
    return workspace_id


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
