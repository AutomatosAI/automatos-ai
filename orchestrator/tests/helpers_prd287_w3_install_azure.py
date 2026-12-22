"""Shared set-up for the PRD-287 US-307 tests (``test_prd287_w3_install_azure_*``): deployments on the
install's own Azure OpenAI, named by a system admin.

Built on the US-204 set-up (``helpers_prd287_w2_azure``): an in-memory SQLite database over the real ORM
tables, OpenRouter's cache table, and the credential store's table added so the install's lanes are read
for real (``services.provider_access.install_lanes``). The install calls Azure on its own key and endpoint
(``install_has_azure``: made-up values, an ``example`` host), or not. The request context is the platform
super-admin, whom both the ``workspace:manage`` gate and ``require_system_admin`` let through; a workspace
owner who is not a system admin is ``owner_who_is_not_a_system_admin``.
"""
from __future__ import annotations

import uuid
from typing import Any
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

import api.azure_deployments as azure_api
import api.install_azure_deployments as install_api
import api.llm_marketplace as mp
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.core import LLMModel
from core.models.credentials import Credential
from tests.helpers_prd285_w1_own_server import permitted_context
from tests.helpers_prd287_w2_azure import AZURE, sqlite_sessions

INSTALL_DEPLOYMENTS = "/api/models/azure/deployments"
INSTALL_KEY_VALUE = "az-" + "i1"  # made up
INSTALL_ENDPOINT = "https://install.example.openai.azure.com/openai/v1/"


def install_sessions() -> sessionmaker:
    """US-204's session factory, with the credential store's table the install's lanes read."""
    sessions = sqlite_sessions()
    Credential.__table__.create(bind=sessions.kw["bind"], checkfirst=True)
    return sessions


def install_has_azure(monkeypatch, *, key: bool = True, endpoint: bool = True) -> None:
    """The install's own Azure: its key in the environment lane and its endpoint (``AZURE_OPENAI_ENDPOINT``),
    each set or not. No operator workspace."""
    monkeypatch.setattr(config, "PLATFORM_KEY_WORKSPACE_ID", "")
    monkeypatch.setattr(config, "AZURE_OPENAI_API_KEY", INSTALL_KEY_VALUE if key else None)
    monkeypatch.setattr(config, "AZURE_OPENAI_ENDPOINT", INSTALL_ENDPOINT if endpoint else None)


def admin_client(sessions: sessionmaker, workspace_id: Any) -> TestClient:
    """A test client for the install's routes, the workspace's Azure routes and the marketplace's, as the
    platform super-admin in ``workspace_id``."""
    app = FastAPI()
    for router in (install_api.router, azure_api.router, mp.router):
        app.include_router(router)

    def _db():
        session = sessions()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_request_context_hybrid] = lambda: permitted_context(workspace_id)
    return TestClient(app)


def _db_where_the_caller_owns_the_workspace() -> MagicMock:
    """A session in which the caller is the workspace's owner, and that records any write."""
    db = MagicMock()

    def execute(stmt, params=None):
        result = MagicMock()
        result.fetchone.return_value = ("owner",) if "SELECT wm.role" in str(stmt) else None
        return result

    db.execute.side_effect = execute
    return db


def owner_who_is_not_a_system_admin() -> tuple:
    """(a client for the install's routes as a workspace owner whose system role is ``user``, its session)."""
    from core.auth.dependencies import RequestContext, UserContext

    app = FastAPI()
    app.include_router(install_api.router)
    user = UserContext(id="u-owner", email="owner@example.test", system_role="user", clerk_user_id="clerk_owner")
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=uuid.uuid4(), user=user, auth_type="clerk")
    db = _db_where_the_caller_owns_the_workspace()

    def _session():
        yield db

    app.dependency_overrides[get_db] = _session
    return TestClient(app, raise_server_exceptions=False), db


def name_on_install(client: TestClient, model_id: str, base_model: str = "gpt-4o", **extra: Any):
    """``POST /api/models/azure/deployments``."""
    return client.post(INSTALL_DEPLOYMENTS, json={"model_id": model_id, "base_model": base_model, **extra})


def install_rows_named(db: Any, model_id: str) -> list:
    """The install's Azure rows of ``model_id`` (no workspace)."""
    db.expire_all()
    return (db.query(LLMModel)
            .filter(LLMModel.serving_provider == AZURE, LLMModel.model_id == model_id, LLMModel.workspace_id.is_(None))
            .all())
