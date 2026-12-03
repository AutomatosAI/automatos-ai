"""Shared set-up for the PRD-287 US-401 tests (``test_prd287_w4_limit_*``): the owner's limit.

Built on ``helpers_prd287_w3_read``: an in-memory SQLite database over the real ORM tables, the real callable
rule (the local edition, no lock, the install's made-up OpenRouter key), the platform's orchestrator lists
faked. A workspace has two OpenRouter models, ``IN`` (which it had added: an active ``workspace_models`` row)
and ``OUT`` (no row), Auto on ``IN`` (so the workspace's default, D23, is ``IN``), and agents a test adds.

The routes run under a context the permission gate resolves through its own code: the owner is the platform
super-admin (``permitted_context``, every gate passes); an editor is a Clerk member whose role the gate's
lookup (``workspace_permission.resolve_workspace_role``) answers ``editor``.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

import api.llm_marketplace as mp
import api.model_limit as limit_api
from core.auth import workspace_permission
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.core import Agent, WorkspaceModel
from core.models.workspaces import Workspace
from services import model_limit
from tests.helpers_prd285_w1_own_server import permitted_context
from tests.helpers_prd287_w3_read import (
    add_model,
    add_row,
    add_workspace,
    install_key,
    open_world,
    sqlite_sessions,
)

OPENROUTER = "openrouter"
ANTHROPIC = "anthropic"
IN = "vendor/in"
OUT = "vendor/out"
LIMIT = "/api/models/limit/models"
SWITCH = "/api/models/limit/switch"
REMOVE = "/api/models/limit/models/remove"
EDITOR = "editor"


def limit_world(monkeypatch) -> SimpleNamespace:
    """The world every limit test starts from; the limit is off."""
    open_world(monkeypatch)
    install_key(monkeypatch, OPENROUTER)
    sessions = sqlite_sessions()
    db = sessions()
    workspace = add_workspace(db)
    on_list = add_model(db, OPENROUTER, IN)
    off_list = add_model(db, OPENROUTER, OUT)
    add_row(db, workspace, on_list)
    add_auto(db, workspace, OPENROUTER, IN)
    return SimpleNamespace(db=db, sessions=sessions, workspace=workspace, on_list=on_list, off_list=off_list)


def add_auto(db: Any, workspace_id: Any, provider: str, model_id: str) -> Agent:
    """The workspace's Auto row on (provider, model id): the model Auto runs on, its default (D23)."""
    row = Agent(name="Auto", slug=f"auto-{workspace_id}", agent_type="custom", workspace_id=workspace_id,
                is_system_agent=True, model_config={"provider": provider, "model_id": model_id})
    db.add(row)
    db.commit()
    return row


def add_agent(db: Any, workspace_id: Any, name: str, provider: Optional[str], model_id: Optional[str],
              configuration: Optional[dict] = None) -> Agent:
    """An agent of ``workspace_id`` on (provider, model id); no model at all with ``model_id`` None."""
    model_config = {"provider": provider, "model_id": model_id, "temperature": 0.3} if model_id else {}
    agent = Agent(name=name, agent_type="custom", workspace_id=workspace_id, model_config=model_config,
                  configuration=configuration or {})
    db.add(agent)
    db.commit()
    return agent


def switch_on(db: Any, workspace_id: Any) -> None:
    """The limit switched on as the switch route stores it (``workspaces.settings``)."""
    workspace = db.get(Workspace, workspace_id)
    workspace.settings = model_limit.with_limit(workspace.settings, True)
    db.commit()


def workspace_model_rows(db: Any, workspace_id: Any) -> list:
    """Every ``workspace_models`` row of ``workspace_id``: (llm_models.id, is_active), sorted."""
    db.expire_all()
    rows = db.query(WorkspaceModel).filter(WorkspaceModel.workspace_id == workspace_id).all()
    return sorted((row.model_id, bool(row.is_active)) for row in rows)


def agent_route(db: Any, agent_id: int) -> tuple:
    """(provider, model id) an agent holds now, read fresh."""
    db.expire_all()
    config = db.get(Agent, agent_id).model_config or {}
    return config.get("provider"), config.get("model_id")


def editor_context(workspace_id: Any) -> SimpleNamespace:
    """A Clerk member of ``workspace_id`` who is not a platform admin; the gate resolves the role."""
    user = SimpleNamespace(id=2, system_role="user", clerk_user_id="ed1", email="editor@example.com")
    return SimpleNamespace(workspace_id=workspace_id, user=user, auth_type="clerk")


def as_editor(monkeypatch) -> None:
    """The gate's role lookup answers ``editor`` for every caller."""
    monkeypatch.setattr(workspace_permission, "resolve_workspace_role", lambda _db, _ctx: EDITOR)


def client_for(sessions: sessionmaker, workspace_id: Any, *, editor: bool = False) -> TestClient:
    """A test client for the limit's routes and the catalogue, as ``workspace_id``'s owner (or an editor)."""
    app = FastAPI()
    app.include_router(limit_api.router)
    app.include_router(mp.router)

    def _db():
        session = sessions()
        try:
            yield session
        finally:
            session.close()

    context = editor_context(workspace_id) if editor else permitted_context(workspace_id)
    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_request_context_hybrid] = lambda: context
    return TestClient(app)
