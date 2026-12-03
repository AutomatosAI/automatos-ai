"""Shared set-up for the PRD-287 US-402, US-403 and US-405 tests (``test_prd287_w4_first_key_*``,
``test_prd287_w4_move_them_too``, ``test_prd287_w4_agents_cannot_run``).

Built on ``helpers_prd287_w3_read``: an in-memory SQLite database over the real ORM tables and the real
callable rule (the local edition, no lock, no key anywhere until a test adds one), the platform's
orchestrator lists faked. The catalogue holds Anthropic's suggested model ``SUGGESTED`` (tool calling), a
second Anthropic model ``OTHER``, and OpenAI's ``GPT`` with no suggested model. The install's default (what
an agent with no model runs on) is ``GPT`` on OpenAI. Auto, and the agents, are added by each test.

The key routes run with the key's check stubbed to pass and its encryption faked; the routes run under a
context the permission gate resolves through its own code: the owner is the platform super-admin
(``permitted_context``); an editor or a viewer is a Clerk member whose role the gate's lookup answers.
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from typing import Any, Optional

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

import api.agent_model_moves as moves_api
import api.llm_marketplace as mp
import api.user_api_keys as uak
from core.auth import workspace_permission
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.llm import key_check
from core.models.core import Agent, UserApiKey
from tests.helpers_prd285_w1_own_server import permitted_context
from tests.helpers_prd287_w3_read import add_model, add_workspace, open_world, sqlite_sessions

ANTHROPIC = "anthropic"
OPENAI = "openai"
OPENROUTER = "openrouter"
SUGGESTED = "claude-s"
OTHER = "claude-o"
GPT = "gpt-x"
KEY = "sk-ant-01"          # made up, 9 characters
CANNOT_RUN = "/api/models/agents/cannot-run"
MOVE = "/api/models/agents/move"
KEYS = "/api/keys"
CHECKED_AT = datetime(2026, 12, 3)


def moves_world(monkeypatch) -> SimpleNamespace:
    """The world every test starts from: nothing callable, the catalogue above, no Auto yet."""
    lists = open_world(monkeypatch)
    monkeypatch.setattr("core.llm.new_agent_model.default_route", lambda: (OPENAI, GPT))
    sessions = sqlite_sessions()
    db = sessions()
    workspace = add_workspace(db)
    suggested = add_model(db, ANTHROPIC, SUGGESTED, suggested=True)
    other = add_model(db, ANTHROPIC, OTHER)
    gpt = add_model(db, OPENAI, GPT)
    return SimpleNamespace(db=db, sessions=sessions, workspace=workspace, suggested=suggested, other=other, gpt=gpt,
                           lists=lists)


def add_auto(db: Any, workspace_id: Any, provider: str, model_id: str, model_config: Optional[dict] = None) -> Agent:
    """The workspace's Auto row on (provider, model id), or on ``model_config`` as given."""
    row = Agent(name="Auto", slug=f"auto-{workspace_id}", agent_type="custom", workspace_id=workspace_id,
                is_system_agent=True, model_config=model_config or {"provider": provider, "model_id": model_id})
    db.add(row)
    db.commit()
    return row


def add_agent(db: Any, workspace_id: Any, name: str, provider: Optional[str], model_id: Optional[str],
              configuration: Optional[dict] = None) -> Agent:
    """An agent of ``workspace_id`` on (provider, model id); no model at all with ``model_id`` None."""
    model_config = {"provider": provider, "model_id": model_id, "temperature": 0.3} if model_id else {}
    agent = Agent(name=name, slug=f"{name.lower()}-{workspace_id.hex[:6]}", agent_type="custom",
                  workspace_id=workspace_id, model_config=model_config, configuration=configuration or {})
    db.add(agent)
    db.commit()
    return agent


def model_config_of(db: Any, agent_id: int) -> dict:
    """An agent's model_config, read fresh."""
    db.expire_all()
    return dict(db.get(Agent, agent_id).model_config or {})


def route_of(db: Any, agent_id: int) -> tuple:
    config = model_config_of(db, agent_id)
    return config.get("provider"), config.get("model_id")


def key_rows(db: Any, workspace_id: Any) -> list:
    """(provider, is_active, check_status) of each key the workspace saved, read fresh."""
    db.expire_all()
    rows = db.query(UserApiKey).filter(UserApiKey.workspace_id == workspace_id).order_by(UserApiKey.id).all()
    return [(row.provider, bool(row.is_active), row.check_status) for row in rows]


def key_check_passes(monkeypatch) -> None:
    """The key routes' check passes; the key is stored as given; no list refresh starts."""
    async def _passes(*_args, **_kwargs):
        return key_check.ApiKeyValidation(valid=True, message=key_check.KEY_VALID, tested_at=CHECKED_AT)

    monkeypatch.setattr(uak, "validate_provider_key", _passes)
    monkeypatch.setattr(uak, "get_encryption_service", lambda: SimpleNamespace(encrypt=lambda raw: raw,
                                                                               decrypt=lambda stored: stored))
    monkeypatch.setattr(uak, "clear_cache", lambda: None)
    monkeypatch.setattr(uak.catalog_refresh, "refresh_after_save", lambda *_args: None)


def member_context(workspace_id: Any) -> SimpleNamespace:
    """A Clerk member of ``workspace_id`` who is not a platform admin; the gate resolves the role."""
    user = SimpleNamespace(id=2, system_role="user", clerk_user_id="m1", email="member@example.com")
    return SimpleNamespace(workspace_id=workspace_id, user=user, auth_type="clerk")


def as_role(monkeypatch, role: str) -> None:
    """The gate's role lookup answers ``role`` for every caller."""
    monkeypatch.setattr(workspace_permission, "resolve_workspace_role", lambda _db, _ctx: role)


def client_for(sessions: sessionmaker, workspace_id: Any, *, member: bool = False) -> TestClient:
    """A test client for the moves' routes, the key routes and the catalogue, as ``workspace_id``'s owner
    (or a member, whose role ``as_role`` sets)."""
    app = FastAPI()
    for router in (moves_api.router, uak.router, mp.router):
        app.include_router(router)

    def _db():
        session = sessions()
        try:
            yield session
        finally:
            session.close()

    context = member_context(workspace_id) if member else permitted_context(workspace_id)
    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_request_context_hybrid] = lambda: context
    return TestClient(app)
