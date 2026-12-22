"""Shared set-up for the PRD-287 US-301 tests (``test_prd287_w3_*``): the read the model popup uses, and the
two model saves that follow the same rule.

An in-memory SQLite database over the real ORM tables (``helpers_prd285_w1_own_server``'s engine, which
compiles JSONB and UUID for SQLite), with the sync-job table the catalogue's ``last_synced`` reads. The
callable rule is the real one (``services.provider_access``), run as ``test_prd287_w1_callable`` runs it:
the local edition, no install lock, no env key, a workspace's own keys read, the operator workspace's keys
and the credential store holding nothing (the credential table is not built here), credits that never stop
anything. A test opens a provider with a made-up env key (the install's key) or with the workspace's own key,
switch on. The platform's orchestrator lists are read through ``core.llm.manager.get_system_setting``,
faked here (``auto_lists``), and every read of them is recorded.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, List, Optional, Sequence
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import event, null
from sqlalchemy.orm import sessionmaker

import api.llm_marketplace as mp
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.llm import providers as registry
from core.models.core import Agent, LLMModel, User, UserApiKey, WorkspaceModel
from core.models.openrouter_cache import OpenRouterSyncJob
from core.models.workspaces import Workspace
from services import provider_access
from services.credits import routing
from services.credits.routing import FUNDED_BY_LOCAL, Funding
from tests.helpers_prd285_w1_own_server import keys_read_as_stored, permitted_context, sqlite_engine

CATALOG = "/api/marketplace/llm/catalog"
ENV_KEY = "env-k1"   # made up
OWN_KEY = "own-k1"   # made up
BYOK_OVERRIDES = "byok_overrides"
LOCK_SETTINGS = ("ENTERPRISE_LLM_PROVIDER", "ENTERPRISE_ALLOWED_MODELS", "ENTERPRISE_DEFAULT_MODEL",
                 "ENTERPRISE_SYSTEM_MODEL", "ENTERPRISE_EMBEDDING_MODEL")
MODEL_POLICY = "model_policy"


def sqlite_sessions() -> sessionmaker:
    """A session factory over a fresh in-memory database with the tables the read and the saves use."""
    engine = sqlite_engine()
    for table in (Workspace.__table__, LLMModel.__table__, WorkspaceModel.__table__, UserApiKey.__table__,
                  Agent.__table__, OpenRouterSyncJob.__table__, User.__table__):  # users: who saved a key (US-210)
        table.create(bind=engine, checkfirst=True)
    return sessionmaker(bind=engine, expire_on_commit=False)


def open_world(monkeypatch) -> SimpleNamespace:
    """The local edition, no lock, no key anywhere, a workspace's own keys read; empty orchestrator lists.
    Returns where the orchestrator-list reads are recorded (``reads``)."""
    for spec in registry.REGISTRY.values():
        if spec.env_key:
            monkeypatch.setattr(config, spec.env_key, "", raising=False)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "")
    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", False)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", True)
    for name in LOCK_SETTINGS:
        monkeypatch.setattr(config, name, "")
    keys_read_as_stored(monkeypatch)
    monkeypatch.setattr(provider_access, "operator_workspace_slugs", lambda _db: [])
    monkeypatch.setattr(provider_access, "credential_store_slugs", lambda _db, _slugs: [])
    monkeypatch.setattr(routing, "workspace_funding", lambda _db, _ws, background=False: Funding(FUNDED_BY_LOCAL))
    return auto_lists(monkeypatch)


def auto_lists(monkeypatch, quarantine: Sequence[str] = (), allowlist: Sequence[str] = ()) -> SimpleNamespace:
    """The platform's orchestrator quarantine and allowlist (``model_policy``), as JSON lists; each read of
    a ``model_policy`` setting is recorded in ``reads``."""
    import json

    lists = {"orchestrator_quarantine": json.dumps(list(quarantine)),
             "orchestrator_allowlist": json.dumps(list(allowlist))}
    recorded = SimpleNamespace(reads=[])

    def fake_get(category: str, key: str, default: Optional[str] = None) -> Optional[str]:
        if category != MODEL_POLICY:
            return default
        recorded.reads.append(key)
        return lists.get(key, default)

    monkeypatch.setattr("core.llm.manager.get_system_setting", fake_get)
    return recorded


def install_key(monkeypatch, provider: str) -> None:
    """The install holds a (made-up) env key for ``provider``."""
    monkeypatch.setattr(config, registry.get_spec(provider).env_key, ENV_KEY)


def add_workspace(db: Any, name: str = "Studio") -> Any:
    workspace_id = uuid4()
    db.add(Workspace(id=workspace_id, name=name, slug=f"ws-{workspace_id.hex[:8]}", is_active=True, settings={}))
    db.commit()
    return workspace_id


def own_key(db: Any, workspace_id: Any, provider: str, *, switched_on: bool = True, active: bool = True,
            check_status: str = "works") -> None:
    """The workspace's own key for ``provider``, its state, and its "use my key" switch."""
    db.add(UserApiKey(workspace_id=workspace_id, provider=provider, encrypted_key=OWN_KEY, display_name="Own key",
                      is_active=active, check_status=check_status))
    workspace = db.get(Workspace, workspace_id)
    settings = dict(workspace.settings or {})
    workspace.settings = {**settings, BYOK_OVERRIDES: {**settings.get(BYOK_OVERRIDES, {}), provider: switched_on}}
    db.commit()


def add_model(db: Any, serving_provider: str, model_id: str, *, tools: Optional[bool] = True,
              workspace_id: Any = None, name: Optional[str] = None, installs: int = 0, featured: bool = False,
              vision: bool = False, modalities: Optional[List[str]] = None, json_mode: Optional[bool] = None,
              reasoning: Optional[bool] = None, suggested: bool = False, status: str = "active") -> LLMModel:
    """A catalogue row. ``tools=None`` stores NULL (not known), which an ORM insert would turn into the
    column's default, so it is written after the insert."""
    row = LLMModel(
        provider=serving_provider, serving_provider=serving_provider, model_id=model_id,
        display_name=name or model_id, context_window=32_768, max_output_tokens=4_096,
        input_cost_per_1k_tokens=0.001, output_cost_per_1k_tokens=0.002, status=status,
        supports_functions=bool(tools), supports_vision=vision, workspace_id=workspace_id,
        install_count=installs, is_featured=featured, input_modalities=modalities,
        supports_json_mode=json_mode, supports_reasoning=reasoning, is_suggested=suggested,
    )
    db.add(row)
    db.commit()
    if tools is None:
        db.execute(LLMModel.__table__.update().where(LLMModel.__table__.c.id == row.id)
                   .values(supports_functions=null()))
        db.commit()
        db.refresh(row)
    return row


def add_row(db: Any, workspace_id: Any, model: LLMModel, *, approval_status: str = "unreviewed",
            approved_roles: Optional[List[str]] = None, active: bool = True) -> None:
    """The workspace's own row of ``model`` (``workspace_models``)."""
    db.add(WorkspaceModel(workspace_id=workspace_id, model_id=model.id, is_active=active, source="marketplace",
                          approval_status=approval_status, approved_roles=approved_roles))
    db.commit()


def client_for(sessions: sessionmaker, workspace_id: Any) -> TestClient:
    """A test client for the marketplace's routes, as ``workspace_id``'s owner."""
    app = FastAPI()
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


def catalog(sessions: sessionmaker, workspace_id: Any, **params: Any) -> dict:
    """The catalogue's answer for ``workspace_id``; asserts it answered 200."""
    answer = client_for(sessions, workspace_id).get(CATALOG, params=params)
    assert answer.status_code == 200, answer.text
    return answer.json()


def routes(answer: dict) -> List[tuple]:
    """(serving provider, model id) of each model, in the answer's order."""
    return [(m["serving_provider"], m["model_id"]) for m in answer["models"]]


def by_id(answer: dict) -> dict:
    """Each model of the answer by its model id."""
    return {m["model_id"]: m for m in answer["models"]}


def statements(sessions: sessionmaker) -> List[str]:
    """Every SQL statement the engine runs from now on, recorded in order."""
    seen: List[str] = []
    event.listen(sessions.kw["bind"], "before_cursor_execute",
                 lambda _conn, _cursor, statement, *_rest: seen.append(statement))
    return seen
