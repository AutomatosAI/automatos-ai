"""Shared set-up for the PRD-285 US-103 tests (``test_prd285_w1_*``): the models on your own model server.

An in-memory SQLite database over the real ORM tables (``workspaces``, ``llm_models``,
``workspace_models``, ``user_api_keys``, ``agents``), as ``test_prd284_bedrock_catalog_and_seeding.py``
builds it, and the rows those tests need: a workspace with or without its own server, the install's
models (no workspace) and a workspace's own models. The key's encryption is faked; no network.
"""
from __future__ import annotations

import sys
import types
from typing import Any, Optional
from uuid import UUID, uuid4

from sqlalchemy import create_engine, event
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from core.llm import own_server_models as own
from core.llm.providers import NO_KEY_PLACEHOLDER
from core.models.core import Agent, LLMModel, UserApiKey, WorkspaceModel
from core.models.workspaces import Workspace

OWN = "own_server"
SAVED = "http://10.0.0.5:8000/v1"
SAVED_HOST = "http://10.0.0.5:8000"
INSTALL_ADDRESS = "http://install-server:8000/v1"
WINDOW = 32_768


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(_type, _compiler, **_kw):
    return "JSON"


@compiles(PG_UUID, "sqlite")
def _compile_uuid_sqlite(_type, _compiler, **_kw):
    return "CHAR(36)"


def sqlite_sessions() -> sessionmaker:
    """A session factory over a fresh in-memory database holding the tables these tests use."""
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)

    @event.listens_for(engine, "connect")
    def _no_foreign_keys(dbapi_conn, _record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=OFF")
        cursor.close()

    for table in (Workspace.__table__, LLMModel.__table__, WorkspaceModel.__table__, UserApiKey.__table__,
                  Agent.__table__):
        table.create(bind=engine, checkfirst=True)
    return sessionmaker(bind=engine, expire_on_commit=False)


def keys_read_as_stored(monkeypatch) -> None:
    """The key's encryption, faked: a stored key reads back as it was stored."""
    monkeypatch.setitem(sys.modules, "core.credentials.encryption", types.SimpleNamespace(
        get_encryption_service=lambda: types.SimpleNamespace(decrypt=lambda stored: stored)))


def forget_every_check(monkeypatch) -> None:
    """A fresh "found recently" cache for the no-row-no-run check."""
    monkeypatch.setattr(own, "_found", {})


def add_workspace(db: Any, *, own_server: bool = False, name: str = "Studio", address: str = SAVED) -> UUID:
    """A workspace; with ``own_server`` it has saved its own model server (an active key with an
    address, the override switched on), as Settings → Model keys saves it."""
    workspace_id = uuid4()
    settings = {"byok_overrides": {OWN: True}} if own_server else {}
    db.add(Workspace(id=workspace_id, name=name, slug=f"ws-{workspace_id.hex[:8]}", is_active=True, settings=settings))
    if own_server:
        db.add(UserApiKey(workspace_id=workspace_id, provider=OWN, encrypted_key=NO_KEY_PLACEHOLDER,
                          base_url=address, display_name="Your own model server", is_active=True))
    db.commit()
    return workspace_id


def add_install_model(db: Any, model_id: str, *, window: int = WINDOW, status: str = own.ACTIVE) -> LLMModel:
    """A model on the install's own server (``OWN_MODEL_MODELS``): no workspace, free."""
    fields = own.row_fields(model_id, window, own.default_max_output_tokens(window), supports_functions=True,
                            supports_vision=False, display_name=None, workspace_id=None)
    row = LLMModel(**{**fields, "status": status})
    db.add(row)
    db.commit()
    return row


def add_workspace_model(db: Any, workspace_id: UUID, model_id: str, *, window: int = WINDOW) -> LLMModel:
    """A model a workspace added to its own server, installed for it (``POST /models`` without HTTP)."""
    fields = own.row_fields(model_id, window, own.default_max_output_tokens(window), supports_functions=True,
                            supports_vision=False, display_name=None, workspace_id=workspace_id)
    row = own.add_row(db, workspace_id, fields)
    db.commit()
    return row


def add_priced_model(db: Any, model_id: str, provider: str = "openrouter", per_1k: float = 0.01) -> LLMModel:
    """A paid route's row: what a same-named model on your own server must never be priced at."""
    row = LLMModel(provider=provider, serving_provider=provider, model_id=model_id, display_name=model_id,
                   context_window=WINDOW, max_output_tokens=4_096, input_cost_per_1k_tokens=per_1k,
                   output_cost_per_1k_tokens=per_1k, status=own.ACTIVE, sourcing="aggregator")
    db.add(row)
    db.commit()
    return row


def add_agent(db: Any, workspace_id: UUID, name: str, model_id: str, provider: Optional[str] = OWN) -> Agent:
    agent = Agent(name=name, slug=f"{name.lower().replace(' ', '-')}-{uuid4().hex[:6]}", agent_type="custom",
                  workspace_id=workspace_id, is_system_agent=False,
                  model_config={"provider": provider, "model_id": model_id})
    db.add(agent)
    db.commit()
    return agent
