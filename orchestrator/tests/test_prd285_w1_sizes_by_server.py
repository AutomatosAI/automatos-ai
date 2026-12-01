"""PRD-285 US-104 (§5.4): every size comes from the row for the server that receives the call.

A model name on your own model server names one server's model. Two rows can carry one name: a
workspace's own (its server) and the install's (``OWN_MODEL_MODELS``), with different sizes. Each
reader that sizes a call now asks by provider and workspace:

- the window (``core.context_guard.get_context_window``), its cache included: two servers' rows
  with one name never share an entry;
- the context guard, through the call's manager (provider, workspace, the server its key sends to);
- an agent's output ceiling (``AgentFactory._model_ceiling``) and the settings tiers' readers;
- the registry (``ModelRegistry.get_model(..., provider="own_server")``) and the board's estimate
  (``core.llm.model_size.sizing_row``).

A read by name alone never returns an ``own_server`` row: the window, the ceiling, the registry, the
price by name. The table allows one ``own_server`` row per name until Wave 4 (§5.12) changes that
rule, so the database here is built without it: the readers must choose by server, never rely on it.
"""
from __future__ import annotations

import re

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from sqlalchemy.schema import CreateTable

from config import config
from core import context_guard as cg
from core.llm import own_server_models as own
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.manager import LLMManager
from core.llm.model_registry import ModelRegistry
from core.llm.model_size import route_row, sizing_row
from core.llm.providers import NO_KEY_PLACEHOLDER
from core.models.core import Agent, LLMModel, UserApiKey, WorkspaceModel
from core.models.workspaces import Workspace
# The helpers also register the SQLite types for JSONB and UUID, which the table's DDL needs here.
from tests.helpers_prd285_w1_own_server import SAVED, add_priced_model, add_workspace, keys_read_as_stored

OWN = "own_server"
NAME = "acme-local-7b"
INSTALL = {"window": 131_072, "max_output": 8_192}
WORKSPACE = {"window": 49_152, "max_output": 2_048}
DEFAULT = 128_000
UNIQUE_RULE = re.compile(r",\s*CONSTRAINT uq_llm_models_provider_model UNIQUE \([^)]*\)")


def _sessions_without_the_one_name_rule() -> sessionmaker:
    """The tables these tests use, ``llm_models`` without its (serving_provider, model_id) rule."""
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)

    @event.listens_for(engine, "connect")
    def _no_foreign_keys(dbapi_conn, _record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=OFF")
        cursor.close()

    ddl = str(CreateTable(LLMModel.__table__).compile(dialect=engine.dialect))
    without = UNIQUE_RULE.sub("", ddl)
    assert "uq_llm_models_provider_model" in ddl and "uq_llm_models_provider_model" not in without
    with engine.begin() as connection:
        connection.exec_driver_sql(without)
    for table in (Workspace.__table__, WorkspaceModel.__table__, UserApiKey.__table__, Agent.__table__):
        table.create(bind=engine, checkfirst=True)
    return sessionmaker(bind=engine, expire_on_commit=False)


def _own_row(db, workspace_id, sizes) -> LLMModel:
    row = LLMModel(**own.row_fields(NAME, sizes["window"], sizes["max_output"], supports_functions=True,
                                    supports_vision=False, display_name=None, workspace_id=workspace_id))
    db.add(row)
    db.commit()
    return row


@pytest.fixture
def world(monkeypatch):
    """A workspace on its own server and one on the install's, and one name on both servers."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "CONTEXT_FIT_MARGIN", 0.05)
    keys_read_as_stored(monkeypatch)
    monkeypatch.setattr(cg, "_context_windows", type(cg._context_windows)())
    db = _sessions_without_the_one_name_rule()()
    own_server, installs = add_workspace(db, own_server=True, name="Own"), add_workspace(db, name="Install")
    _own_row(db, None, INSTALL)
    _own_row(db, own_server, WORKSPACE)
    yield db, own_server, installs
    db.close()


def _manager(workspace_id, *, on_workspace_server: bool) -> LLMManager:
    llm_config = LLMConfig(provider=LLMProvider.OWN_SERVER, model=NAME, api_key=NO_KEY_PLACEHOLDER, max_tokens=1_024,
                           base_url=SAVED if on_workspace_server else None, endpoint_from_key=on_workspace_server)
    return LLMManager(config=llm_config, workspace_id=workspace_id)


def _factory(db):
    import logging

    from modules.agents.factory.agent_factory import AgentFactory

    factory = AgentFactory.__new__(AgentFactory)
    factory.db_session, factory.logger = db, logging.getLogger("test_prd285_w1_sizes_by_server")
    return factory


# ── one name, two servers ──────────────────────────────────────────────────


def test_each_call_gets_its_own_servers_window_even_through_the_cache(world):
    db, own_server, installs = world

    assert cg.get_context_window(NAME, db, provider=OWN, workspace_id=own_server) == WORKSPACE["window"]
    assert cg.get_context_window(NAME, db, provider=OWN, workspace_id=installs) == INSTALL["window"]
    assert cg.get_context_window(NAME, db, provider=OWN, workspace_id=own_server) == WORKSPACE["window"]  # kept
    assert cg.get_context_window(NAME, db, provider=OWN, serving=None) == INSTALL["window"]
    assert {cg.own_server_window_key(own_server, NAME), cg.own_server_window_key(None, NAME)} <= set(cg._context_windows)

    own.forget(own_server, NAME)  # a change or a removal on the workspace's server
    assert cg.own_server_window_key(own_server, NAME) not in cg._context_windows
    assert cg.own_server_window_key(None, NAME) in cg._context_windows


def test_the_context_guard_sizes_each_call_by_its_own_server(world):
    db, own_server, installs = world

    on_own, _threshold, _turns = cg._guard_sizes(NAME, db, _manager(own_server, on_workspace_server=True))
    on_install, _threshold, _turns = cg._guard_sizes(NAME, db, _manager(installs, on_workspace_server=False))

    assert (on_own, on_install) == (WORKSPACE["window"], INSTALL["window"])


def test_an_agents_ceiling_and_the_settings_tiers_read_the_row_for_their_server(world, monkeypatch):
    db, own_server, installs = world
    factory = _factory(db)

    assert factory._model_ceiling(NAME, OWN, own_server) == WORKSPACE["max_output"]
    assert factory._model_ceiling(NAME, OWN, installs) == INSTALL["max_output"]

    settings = {("orchestrator_llm", "provider"): OWN, ("orchestrator_llm", "model"): NAME,
                ("system_llm", "provider"): OWN, ("system_llm", "model"): NAME}
    monkeypatch.setattr("core.llm.manager.get_system_setting", lambda c, k, d=None: settings.get((c, k), d))
    for tier in (factory._get_default_llm_config_from_settings, factory._get_system_llm_config_from_settings):
        assert (tier(own_server)["context_window"], tier(own_server)["output_ceiling"]) == (
            WORKSPACE["window"], WORKSPACE["max_output"])
        assert (tier(installs)["context_window"], tier(installs)["output_ceiling"]) == (
            INSTALL["window"], INSTALL["max_output"])


def test_the_registry_and_the_board_estimate_read_the_row_for_the_callers_server(world):
    db, own_server, installs = world

    assert ModelRegistry(db, own_server).get_model(NAME, provider=OWN).context_window == WORKSPACE["window"]
    assert ModelRegistry(db, installs).get_model(NAME, provider=OWN).context_window == INSTALL["window"]
    assert ModelRegistry(db).get_model(NAME, provider=OWN).context_window == INSTALL["window"]  # no workspace
    assert sizing_row(db, NAME, OWN, own_server).max_output_tokens == WORKSPACE["max_output"]
    assert route_row(db, NAME, OWN, installs).max_output_tokens == INSTALL["max_output"]


# ── a name alone never answers with an own_server row ──────────────────────


def test_a_name_alone_never_reads_an_own_server_row(world):
    db, _own_server, _installs = world

    assert cg.get_context_window(NAME, db) == DEFAULT
    assert _factory(db)._model_ceiling(NAME) is None
    assert ModelRegistry(db).get_model(NAME) is None
    assert sizing_row(db, NAME) is None and route_row(db, NAME) is None


def test_a_name_alone_reads_another_providers_row_of_that_name(world):
    db, _own_server, _installs = world
    add_priced_model(db, NAME)  # an OpenRouter row: 32,768 tokens, 4,096 out

    assert cg.get_context_window(NAME, db) == 32_768
    assert _factory(db)._model_ceiling(NAME) == 4_096
    assert ModelRegistry(db).get_model(NAME).provider == "openrouter"
    assert _factory(db)._model_ceiling(NAME, "openrouter", None) == 4_096


def test_a_call_on_your_own_server_is_priced_without_reading_a_row():
    from core.llm.usage_tracker import resolve_price

    class _Unreadable:
        def query(self, *_a):
            raise AssertionError("a row was read to price a call on your own model server")

    price = resolve_price(_Unreadable(), NAME, OWN)
    assert (price["input_per_1k"], price["output_per_1k"]) == (0.0, 0.0)


def test_a_price_by_name_never_comes_from_an_own_server_row(world):
    from core.llm.usage_tracker import resolve_price

    db, _own_server, _installs = world
    assert resolve_price(db, NAME, None)["source"] != "model"  # the own rows' explicit 0 is one server's
