"""PRD-287 R9: a refusal on a workspace's own key never retires the shared row.

``model_refusals.record_model_refusal`` deprecates the catalogue route a provider refused for good
(F141). A workspace's key adds, it never takes away: a refusal on a workspace's own key says what that
key may call, so the shared row is left as it is and only the agent that asked is stamped. A refusal on
the install's key retires the install's row only, never a row a workspace named. ``LLMManager`` says
which key the refused call ran on (its ``is_byok``).

The record runs on the real schema (Postgres in CI), in a temporary copy of ``llm_models`` this test
controls, as ``test_f141_a_refused_model_is_remembered`` does.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.llm.clients.openai_compatible_client import ProviderModelUnavailableError
from core.models import Agent

MODEL = "moonshotai/kimi-k3"
SAID = f"No endpoints found for {MODEL}."


class _Borrowed:
    """The writer opens its own session; here it borrows the test's, which rolls back."""

    def __init__(self, session):
        self._session = session

    def execute(self, *args, **kwargs):
        return self._session.execute(*args, **kwargs)

    def commit(self):
        self._session.flush()

    def rollback(self):
        pass

    def close(self):
        pass


@pytest.fixture
def db(db_session, monkeypatch):
    from core.database import database

    db_session.execute(text("CREATE TEMP TABLE llm_models (LIKE public.llm_models INCLUDING DEFAULTS)"))
    monkeypatch.setattr(database, "SessionLocal", lambda: _Borrowed(db_session))
    return db_session


def _route(db, workspace_id=None):
    db.execute(text("INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
                    "max_output_tokens, status, workspace_id) VALUES ('moonshotai', 'openrouter', :m, :m, 200000, "
                    "8000, 'active', CAST(:ws AS uuid))"), {"m": MODEL, "ws": workspace_id})


def _statuses(db) -> dict:
    rows = db.execute(text("SELECT workspace_id, status FROM llm_models WHERE model_id = :m"), {"m": MODEL})
    return {(str(ws) if ws else None): status for ws, status in rows}


def _agent(db, ws):
    agent = Agent(name="ANALYST", agent_type="chatbot", description="", status="active", configuration={},
                  model_config={"provider": "openrouter", "model_id": MODEL}, workspace_id=ws, created_by="test",
                  owner_type="workspace", owner_id=str(ws))
    db.add(agent)
    db.flush()
    return agent


def test_a_refusal_on_a_workspaces_own_key_leaves_the_shared_row_and_stamps_the_agent(db, seed_workspace):
    from core.llm.model_refusals import record_model_refusal, unavailable_reason

    ws = UUID(seed_workspace())
    _route(db)
    analyst = _agent(db, ws)

    record_model_refusal(agent_id=analyst.id, provider="openrouter", model=MODEL, said=SAID, own_key=True)

    assert _statuses(db) == {None: "active"}
    config = db.execute(text("SELECT model_config FROM agents WHERE id = :id"), {"id": analyst.id}).scalar()
    assert config["unavailable"]["model_id"] == MODEL
    assert unavailable_reason(db, NS(name="ANALYST", configuration={}, model_config=config)) == (
        f"ANALYST's model {MODEL} is not available from its provider")


def test_a_refusal_on_the_installs_key_retires_the_installs_row_only(db, seed_workspace):
    from core.llm.model_refusals import record_model_refusal

    named = seed_workspace()
    _route(db)
    _route(db, named)

    record_model_refusal(agent_id=None, provider="openrouter", model=MODEL, said=SAID)

    assert _statuses(db) == {None: "deprecated", named: "active"}


@pytest.mark.parametrize("is_byok", [True, False])
def test_the_llm_manager_says_which_key_the_refused_call_ran_on(monkeypatch, is_byok):
    from core.llm import model_refusals
    from core.llm.manager import LLMManager

    recorded = []
    monkeypatch.setattr(model_refusals, "record_model_refusal", lambda **kwargs: recorded.append(kwargs))

    class _Provider:
        async def generate_response(self, messages, tools=None):
            raise ProviderModelUnavailableError("OpenRouter does not offer the model", provider="openrouter",
                                                model=MODEL, definitive=True, said=SAID)

    manager = object.__new__(LLMManager)
    manager.config, manager._tracking_ctx = NS(model=MODEL), {"agent_id": 302, "is_byok": is_byok}
    manager.provider = _Provider()
    monkeypatch.setattr(manager, "_ensure_provider_initialized", lambda: None, raising=False)
    monkeypatch.setattr(manager, "_track_usage", lambda *args, **kwargs: None, raising=False)
    with pytest.raises(ProviderModelUnavailableError):
        asyncio.run(LLMManager.generate_response(manager, [{"role": "user", "content": "hi"}]))

    assert [entry["own_key"] for entry in recorded] == [is_byok]
