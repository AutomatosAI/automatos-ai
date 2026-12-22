"""PRD-287 US-204 (D13): an owner or admin names the workspace's Azure OpenAI deployments.

``/api/marketplace/llm/azure/deployments`` (list, name, change, remove) over an in-memory SQLite database
(``helpers_prd287_w2_azure``). What is pinned here:

- a deployment is named with the model it runs; it is this workspace's and active, its row is the model
  named (no ``workspace_models`` row, PRD-287 US-306), and its
  size, price, abilities and facts are borrowed from the catalogue's entry for that model (OpenRouter's
  cache, matched exactly: ``openai/<name>`` for a bare name); with no entry they stay empty, or the size is
  what the person typed, judged by the one size rule;
- a change of the model it runs borrows again and keeps nothing of the last model; the name cannot change;
- a deployment an agent uses cannot be removed, and the answer names the agents; one no agent uses is,
  with a ``workspace_models`` row an earlier release wrote for it;
- a name the workspace already named is a 409; under an install lock the lock refuses (422); a control
  character in a name is refused (a workspace with no Azure key of its own: ``..._azure_own_key_only``);
- an agent saved on a named deployment keeps Azure and the deployment's name, and the Azure client sends
  that name as the model; a deployment the workspace did not name is refused with where to name it.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from config import config
from core.llm import azure_deployments as azure
from core.llm import own_server_models as own
from core.models.core import WorkspaceModel
from tests.helpers_prd285_w1_own_server import add_agent
from tests.helpers_prd287_w2_azure import (
    AZURE,
    AZURE_KEY_VALUE,
    DEPLOYMENTS,
    GPT_4O,
    GPT_4O_MINI,
    add_azure_workspace,
    add_catalogue_entry,
    azure_callable,
    client_for,
    deployments_named,
    sqlite_sessions,
)

NAME = "claude-team"  # a deployment's name that reads like another vendor's model: Azure keeps it as given


@pytest.fixture
def sessions(monkeypatch):
    azure_callable(monkeypatch)
    return sqlite_sessions()


@pytest.fixture
def db(sessions):
    session = sessions()
    yield session
    session.close()


def _name(client, model_id=NAME, base_model="gpt-4o", **extra):
    return client.post(DEPLOYMENTS, json={"model_id": model_id, "base_model": base_model, **extra})


# ── naming one ─────────────────────────────────────────────────────────────


def test_a_named_deployment_is_this_workspaces_and_borrows_its_models_facts(sessions, db):
    add_catalogue_entry(db, GPT_4O)
    workspace = add_azure_workspace(db)

    # a typed size: the entry's wins
    answer = _name(client_for(sessions, workspace), f"  {NAME} ", context_window=1_000)

    assert answer.status_code == 201, answer.text
    body = answer.json()
    assert (body["model_id"], body["serving_provider"], body["model_family"]) == (NAME, AZURE, "gpt-4o")
    assert "is_installed" not in body  # PRD-287 §4.3
    (row,) = deployments_named(db, NAME)
    assert (row.workspace_id, row.status, row.provider, row.external_id) == (workspace, "active", AZURE, NAME)
    assert (row.context_window, row.max_output_tokens) == (120_000, 16_384)
    assert row.input_cost_per_1k_tokens == pytest.approx(0.0025)
    assert row.output_cost_per_1k_tokens == pytest.approx(0.01)
    assert (row.supports_functions, row.supports_vision, row.supports_json_mode, row.supports_reasoning) == (
        True, True, True, False)
    assert row.input_modalities == ["text", "image"]
    assert db.query(WorkspaceModel).filter_by(workspace_id=workspace).count() == 0  # US-306: the row is the model
    assert [d["model_id"] for d in client_for(sessions, workspace).get(DEPLOYMENTS).json()] == [NAME]


def test_with_no_catalogue_entry_the_facts_stay_empty_and_the_size_is_what_was_typed(sessions, db):
    workspace = add_azure_workspace(db)
    client = client_for(sessions, workspace)

    assert _name(client, "plain", "our-own-tune").status_code == 201
    assert _name(client, "sized", "our-own-tune", context_window=32_768).status_code == 201

    (plain,) = deployments_named(db, "plain")
    assert (plain.context_window, plain.max_output_tokens) == (0, 0)
    assert (plain.input_cost_per_1k_tokens, plain.output_cost_per_1k_tokens) == (None, None)
    assert (plain.supports_functions, plain.supports_vision, plain.input_modalities) == (None, None, None)
    (sized,) = deployments_named(db, "sized")
    assert (sized.context_window, sized.max_output_tokens) == (32_768, 4_096)  # the default: a quarter, at most 4,096


def test_a_typed_size_that_leaves_no_room_to_read_is_refused(sessions, db):
    workspace = add_azure_workspace(db)
    answer = _name(client_for(sessions, workspace), base_model="our-own-tune",
                   context_window=8_000, max_output_tokens=7_999)
    assert answer.status_code == 422 and "context window" in answer.json()["detail"]
    assert deployments_named(db, NAME) == []


def test_a_name_looks_up_its_model_as_openais_then_as_written():
    assert azure.twin_ids("gpt-4o") == ["openai/gpt-4o", "gpt-4o"]
    assert azure.twin_ids("meta-llama/llama-3.3-70b") == ["meta-llama/llama-3.3-70b"]


# ── refused ────────────────────────────────────────────────────────────────


def test_a_name_this_workspace_already_named_is_a_409(sessions, db):
    client = client_for(sessions, add_azure_workspace(db))
    assert _name(client).status_code == 201
    again = _name(client, base_model="gpt-4o-mini")
    assert (again.status_code, again.json()["detail"]) == (409, own.ALREADY_ADDED.format(model_id=NAME))
    assert len(deployments_named(db, NAME)) == 1


def test_under_an_install_lock_the_lock_refuses_a_deployment(monkeypatch, sessions, db):
    from core.llm import model_policy_install

    lock = SimpleNamespace(provider="bedrock", allowed_models=("eu.amazon.nova-lite-v1:0",),
                           allows_provider=lambda provider: provider == "bedrock")
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: lock)
    answer = _name(client_for(sessions, add_azure_workspace(db)))
    assert answer.status_code == 422 and "install model policy" in answer.json()["detail"]
    assert deployments_named(db, NAME) == []


@pytest.mark.parametrize("body", [{"model_id": "prod\nchat", "base_model": "gpt-4o"},
                                  {"model_id": "prod", "base_model": "gpt-4o\x07"},
                                  {"model_id": "   ", "base_model": "gpt-4o"}])
def test_a_name_with_a_control_character_or_none_at_all_is_refused(sessions, db, body):
    answer = client_for(sessions, add_azure_workspace(db)).post(DEPLOYMENTS, json=body)
    assert answer.status_code == 422
    assert deployments_named(db, body["model_id"]) == []


# ── changing one ───────────────────────────────────────────────────────────


def test_changing_the_model_it_runs_borrows_again_and_keeps_nothing_of_the_last(sessions, db):
    add_catalogue_entry(db, GPT_4O)
    add_catalogue_entry(db, GPT_4O_MINI)
    client = client_for(sessions, add_azure_workspace(db))
    row_id = _name(client).json()["id"]

    smaller = client.patch(f"{DEPLOYMENTS}/{row_id}", json={"base_model": "gpt-4o-mini", "display_name": "Team"})
    assert smaller.status_code == 200, smaller.text
    assert (smaller.json()["model_family"], smaller.json()["display_name"]) == ("gpt-4o-mini", "Team")
    (row,) = deployments_named(db, NAME)
    assert (row.context_window, row.supports_vision, row.input_modalities) == (64_000, False, ["text"])

    unknown = client.patch(f"{DEPLOYMENTS}/{row_id}", json={"base_model": "our-own-tune"})
    assert unknown.status_code == 200
    (row,) = deployments_named(db, NAME)
    assert (row.context_window, row.input_cost_per_1k_tokens, row.supports_functions) == (0, None, None)
    assert row.display_name == "Team"


def test_a_deployments_name_cannot_change(sessions, db):
    client = client_for(sessions, add_azure_workspace(db))
    row_id = _name(client).json()["id"]
    answer = client.patch(f"{DEPLOYMENTS}/{row_id}", json={"model_id": "renamed"})
    assert (answer.status_code, answer.json()["detail"]) == (422, own.NAME_FIXED)
    assert [row.model_id for row in deployments_named(db, NAME)] == [NAME]


# ── removing one ───────────────────────────────────────────────────────────


def test_a_deployment_in_use_cannot_be_removed_and_the_answer_names_the_agents(sessions, db):
    workspace = add_azure_workspace(db)
    client = client_for(sessions, workspace)
    row_id = _name(client).json()["id"]
    add_agent(db, workspace, "Analyst", NAME, provider=AZURE)
    add_agent(db, workspace, "Writer", NAME, provider="azure_openai")  # an alias of Azure counts

    answer = client.delete(f"{DEPLOYMENTS}/{row_id}")

    assert (answer.status_code, answer.json()["detail"]) == (
        409, own.in_use_sentence(NAME, ["Analyst", "Writer"]))
    assert len(deployments_named(db, NAME)) == 1


def test_a_deployment_no_agent_uses_is_removed_with_the_install_an_earlier_release_wrote(sessions, db):
    workspace = add_azure_workspace(db)
    client = client_for(sessions, workspace)
    row_id = _name(client).json()["id"]
    db.add(WorkspaceModel(workspace_id=workspace, model_id=row_id, is_active=True, source="marketplace"))
    db.commit()  # as a release before PRD-287 US-306 wrote it
    add_agent(db, workspace, "On another provider", NAME, provider="openai")

    assert client.delete(f"{DEPLOYMENTS}/{row_id}").status_code == 204
    assert deployments_named(db, NAME) == []
    assert db.query(WorkspaceModel).filter_by(workspace_id=workspace).count() == 0


# ── an agent on a named deployment ─────────────────────────────────────────


def test_an_agent_saved_on_a_named_deployment_calls_azure_with_that_name(monkeypatch, sessions, db):
    from api.agent_model_config import checked_model_config

    workspace = add_azure_workspace(db)
    assert _name(client_for(sessions, workspace)).status_code == 201
    agent = add_agent(db, workspace, "Analyst", "openai/gpt-4o-mini", provider="openrouter")

    saved = checked_model_config(db, workspace, agent, {"provider": "azure_openai", "model_id": NAME})

    assert (saved["provider"], saved["model_id"]) == (AZURE, NAME)
    provider, model = _activated(monkeypatch, saved)
    assert (provider, model) == (AZURE, NAME)  # never moved to another vendor's API
    assert _sent_model(monkeypatch, model) == NAME


def test_a_deployment_this_workspace_did_not_name_is_refused_with_where_to_name_it(db):
    from api.agent_model_config import checked_model_config

    workspace = add_azure_workspace(db)
    agent = add_agent(db, workspace, "Analyst", "openai/gpt-4o-mini", provider="openrouter")

    with pytest.raises(HTTPException) as refused:
        checked_model_config(db, workspace, agent, {"provider": AZURE, "model_id": NAME})

    assert refused.value.status_code == 400
    assert refused.value.detail == own.NOT_NAMED.format(model_id=NAME, label="Azure OpenAI (Microsoft Foundry)")


def _activated(monkeypatch, saved: dict) -> tuple:
    """(provider, model) the agent factory runs a saved model config as, with a workspace Azure key."""
    from core.llm.key_resolver import ResolvedKey
    from modules.agents.factory.agent_factory import AgentFactory

    factory = AgentFactory(db_session=MagicMock())
    monkeypatch.setattr(factory, "_platform_unfunded", lambda _ws: None)
    key = ResolvedKey(api_key=AZURE_KEY_VALUE, source="byok", is_byok=True, provider=AZURE)

    async def _resolve(provider, agent_name="", workspace_id=None, own_keys_only=False):
        return key if provider == AZURE else None

    monkeypatch.setattr(factory, "_resolve_api_key", _resolve)
    provider, model, _resolved = asyncio.run(factory._activation_key(
        {"provider": saved["provider"], "model": saved["model_id"]}, "Analyst", "ws-1"))
    return provider, model


def _sent_model(monkeypatch, model: str) -> str:
    """The ``model`` the Azure client sends to Chat Completions for a call on ``model``."""
    from core.llm.clients import azure_client
    from core.llm.clients.base import LLMConfig, LLMProvider

    sent = {}
    answer = SimpleNamespace(model=model, choices=[], usage=None)
    completions = SimpleNamespace(create=lambda **kwargs: sent.update(kwargs) or answer)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(azure_client, "OpenAI", lambda **_kw: SimpleNamespace(chat=SimpleNamespace(
        completions=completions)))
    client = azure_client.AzureProvider(LLMConfig(provider=LLMProvider.AZURE, model=model, api_key=AZURE_KEY_VALUE,
                                                  base_url="https://example.openai.azure.com/openai/v1/"))
    client._complete([{"role": "user", "content": "hello"}])
    return sent["model"]


def test_the_routes_are_in_the_route_manifest_and_mounted():
    import json
    from pathlib import Path

    from router_manifest import MANIFEST_ROUTERS, RouterSpec

    manifest = json.loads((Path(__file__).resolve().parents[1] / "reports" / "route-manifest.json").read_text())
    for method, path in (("GET", DEPLOYMENTS), ("POST", DEPLOYMENTS), ("PATCH", f"{DEPLOYMENTS}/{{model_row_id}}"),
                         ("DELETE", f"{DEPLOYMENTS}/{{model_row_id}}")):
        assert {"method": method, "path": path} in manifest["routes"]
    assert manifest["route_count"] == len(manifest["routes"])
    assert RouterSpec("api.azure_deployments") in MANIFEST_ROUTERS


# ── limits ─────────────────────────────────────────────────────────────────


def test_a_shown_name_with_a_control_character_is_refused_on_add_and_on_change(sessions, db):
    client = client_for(sessions, add_azure_workspace(db))
    added = _name(client, display_name="Team\nchat")
    assert (added.status_code, added.json()["detail"]) == (422, own.NAME_HAS_CONTROL_CHARACTERS)
    assert deployments_named(db, NAME) == []

    row_id = _name(client, display_name="Team").json()["id"]
    changed = client.patch(f"{DEPLOYMENTS}/{row_id}", json={"display_name": "Team\x07"})
    assert (changed.status_code, changed.json()["detail"]) == (422, own.NAME_HAS_CONTROL_CHARACTERS)
    assert [row.display_name for row in deployments_named(db, NAME)] == ["Team"]


def test_a_workspace_names_no_more_than_the_most_it_may(monkeypatch, sessions, db):
    monkeypatch.setattr(azure, "MAX_DEPLOYMENTS_PER_WORKSPACE", 2)
    workspace = add_azure_workspace(db)
    client = client_for(sessions, workspace)
    first = _name(client, "first").json()["id"]
    assert _name(client, "second").status_code == 201

    refused = _name(client, "third")

    assert (refused.status_code, refused.json()["detail"]) == (409, azure.TOO_MANY)
    assert deployments_named(db, "third") == []
    assert len(deployments_named(db, "first") + deployments_named(db, "second")) == 2
    assert client_for(sessions, add_azure_workspace(db, name="Other")).post(
        DEPLOYMENTS, json={"model_id": "third", "base_model": "gpt-4o"}).status_code == 201  # per workspace
    assert client.delete(f"{DEPLOYMENTS}/{first}").status_code == 204
    assert _name(client, "third").status_code == 201
