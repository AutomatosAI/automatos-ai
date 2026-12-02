"""PRD-287 US-204 (D24): a named Azure deployment belongs to the workspace that named it.

Two workspaces each name a deployment ``claude-team`` on Azure, for different models (so different sizes
and prices); a third names none. In-memory SQLite over the real tables (``helpers_prd287_w2_azure``).
One workspace never sees, changes, removes, calls, or is sized or priced by another's deployment:

- every list (the deployments, ``/installed``, ``/models``, Auto's list, the registry) gives each
  workspace its own deployment of the name and nobody else's; a reader with no workspace lists none;
  the category counts (``/categories``) count the install's rows only;
- detail and install by name reach only the caller's own deployment;
- change and remove by row id reach only the caller's own row (404 otherwise), and another workspace's
  agent never blocks a removal;
- an agent can be saved only on a deployment its own workspace named;
- a call is sized (the agent's sizes and the context guard's window) and priced by the caller's own
  deployment, never by another's of the same name;
- a refusal from Azure retires nobody's deployment, and an agent's retired-route check still answers
  with two rows of one name.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core.llm import azure_deployments as azure
from core.llm import own_server_models as own
from core.llm.model_registry import ModelRegistry
from core.models.core import LLMModel, WorkspaceModel
from tests.helpers_prd285_w1_own_server import add_agent, add_priced_model
from tests.helpers_prd287_w2_azure import (
    AZURE,
    DEPLOYMENTS,
    GPT_4O,
    GPT_4O_MINI,
    MARKETPLACE,
    add_azure_workspace,
    add_catalogue_entry,
    azure_callable,
    client_for,
    deployments_named,
    sqlite_sessions,
)

NAME = "claude-team"
WINDOWS = {"first": GPT_4O["context_length"], "second": GPT_4O_MINI["context_length"]}


@pytest.fixture
def world(monkeypatch):
    """Two workspaces that named ``claude-team`` for different models, and one that named nothing; each
    calls Azure on its own key."""
    azure_callable(monkeypatch)
    sessions = sqlite_sessions()
    db = sessions()
    add_catalogue_entry(db, GPT_4O)
    add_catalogue_entry(db, GPT_4O_MINI)
    first, second, third = (add_azure_workspace(db, name=name) for name in ("First", "Second", "Third"))
    rows = {}
    for key, workspace, base_model in (("first", first, "gpt-4o"), ("second", second, "gpt-4o-mini")):
        answer = client_for(sessions, workspace).post(DEPLOYMENTS, json={"model_id": NAME, "base_model": base_model})
        assert answer.status_code == 201, answer.text
        rows[key] = answer.json()["id"]
    yield SimpleNamespace(db=db, sessions=sessions, first=first, second=second, third=third, rows=rows)
    db.close()


def _named(world):
    """(workspace, the window of its own deployment) for the two that named one."""
    return ((world.first, WINDOWS["first"]), (world.second, WINDOWS["second"]))


def _windows_of_the_name(listed) -> list:
    return [m["context_window"] for m in listed if m["model_id"] == NAME]


# ── sees ───────────────────────────────────────────────────────────────────


def test_every_list_gives_each_workspace_its_own_deployment_of_the_name_only(world):
    from modules.tools.discovery.handlers_marketplace import list_workspace_models

    for workspace, window in _named(world):
        client = client_for(world.sessions, workspace)
        assert _windows_of_the_name(client.get(DEPLOYMENTS).json()) == [window]
        assert _windows_of_the_name(client.get(f"{MARKETPLACE}/installed").json()) == [window]
        assert _windows_of_the_name(client.get(f"{MARKETPLACE}/models").json()) == [window]
        listed = asyncio.run(list_workspace_models(world.db, workspace, {}))["models"]
        assert [m["context_length"] for m in listed if m["model_id"] == NAME] == [window]
        registry = ModelRegistry(world.db, workspace)
        assert registry.get_model(NAME, provider=AZURE).context_window == window
        assert [m.context_window for m in registry.get_all_models() if m.model_id == NAME] == [window]


def test_a_workspace_that_named_nothing_and_a_reader_with_no_workspace_list_none(world):
    client = client_for(world.sessions, world.third)
    assert client.get(DEPLOYMENTS).json() == []
    assert _windows_of_the_name(client.get(f"{MARKETPLACE}/installed").json()) == []
    assert _windows_of_the_name(client.get(f"{MARKETPLACE}/models").json()) == []
    assert ModelRegistry(world.db, world.third).get_model(NAME, provider=AZURE) is None
    assert [m for m in ModelRegistry(world.db, None).get_all_models() if m.model_id == NAME] == []


def test_the_category_counts_are_the_installs_rows_only_never_a_workspaces_deployment(world):
    named_category = {row.category for row in deployments_named(world.db, NAME)}
    assert named_category == {"premium"}  # each deployment carries its catalogue entry's category
    add_priced_model(world.db, "openai/gpt-4o", provider="openrouter")
    world.db.query(LLMModel).filter_by(model_id="openai/gpt-4o").update({"category": "premium"})
    world.db.commit()

    for workspace in (world.first, world.second, world.third):
        counts = client_for(world.sessions, workspace).get(f"{MARKETPLACE}/categories").json()
        assert counts == [{"category": "premium", "count": 1}]


def test_detail_and_install_by_name_reach_the_callers_own_deployment_only(world):
    second = client_for(world.sessions, world.second)
    detail = second.get(f"{MARKETPLACE}/models/{NAME}", params={"provider": AZURE})
    assert (detail.status_code, detail.json()["model_family"]) == (200, "gpt-4o-mini")

    third = client_for(world.sessions, world.third)
    assert third.get(f"{MARKETPLACE}/models/{NAME}", params={"provider": AZURE}).status_code == 404
    assert third.post(f"{MARKETPLACE}/models/{NAME}/install", params={"provider": AZURE}).status_code == 404
    world.db.expire_all()
    assert world.db.query(WorkspaceModel).filter_by(workspace_id=world.third).count() == 0


# ── changes and removes ────────────────────────────────────────────────────


def test_another_workspaces_deployment_cannot_be_changed_or_removed(world):
    second = client_for(world.sessions, world.second)
    first_row = world.rows["first"]

    changed = second.patch(f"{DEPLOYMENTS}/{first_row}", json={"base_model": "gpt-4o-mini"})
    removed = second.delete(f"{DEPLOYMENTS}/{first_row}")

    assert (changed.status_code, changed.json()["detail"]) == (404, azure.NOT_NAMED_HERE)
    assert (removed.status_code, removed.json()["detail"]) == (404, azure.NOT_NAMED_HERE)
    rows = {row.workspace_id: row.model_family for row in deployments_named(world.db, NAME)}
    assert rows == {world.first: "gpt-4o", world.second: "gpt-4o-mini"}


def test_a_removal_is_never_blocked_by_another_workspaces_agent(world):
    add_agent(world.db, world.first, "First's analyst", NAME, provider=AZURE)

    assert client_for(world.sessions, world.second).delete(f"{DEPLOYMENTS}/{world.rows['second']}").status_code == 204

    assert [row.workspace_id for row in deployments_named(world.db, NAME)] == [world.first]
    assert client_for(world.sessions, world.first).delete(f"{DEPLOYMENTS}/{world.rows['first']}").status_code == 409


# ── calls ──────────────────────────────────────────────────────────────────


def test_an_agent_is_saved_only_on_a_deployment_its_own_workspace_named(world):
    from api.agent_model_config import checked_model_config

    agent = add_agent(world.db, world.third, "Third's analyst", "openai/gpt-4o-mini", provider="openrouter")
    with pytest.raises(HTTPException) as refused:
        checked_model_config(world.db, world.third, agent, {"provider": AZURE, "model_id": NAME})
    assert refused.value.status_code == 400 and NAME in refused.value.detail

    own_agent = add_agent(world.db, world.second, "Second's analyst", "openai/gpt-4o-mini", provider="openrouter")
    saved = checked_model_config(world.db, world.second, own_agent, {"provider": AZURE, "model_id": NAME})
    assert (saved["provider"], saved["model_id"]) == (AZURE, NAME)


def test_a_call_is_sized_and_priced_by_the_callers_own_deployment(world):
    from core.llm.model_size import route_row, sizing_row
    from core.llm.usage_tracker import resolve_price

    prices = {world.first: GPT_4O["prompt_cost"] * 1_000, world.second: GPT_4O_MINI["prompt_cost"] * 1_000}
    for workspace, window in _named(world):
        assert sizing_row(world.db, NAME, AZURE, workspace).context_window == window
        assert route_row(world.db, NAME, AZURE, workspace).context_window == window
        assert own.named_row(world.db, NAME, workspace, "azure_openai").workspace_id == workspace
        price = resolve_price(world.db, NAME, AZURE, workspace)
        assert (price["source"], price["input_per_1k"]) == ("route", pytest.approx(prices[workspace]))

    assert sizing_row(world.db, NAME, AZURE, world.third) is None
    assert own.named_row(world.db, NAME, world.third, AZURE) is None
    assert resolve_price(world.db, NAME, AZURE, world.third)["source"] != "route"


def test_the_context_guard_sizes_a_call_by_the_callers_own_deployment(world):
    from core.context_guard import get_context_window

    for workspace, window in _named(world):
        assert get_context_window(NAME, world.db, provider=AZURE, workspace_id=workspace) == window


def test_a_refusal_from_azure_retires_nobodys_deployment(world, monkeypatch):
    from core.database import database
    from core.llm import model_refusals

    monkeypatch.setattr(database, "SessionLocal", lambda: pytest.fail("a refusal was written"))
    assert model_refusals.remembers_refusals(AZURE) is False
    model_refusals.record_model_refusal(agent_id=None, provider=AZURE, model=NAME, said="DeploymentNotFound")

    agent = add_agent(world.db, world.first, "Analyst", NAME, provider=AZURE)
    assert model_refusals.unavailable_reason(world.db, agent) is None  # two rows of one name: never read by name
    world.db.expire_all()
    assert {row.status for row in world.db.query(LLMModel).filter_by(serving_provider=AZURE)} == {"active"}
