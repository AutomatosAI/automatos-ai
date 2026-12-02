"""PRD-287 US-204: a workspace's named Azure deployment sizes and prices a call only on its own key.

The deployment's row describes the workspace's own Azure resource, and its price comes from the model
the workspace says it runs. So the readers that pick a row for a call use it only for a call on the
workspace's own key, whatever the guard before the call did:

- the price (``usage_tracker.resolve_price``, which ``UsageTracker.track`` asks with the call's
  ``is_byok``);
- the sizes (``model_size.sizing_row`` and ``route_row``) and the context guard's window
  (``get_context_window``, which a built manager's route asks with its ``is_byok``);
- where a reader is not told, the resolver's first tier answers (the workspace's own Azure key, its
  switch on: ``own_server_models.on_own_key``);
- after the workspace's own deployment comes the install's Azure row of that name (no workspace), then
  the read by name as before; another provider's rows are read as before.

In-memory SQLite over the real tables (``helpers_prd287_w2_azure``); no network.
"""
from __future__ import annotations

from collections import OrderedDict

import pytest

from core import context_guard
from core.context_guard import _DEFAULT_CONTEXT_WINDOW, get_context_window
from core.database import database
from core.llm import own_server_models as own
from core.llm import usage_tracker
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.manager import LLMManager
from core.llm.model_size import route_of, route_row, sizing_row
from tests.helpers_prd285_w1_own_server import add_priced_model
from tests.helpers_prd287_w2_azure import (
    AZURE,
    DEPLOYMENTS,
    GPT_4O,
    add_azure_workspace,
    add_catalogue_entry,
    azure_callable,
    client_for,
    set_switch,
    sqlite_sessions,
)

NAME = "claude-team"
WINDOW = GPT_4O["context_length"]
PRICE_PER_1K = GPT_4O["prompt_cost"] * 1_000


@pytest.fixture
def sessions(monkeypatch):
    azure_callable(monkeypatch)
    monkeypatch.setattr(context_guard, "_context_windows", OrderedDict())  # no window kept by another test
    return sqlite_sessions()


@pytest.fixture
def db(sessions):
    session = sessions()
    add_catalogue_entry(session, GPT_4O)
    yield session
    session.close()


@pytest.fixture
def named(sessions, db):
    """A workspace that named ``claude-team`` (it runs gpt-4o) on its own key."""
    workspace = add_azure_workspace(db)
    answer = client_for(sessions, workspace).post(DEPLOYMENTS, json={"model_id": NAME, "base_model": "gpt-4o"})
    assert answer.status_code == 201, answer.text
    db.expire_all()
    return workspace


def _deployments_window(row) -> bool:
    return row is not None and row.workspace_id is not None and row.context_window == WINDOW


# ── told whether the call is on the workspace's own key ───────────────────


def test_the_price_reads_the_deployment_only_for_a_call_on_the_workspaces_own_key(db, named):
    on_own_key = usage_tracker.resolve_price(db, NAME, AZURE, named, own_key=True)
    on_installs_key = usage_tracker.resolve_price(db, NAME, AZURE, named, own_key=False)

    assert (on_own_key["source"], on_own_key["input_per_1k"]) == ("route", pytest.approx(PRICE_PER_1K))
    assert on_installs_key["source"] != "route"


def test_the_sizes_read_the_deployment_only_for_a_call_on_the_workspaces_own_key(db, named):
    assert _deployments_window(sizing_row(db, NAME, AZURE, named, own_key=True))
    assert _deployments_window(route_row(db, NAME, AZURE, named, own_key=True))
    assert not _deployments_window(sizing_row(db, NAME, AZURE, named, own_key=False))
    assert not _deployments_window(route_row(db, NAME, AZURE, named, own_key=False))


def test_the_context_window_reads_the_deployment_only_for_a_call_on_the_workspaces_own_key(db, named):
    assert get_context_window(NAME, db, provider=AZURE, workspace_id=named, own_key=True) == WINDOW
    assert get_context_window(NAME, db, provider=AZURE, workspace_id=named, own_key=False) == _DEFAULT_CONTEXT_WINDOW


def test_the_usage_tracker_prices_with_the_calls_own_key(monkeypatch, sessions, named):
    asked = []

    def _price(_db, model_id, provider, workspace_id=None, own_key=None):
        asked.append((model_id, provider, workspace_id, own_key))
        return {"input_per_1k": 0.0, "output_per_1k": 0.0, "tier": "direct", "source": "none", "multiplier": 1.0,
                "model_id": model_id}

    monkeypatch.setattr(usage_tracker, "resolve_price", _price)
    monkeypatch.setattr(database, "SessionLocal", sessions)
    for is_byok in (False, True):
        usage_tracker.UsageTracker.track(workspace_id=named, model_id=NAME, provider=AZURE, input_tokens=1,
                                         output_tokens=1, is_byok=is_byok)

    assert asked == [(NAME, AZURE, named, False), (NAME, AZURE, named, True)]


@pytest.mark.parametrize("is_byok", [False, True])
def test_a_built_managers_route_carries_whether_it_is_on_the_workspaces_own_key(named, is_byok):
    llm_config = LLMConfig(provider=LLMProvider.AZURE, model=NAME, api_key="az-" + "k3",
                           base_url="https://example.openai.azure.com/openai/v1/")
    route = route_of(LLMManager(config=llm_config, workspace_id=named, is_byok=is_byok))

    assert route.window_args() == {"provider": AZURE, "workspace_id": named, "own_key": is_byok}


# ── not told: as the resolver would pick ───────────────────────────────────


def test_a_reader_not_told_reads_the_deployment_while_the_workspaces_own_key_is_in_use(db, named):
    assert own.on_own_key(db, named, AZURE) is True
    assert _deployments_window(sizing_row(db, NAME, AZURE, named))
    assert usage_tracker.resolve_price(db, NAME, AZURE, named)["source"] == "route"

    set_switch(db, named, AZURE, False)

    assert own.on_own_key(db, named, AZURE) is False
    assert not _deployments_window(sizing_row(db, NAME, AZURE, named))
    assert usage_tracker.resolve_price(db, NAME, AZURE, named)["source"] != "route"


def test_another_provider_is_read_as_before(db, named):
    assert own.deployment_row(db, "gpt-4o", named, "openai", own_key=True) is None
    assert own.on_own_key(db, None, AZURE) is False


# ── the install's own Azure rows ───────────────────────────────────────────


INSTALL_PER_1K = 0.001


def _install_row(db):
    """An Azure row that belongs to the install (no workspace: seeded, or kept from before)."""
    return add_priced_model(db, NAME, provider=AZURE, per_1k=INSTALL_PER_1K)


def _is_the_installs(row) -> bool:
    return row is not None and row.workspace_id is None and row.serving_provider == AZURE


def test_a_call_on_the_installs_key_is_sized_and_priced_by_the_installs_row(db, named):
    _install_row(db)

    assert _is_the_installs(sizing_row(db, NAME, AZURE, named, own_key=False))
    assert _is_the_installs(route_row(db, NAME, AZURE, named, own_key=False))
    price = usage_tracker.resolve_price(db, NAME, AZURE, named, own_key=False)
    assert (price["source"], price["input_per_1k"]) == ("route", pytest.approx(INSTALL_PER_1K))


def test_a_call_with_no_workspace_is_sized_and_priced_by_the_installs_row(db, named):
    _install_row(db)

    assert _is_the_installs(sizing_row(db, NAME, AZURE, None))
    assert usage_tracker.resolve_price(db, NAME, AZURE, None)["input_per_1k"] == pytest.approx(INSTALL_PER_1K)


def test_on_its_own_key_the_workspaces_deployment_comes_before_the_installs_row(db, named):
    _install_row(db)

    assert _deployments_window(sizing_row(db, NAME, AZURE, named, own_key=True))
    price = usage_tracker.resolve_price(db, NAME, AZURE, named, own_key=True)
    assert price["input_per_1k"] == pytest.approx(PRICE_PER_1K)


def test_on_its_own_key_with_no_deployment_of_the_name_the_installs_row_answers(db):
    _install_row(db)
    workspace = add_azure_workspace(db, name="Named nothing")

    assert _is_the_installs(sizing_row(db, NAME, AZURE, workspace, own_key=True))
    assert usage_tracker.resolve_price(db, NAME, AZURE, workspace, own_key=True)["source"] == "route"


def test_with_no_azure_row_of_the_name_the_read_by_name_answers_as_before(db, named):
    add_priced_model(db, NAME, provider="openrouter", per_1k=0.02)

    row = sizing_row(db, NAME, AZURE, named, own_key=False)
    assert (row.serving_provider, row.workspace_id) == ("openrouter", None)
    price = usage_tracker.resolve_price(db, NAME, AZURE, named, own_key=False)
    assert (price["source"], price["input_per_1k"]) == ("model", pytest.approx(0.02))


def test_another_providers_route_row_is_read_as_before(db, named):
    add_priced_model(db, "gpt-4o", provider="openai", per_1k=0.003)
    _install_row(db)

    row = route_row(db, "gpt-4o", "openai", named, own_key=True)
    assert (row.serving_provider, row.model_id) == ("openai", "gpt-4o")
    price = usage_tracker.resolve_price(db, "gpt-4o", "openai", named, own_key=True)
    assert (price["source"], price["input_per_1k"]) == ("route", pytest.approx(0.003))
