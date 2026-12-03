"""PRD-287 US-307 (D29): a deployment on the install's own Azure is every workspace's; a workspace's own
deployment of the same name stays that workspace's.

The install names ``team-gpt`` for gpt-4o-mini. One workspace (``named``) names its own ``team-gpt`` for
gpt-4o on its own key; one (``keyed``) has its own Azure key and named nothing; one (``plain``) has no Azure
key. In-memory SQLite over the real tables (``helpers_prd287_w3_install_azure``). Pinned here:

- every workspace lists the install's deployment (the one list rule, ``listed_clause``, and the registry);
  a reader with no workspace finds it too; a workspace whose Azure calls go out on the install's key can
  save an agent on it, and one on its own Azure key cannot (``model_choice.deployment_lane_reason``);
- the workspace that named its own lists, saves and is sized and priced by its own on its own key, and its
  call off that key is refused, never served by the install's row; the install's row is not listed beside
  its own;
- a call on the install's key from any other workspace passes the call check and is sized (the sizes and
  the context guard's window) and priced from the install's row;
- the workspace's own row is still private: no other workspace lists, saves, or is sized or priced by it;
- a change or a removal of the install's deployment is seen by the context guard's window at once, for
  every workspace, without waiting for the window to expire.
"""
from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core import context_guard
from core.context_guard import get_context_window
from core.llm import own_server_models as own
from core.llm import usage_tracker
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.model_registry import ModelRegistry
from core.llm.model_size import route_row, sizing_row
from core.models.core import LLMModel
from services.model_choice import DEPLOYMENT_LANE_MESSAGES, REASON_INSTALL_DEPLOYMENT_ON_OWN_KEY
from tests.helpers_prd285_w1_own_server import add_agent
from tests.helpers_prd287_w2_azure import (
    AZURE,
    DEPLOYMENTS,
    GPT_4O,
    GPT_4O_MINI,
    add_azure_workspace,
    add_catalogue_entry,
    azure_callable,
)
from tests.helpers_prd287_w3_install_azure import (
    INSTALL_DEPLOYMENTS,
    INSTALL_ENDPOINT,
    INSTALL_KEY_VALUE,
    admin_client,
    install_has_azure,
    install_sessions,
    name_on_install,
)

NAME = "team-gpt"
INSTALL_WINDOW, OWN_WINDOW = GPT_4O_MINI["context_length"], GPT_4O["context_length"]
INSTALL_PER_1K, OWN_PER_1K = GPT_4O_MINI["prompt_cost"] * 1_000, GPT_4O["prompt_cost"] * 1_000


@pytest.fixture
def world(monkeypatch):
    azure_callable(monkeypatch)
    install_has_azure(monkeypatch)
    monkeypatch.setattr(context_guard, "_context_windows", OrderedDict())  # no window kept by another test
    monkeypatch.setattr(own, "_not_named", {})
    sessions = install_sessions()
    monkeypatch.setattr(own, "_open_session", sessions)  # the call check reads in a session of its own
    db = sessions()
    add_catalogue_entry(db, GPT_4O)
    add_catalogue_entry(db, GPT_4O_MINI)
    named, keyed = add_azure_workspace(db, name="Named"), add_azure_workspace(db, name="Keyed")
    plain = add_azure_workspace(db, name="Plain", own_key=False)
    admin = admin_client(sessions, plain)
    install_row = name_on_install(admin, NAME, base_model="gpt-4o-mini")
    assert install_row.status_code == 201, install_row.text
    own_row = admin_client(sessions, named).post(DEPLOYMENTS, json={"model_id": NAME, "base_model": "gpt-4o"})
    assert own_row.status_code == 201, own_row.text
    db.expire_all()
    yield SimpleNamespace(db=db, sessions=sessions, admin=admin, named=named, keyed=keyed, plain=plain,
                          install_id=install_row.json()["id"], own_id=own_row.json()["id"])
    db.close()


def _listed(db, workspace) -> list:
    """(workspace_id, window) of every Azure row of the name ``workspace`` lists (the one list rule)."""
    rows = (db.query(LLMModel)
            .filter(LLMModel.serving_provider == AZURE, LLMModel.model_id == NAME, own.listed_clause(db, workspace))
            .all())
    return sorted(((row.workspace_id, row.context_window) for row in rows), key=str)


def _saved(world, workspace) -> dict:
    from api.agent_model_config import checked_model_config

    agent = add_agent(world.db, workspace, "Analyst", "openai/gpt-4o-mini", provider="openrouter")
    return checked_model_config(world.db, workspace, agent, {"provider": AZURE, "model_id": NAME})


def _call_config() -> LLMConfig:
    return LLMConfig(provider=LLMProvider.AZURE, model=NAME, api_key=INSTALL_KEY_VALUE, base_url=INSTALL_ENDPOINT)


# ── every workspace chooses the install's deployment ───────────────────────


def test_every_other_workspace_lists_the_installs_deployment_and_only_it(world):
    for workspace in (world.keyed, world.plain):
        assert _listed(world.db, workspace) == [(None, INSTALL_WINDOW)]
        registry = ModelRegistry(world.db, workspace)
        assert registry.get_model(NAME, provider=AZURE).context_window == INSTALL_WINDOW
        assert [m.context_window for m in registry.get_all_models() if m.model_id == NAME] == [INSTALL_WINDOW]
    assert _listed(world.db, None) == [(None, INSTALL_WINDOW)]  # a reader with no workspace
    assert own.named_row(world.db, NAME, None, AZURE).workspace_id is None


def test_a_workspace_on_the_installs_key_saves_an_agent_on_the_installs_deployment(world):
    saved = _saved(world, world.plain)
    assert (saved["provider"], saved["model_id"]) == (AZURE, NAME)
    assert own.named_row(world.db, NAME, world.plain, AZURE).workspace_id is None


def test_a_workspace_on_its_own_azure_key_is_refused_the_installs_deployment_with_the_way_out(world):
    assert own.named_row(world.db, NAME, world.keyed, AZURE).workspace_id is None
    with pytest.raises(HTTPException) as refused:
        _saved(world, world.keyed)

    message = DEPLOYMENT_LANE_MESSAGES[REASON_INSTALL_DEPLOYMENT_ON_OWN_KEY].format(name="Azure")
    assert (refused.value.status_code, refused.value.detail) == (422, message)


def test_a_call_on_the_installs_key_passes_and_is_sized_and_priced_by_the_installs_row(world):
    own.refuse_a_model_not_added(_call_config(), world.plain, is_byok=False)  # no refusal: the install's own

    for told in (False, None):  # told it is the install's key, or read as the resolver would pick
        row = sizing_row(world.db, NAME, AZURE, world.plain, own_key=told)
        assert (row.workspace_id, row.context_window) == (None, INSTALL_WINDOW)
        assert route_row(world.db, NAME, AZURE, world.plain, own_key=told).workspace_id is None
        price = usage_tracker.resolve_price(world.db, NAME, AZURE, world.plain, own_key=told)
        assert (price["source"], price["input_per_1k"]) == ("route", pytest.approx(INSTALL_PER_1K))
        assert get_context_window(NAME, world.db, provider=AZURE, workspace_id=world.plain,
                                  own_key=told) == INSTALL_WINDOW


# ── the same name: the workspace's own first, the install's for the others ─


def test_the_workspace_that_named_its_own_lists_saves_and_is_served_by_its_own(world):
    assert _listed(world.db, world.named) == [(world.named, OWN_WINDOW)]  # the install's is not beside it
    assert own.named_row(world.db, NAME, world.named, AZURE).workspace_id == world.named
    assert ModelRegistry(world.db, world.named).get_model(NAME, provider=AZURE).context_window == OWN_WINDOW
    assert _saved(world, world.named)["model_id"] == NAME

    assert sizing_row(world.db, NAME, AZURE, world.named, own_key=True).context_window == OWN_WINDOW
    price = usage_tracker.resolve_price(world.db, NAME, AZURE, world.named, own_key=True)
    assert price["input_per_1k"] == pytest.approx(OWN_PER_1K)
    assert get_context_window(NAME, world.db, provider=AZURE, workspace_id=world.named, own_key=True) == OWN_WINDOW


def test_off_its_own_key_the_workspaces_own_name_is_refused_never_served_by_the_installs(world):
    with pytest.raises(own.ModelNotAdded) as refused:
        own.refuse_a_model_not_added(_call_config(), world.named, is_byok=False)

    assert str(refused.value) == own.NOT_ON_OWN_KEY.format(model_id=NAME, label="Azure OpenAI (Microsoft Foundry)")


def test_on_its_own_key_a_workspace_that_named_nothing_is_still_served_by_the_installs_row(world):
    assert sizing_row(world.db, NAME, AZURE, world.keyed, own_key=True).workspace_id is None
    price = usage_tracker.resolve_price(world.db, NAME, AZURE, world.keyed, own_key=True)
    assert price["input_per_1k"] == pytest.approx(INSTALL_PER_1K)


# ── a workspace's own row stays private ────────────────────────────────────


def test_no_other_workspace_lists_saves_or_is_sized_or_priced_by_a_workspaces_own_row(world):
    for workspace in (world.keyed, world.plain):
        assert world.named not in {owner for owner, _window in _listed(world.db, workspace)}
        assert own.named_row(world.db, NAME, workspace, AZURE).workspace_id is None
        for told in (True, False):
            assert sizing_row(world.db, NAME, AZURE, workspace, own_key=told).workspace_id != world.named
            price = usage_tracker.resolve_price(world.db, NAME, AZURE, workspace, own_key=told)
            assert price["input_per_1k"] != pytest.approx(OWN_PER_1K)
    assert [m["id"] for m in world.admin.get(INSTALL_DEPLOYMENTS).json()] == [world.install_id]


def test_with_the_install_named_a_workspaces_deployment_is_still_named_changed_and_removed_on_its_own_key(world):
    named = admin_client(world.sessions, world.named)

    assert named.patch(f"{DEPLOYMENTS}/{world.own_id}", json={"display_name": "Ours"}).status_code == 200
    assert named.delete(f"{DEPLOYMENTS}/{world.own_id}").status_code == 204

    world.db.expire_all()
    assert own.named_row(world.db, NAME, world.named, AZURE).workspace_id is None  # now the install's serves it
    assert _listed(world.db, world.named) == [(None, INSTALL_WINDOW)]


# ── what is kept is dropped ────────────────────────────────────────────────


def test_a_change_or_removal_of_the_installs_deployment_is_seen_at_once_by_every_workspace(world):
    def _windows():
        return [get_context_window(NAME, world.db, provider=AZURE, workspace_id=workspace, own_key=told)
                for workspace in (world.keyed, world.plain) for told in (True, False, None)]

    assert _windows() == [INSTALL_WINDOW] * 6  # each one is kept now

    changed = world.admin.patch(f"{INSTALL_DEPLOYMENTS}/{world.install_id}", json={"base_model": "gpt-4o"})
    assert changed.status_code == 200, changed.text
    world.db.expire_all()
    assert _windows() == [OWN_WINDOW] * 6

    assert world.admin.delete(f"{INSTALL_DEPLOYMENTS}/{world.install_id}").status_code == 204
    world.db.expire_all()
    assert _windows() == [context_guard._DEFAULT_CONTEXT_WINDOW] * 6


def test_every_window_kept_for_the_name_is_dropped_and_no_other(monkeypatch):
    from core.llm.deployment_window import forget_every_deployment_window, window_key

    dropped = [window_key(AZURE, "ws-1", None, NAME), window_key(AZURE, "ws-2", True, NAME), NAME, f"openai/{NAME}"]
    kept = [window_key(AZURE, "ws-1", None, "other"), "other", context_guard.own_server_window_key(None, NAME)]
    monkeypatch.setattr(context_guard, "_context_windows",
                        OrderedDict((key, (INSTALL_WINDOW, float("inf"))) for key in dropped + kept))

    forget_every_deployment_window(AZURE, NAME)

    assert list(context_guard._context_windows) == kept
