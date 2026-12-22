"""PRD-287 US-204: a named Azure deployment lives on the workspace's own Azure key, never the install's.

A deployment's name and the model it runs belong to whoever owns the Azure resource, and the row's price
comes from the model the workspace says it runs. So:

- a workspace names, changes or removes a deployment only while it calls Azure on its own key, its
  "use my key" switch on and its key read on this install (``own_key_slugs``); with only the install's
  Azure (no key, a key switched off or inactive, another provider's key, workspace keys kept to the
  install) every one of those routes refuses with a plain sentence and nothing is written;
- a call to a deployment the workspace named runs only on that key: once the key is switched off or
  removed, the resolver falls through to the install's key, and the call is refused before a client is
  built (``own_server_models.refuse_a_model_not_added``), so the install's key never serves it; on its own
  key the call goes ahead; a name the workspace never named is the install's own and is left alone;
- the check finds the calling workspace by the chain the call's price is read with
  (``usage_tracker.calling_workspace``: the manager's own, else the usage scope's, else the logging
  context's), so a manager built with no workspace inside a scope or a request that names one is still
  refused, and the check and the price never name different workspaces; a call no source ties to a
  workspace passes on the install's Azure and is priced from no workspace's row.

In-memory SQLite over the real tables (``helpers_prd287_w2_azure``); no network.
"""
from __future__ import annotations

from contextlib import contextmanager

import pytest

from config import config
from core.llm import azure_deployments as azure
from core.llm import key_resolver
from core.llm import own_server_models as own
from core.llm import usage_tracker
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.manager import LLMManager
from core.llm.usage_context import usage_scope
from core.llm.usage_counts import UsageCounts
from core.models.core import UserApiKey, WorkspaceModel
from core.monitoring.automatos_logging import workspace_id_var
from tests.helpers_prd287_w2_azure import (
    AZURE,
    AZURE_ENDPOINT,
    DEPLOYMENTS,
    GPT_4O,
    add_azure_workspace,
    add_catalogue_entry,
    azure_callable,
    client_for,
    deployments_named,
    give_own_azure_key,
    set_switch,
    sqlite_sessions,
)

NAME = "claude-team"
INSTALL_KEY_VALUE = "inst-" + "k2"  # made up
INSTALL_ENDPOINT = "https://install.example.openai.azure.com/openai/v1/"
MESSAGES = [{"role": "user", "content": "hi"}]


class _ClientBuilt(Exception):
    """Raised where the client would be built: the call was let through."""


@pytest.fixture
def sessions(monkeypatch):
    azure_callable(monkeypatch)  # Azure shows as callable on every row: the install's lane, at least
    factory = sqlite_sessions()
    monkeypatch.setattr(own, "_open_session", factory)
    return factory


@pytest.fixture
def db(sessions):
    session = sessions()
    add_catalogue_entry(session, GPT_4O)
    yield session
    session.close()


def _deployment(sessions, workspace) -> int:
    answer = client_for(sessions, workspace).post(DEPLOYMENTS, json={"model_id": NAME, "base_model": "gpt-4o"})
    assert answer.status_code == 201, answer.text
    return answer.json()["id"]


def _no_key(db, workspace):
    db.query(UserApiKey).filter_by(workspace_id=workspace).delete()
    db.commit()


def _switched_off(db, workspace):
    set_switch(db, workspace, AZURE, False)


def _inactive(db, workspace):
    db.query(UserApiKey).filter_by(workspace_id=workspace).update({"is_active": False})
    db.commit()


def _another_providers_key(db, workspace):
    _no_key(db, workspace)
    give_own_azure_key(db, workspace, provider="openai")


LOSES_ITS_KEY = [_no_key, _switched_off, _inactive, _another_providers_key]


# ── the routes ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("loses_its_key", LOSES_ITS_KEY)
def test_with_only_the_installs_azure_every_route_refuses_and_nothing_is_written(sessions, db, loses_its_key):
    workspace = add_azure_workspace(db)
    row_id = _deployment(sessions, workspace)
    loses_its_key(db, workspace)
    client = client_for(sessions, workspace)

    answers = [client.post(DEPLOYMENTS, json={"model_id": "second", "base_model": "gpt-4o"}),
               client.patch(f"{DEPLOYMENTS}/{row_id}", json={"base_model": "gpt-4o-mini", "display_name": "Other"}),
               client.delete(f"{DEPLOYMENTS}/{row_id}")]

    assert [(a.status_code, a.json()["detail"]) for a in answers] == [(409, azure.NO_OWN_KEY)] * 3
    (row,) = deployments_named(db, NAME)
    assert (row.model_family, row.display_name, row.context_window) == ("gpt-4o", NAME, GPT_4O["context_length"])
    assert deployments_named(db, "second") == []
    assert db.query(WorkspaceModel).filter_by(workspace_id=workspace).count() == 0  # none written (PRD-287 US-306)


def test_a_workspace_that_never_had_a_key_names_nothing(sessions, db):
    workspace = add_azure_workspace(db, own_key=False)
    answer = client_for(sessions, workspace).post(DEPLOYMENTS, json={"model_id": NAME, "base_model": "gpt-4o"})
    assert (answer.status_code, answer.json()["detail"]) == (409, azure.NO_OWN_KEY)
    assert deployments_named(db, NAME) == []
    assert db.query(WorkspaceModel).filter_by(workspace_id=workspace).count() == 0


def test_where_the_install_keeps_keys_to_itself_the_refusal_asks_for_no_key(monkeypatch, sessions, db):
    workspace = add_azure_workspace(db)  # a key saved before keys were kept to the install
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", False)
    answer = client_for(sessions, workspace).post(DEPLOYMENTS, json={"model_id": NAME, "base_model": "gpt-4o"})
    assert (answer.status_code, answer.json()["detail"]) == (409, azure.NO_OWN_KEY_KEYS_KEPT_TO_INSTALL)
    assert deployments_named(db, NAME) == []


def test_with_its_own_key_switched_back_on_the_routes_answer_again(sessions, db):
    workspace = add_azure_workspace(db)
    row_id = _deployment(sessions, workspace)
    _switched_off(db, workspace)
    set_switch(db, workspace, AZURE, True)
    client = client_for(sessions, workspace)
    assert client.patch(f"{DEPLOYMENTS}/{row_id}", json={"display_name": "Team"}).status_code == 200
    assert client.delete(f"{DEPLOYMENTS}/{row_id}").status_code == 204


# ── a call ─────────────────────────────────────────────────────────────────


@pytest.fixture
def no_client(monkeypatch):
    """No credit gate and no client: a call that gets past the checks raises ``_ClientBuilt``."""
    monkeypatch.setattr("services.credits.gate.before_platform_call", lambda **_kw: None)

    def _built(_config):
        raise _ClientBuilt()

    monkeypatch.setattr(LLMManager, "_create_provider", staticmethod(_built))


def _install_key_too(monkeypatch):
    """The install holds an Azure key of its own (the operator's), as the resolver's platform lane finds it."""
    install = key_resolver.ResolvedKey(api_key=INSTALL_KEY_VALUE, source="env", is_byok=False, provider=AZURE)
    monkeypatch.setattr(key_resolver, "_platform_key", lambda _name, _agent: install)


def _call(db, workspace, model_id=NAME):
    """A call on ``model_id`` built as the agent factory builds it: the resolver's key, and whether it is
    the workspace's own (``is_byok``)."""
    resolved = key_resolver.resolve_provider_key(db, AZURE, workspace_id=workspace, agent_name="Analyst")
    endpoint = AZURE_ENDPOINT if resolved.is_byok else INSTALL_ENDPOINT
    llm_config = LLMConfig(provider=LLMProvider.AZURE, model=model_id, api_key=resolved.api_key, base_url=endpoint)
    manager = LLMManager(config=llm_config, workspace_id=workspace, is_byok=resolved.is_byok)
    manager.generate_response_sync(MESSAGES)
    return resolved


@pytest.mark.parametrize("loses_its_key", LOSES_ITS_KEY)
def test_a_named_deployment_is_never_called_on_the_installs_key(monkeypatch, sessions, db, no_client, loses_its_key):
    _install_key_too(monkeypatch)
    workspace = add_azure_workspace(db)
    _deployment(sessions, workspace)
    loses_its_key(db, workspace)

    with pytest.raises(own.ModelNotAdded) as refused:
        _call(db, workspace)

    assert str(refused.value) == own.NOT_ON_OWN_KEY.format(model_id=NAME, label="Azure OpenAI (Microsoft Foundry)")
    resolved = key_resolver.resolve_provider_key(db, AZURE, workspace_id=workspace)
    assert (resolved.is_byok, resolved.api_key) == (False, INSTALL_KEY_VALUE)  # the lane the refusal shuts


def test_on_its_own_key_a_named_deployment_is_called(monkeypatch, sessions, db, no_client):
    _install_key_too(monkeypatch)
    workspace = add_azure_workspace(db)
    _deployment(sessions, workspace)

    assert key_resolver.resolve_provider_key(db, AZURE, workspace_id=workspace).is_byok is True
    with pytest.raises(_ClientBuilt):
        _call(db, workspace)


def test_a_name_this_workspace_never_named_is_the_installs_and_left_alone(monkeypatch, sessions, db, no_client):
    _install_key_too(monkeypatch)
    workspace = add_azure_workspace(db, own_key=False)

    with pytest.raises(_ClientBuilt):
        _call(db, workspace, "install-gpt-4o")


def test_another_workspaces_deployment_of_the_name_never_refuses_this_workspaces_install_call(
        monkeypatch, sessions, db, no_client):
    _install_key_too(monkeypatch)
    _deployment(sessions, add_azure_workspace(db, name="Named it"))
    other = add_azure_workspace(db, name="Did not", own_key=False)

    with pytest.raises(_ClientBuilt):
        _call(db, other)


def test_a_lookup_that_fails_refuses_the_call_with_a_plain_sentence(monkeypatch, sessions, db, no_client):
    _install_key_too(monkeypatch)
    workspace = add_azure_workspace(db, own_key=False)

    def _broken():
        raise RuntimeError("database down")

    monkeypatch.setattr(own, "_open_session", _broken)
    with pytest.raises(own.ModelNotAdded) as refused:
        _call(db, workspace)
    assert str(refused.value) == own.NAMED_CHECK_FAILED.format(model_id=NAME)


# ── which workspace is calling ─────────────────────────────────────────────


def _install_manager(model_id=NAME, workspace=None) -> LLMManager:
    """A manager on the install's Azure key, with ``workspace`` (or none) in its tracking context."""
    llm_config = LLMConfig(provider=LLMProvider.AZURE, model=model_id, api_key=INSTALL_KEY_VALUE,
                           base_url=INSTALL_ENDPOINT)
    return LLMManager(config=llm_config, workspace_id=workspace, is_byok=False)


def _in_scope(workspace):
    """The workspace named only by the usage scope (``usage_scope``)."""
    return usage_scope(workspace_id=str(workspace))


@contextmanager
def _in_logging_context(workspace):
    """The workspace named only by the request's logging context (``workspace_id_var``)."""
    token = workspace_id_var.set(str(workspace))
    try:
        yield
    finally:
        workspace_id_var.reset(token)


@pytest.fixture
def no_default_workspace(monkeypatch):
    """No local-edition default workspace, and none in the logging context from a test that ran earlier in
    the same process: only the call's own sources name one."""
    monkeypatch.setattr(config, "DEFAULT_WORKSPACE_ID", None)
    token = workspace_id_var.set("")
    yield
    workspace_id_var.reset(token)


@pytest.mark.parametrize("names_it", [_in_scope, _in_logging_context])
def test_a_manager_with_no_workspace_of_its_own_is_refused_for_the_workspace_that_is_calling(
        monkeypatch, sessions, db, no_client, no_default_workspace, names_it):
    _install_key_too(monkeypatch)
    workspace = add_azure_workspace(db)
    _deployment(sessions, workspace)
    _switched_off(db, workspace)

    with names_it(workspace), pytest.raises(own.ModelNotAdded) as refused:
        _install_manager().generate_response_sync(MESSAGES)

    assert str(refused.value) == own.NOT_ON_OWN_KEY.format(model_id=NAME, label="Azure OpenAI (Microsoft Foundry)")


@pytest.mark.parametrize("source", ["tracking", "scope", "logging"])
def test_the_check_and_the_price_name_the_same_calling_workspace(monkeypatch, sessions, db, no_client,
                                                                 no_default_workspace, source):
    workspace = add_azure_workspace(db)
    checked, priced = [], []
    monkeypatch.setattr(own, "refuse_a_model_not_added",
                        lambda _config, workspace_id, _is_byok=False: checked.append(workspace_id))
    monkeypatch.setattr(usage_tracker.UsageTracker, "track",
                        staticmethod(lambda **kwargs: priced.append(kwargs["workspace_id"])))
    manager = _install_manager(workspace=workspace if source == "tracking" else None)
    names_it = {"scope": _in_scope, "logging": _in_logging_context}.get(source)

    if names_it is None:
        manager._credit_gate()
        manager._record_usage(UsageCounts(input_tokens=1, output_tokens=1), 1, "success")
    else:
        with names_it(workspace):
            manager._credit_gate()
            manager._record_usage(UsageCounts(input_tokens=1, output_tokens=1), 1, "success")

    assert [str(w) for w in checked] == [str(w) for w in priced] == [str(workspace)]


def test_a_call_no_source_ties_to_a_workspace_passes_and_is_priced_from_no_workspaces_row(
        monkeypatch, sessions, db, no_client, no_default_workspace):
    _install_key_too(monkeypatch)
    workspace = add_azure_workspace(db)
    _deployment(sessions, workspace)
    _switched_off(db, workspace)

    assert usage_tracker.calling_workspace(None) is None
    with pytest.raises(_ClientBuilt):  # install-level work on the install's own Azure
        _install_manager().generate_response_sync(MESSAGES)
    assert own.named_row(db, NAME, None, AZURE) is None  # the workspace's row is there, and never read
    assert [row.workspace_id for row in deployments_named(db, NAME)] == [workspace]
    assert usage_tracker.resolve_price(db, NAME, AZURE, None)["source"] != "route"
