"""PRD-287 US-204: the answers about a named Azure deployment that a call needs are remembered briefly.

Two readers sit on every Azure call and read the database for it; each now keeps its answer a short
while, as your own model server's do:

- the call check (``own_server_models.refuse_a_model_not_added``) remembers that a workspace has NOT
  named a name, per workspace, provider and name, for ``FOUND_TTL_SECONDS``; a named one (a refusal) and
  a failed read are never remembered; naming or removing the deployment drops it (``forget_deployment``);
- the context guard's window for a deployment (``core.llm.deployment_window``) is kept in its window
  cache, per provider, workspace, own key and name; changing or removing the deployment drops it.

A stale "not named" cannot change what a call costs: the price reads a workspace's deployment only for
a call on its own key (``test_prd287_w2_azure_price_and_size_on_own_key``).

In-memory SQLite over the real tables (``helpers_prd287_w2_azure``); no network.
"""
from __future__ import annotations

from collections import OrderedDict

import pytest

from core import context_guard
from core.llm import own_server_models as own
from core.llm.clients.base import LLMConfig, LLMProvider
from tests.helpers_prd287_w2_azure import (
    AZURE,
    DEPLOYMENTS,
    GPT_4O,
    GPT_4O_MINI,
    add_azure_workspace,
    add_catalogue_entry,
    azure_callable,
    client_for,
    sqlite_sessions,
)

NAME = "claude-team"
INSTALL_CALL = LLMConfig(provider=LLMProvider.AZURE, model=NAME, api_key="inst-" + "k4",
                         base_url="https://install.example.openai.azure.com/openai/v1/")


@pytest.fixture
def sessions(monkeypatch):
    azure_callable(monkeypatch)
    factory = sqlite_sessions()
    monkeypatch.setattr(own, "_open_session", factory)
    monkeypatch.setattr(own, "_not_named", {})
    monkeypatch.setattr(context_guard, "_context_windows", OrderedDict())
    return factory


@pytest.fixture
def db(sessions):
    session = sessions()
    add_catalogue_entry(session, GPT_4O)
    add_catalogue_entry(session, GPT_4O_MINI)
    yield session
    session.close()


def _reads(monkeypatch, sessions) -> list:
    """Count the call check's reads (each opens a session of its own)."""
    opened = []

    def _counted():
        opened.append(1)
        return sessions()

    monkeypatch.setattr(own, "_open_session", _counted)
    return opened


def _name(sessions, workspace, base_model="gpt-4o") -> int:
    answer = client_for(sessions, workspace).post(DEPLOYMENTS, json={"model_id": NAME, "base_model": base_model})
    assert answer.status_code == 201, answer.text
    return answer.json()["id"]


# ── the call check ─────────────────────────────────────────────────────────


def test_not_named_is_remembered_so_the_next_call_reads_nothing(monkeypatch, sessions, db):
    workspace = add_azure_workspace(db)
    reads = _reads(monkeypatch, sessions)

    own.refuse_a_model_not_added(INSTALL_CALL, workspace, False)
    own.refuse_a_model_not_added(INSTALL_CALL, workspace, False)

    assert len(reads) == 1


def test_naming_the_deployment_drops_what_was_remembered(sessions, db):
    workspace = add_azure_workspace(db)
    own.refuse_a_model_not_added(INSTALL_CALL, workspace, False)  # not named: remembered

    _name(sessions, workspace)

    with pytest.raises(own.ModelNotAdded):
        own.refuse_a_model_not_added(INSTALL_CALL, workspace, False)


def test_a_refusal_is_never_remembered_and_removing_the_deployment_is_seen_at_once(monkeypatch, sessions, db):
    workspace = add_azure_workspace(db)
    row_id = _name(sessions, workspace)
    reads = _reads(monkeypatch, sessions)
    for _ in range(2):
        with pytest.raises(own.ModelNotAdded):
            own.refuse_a_model_not_added(INSTALL_CALL, workspace, False)
    assert len(reads) == 2

    assert client_for(sessions, workspace).delete(f"{DEPLOYMENTS}/{row_id}").status_code == 204
    own.refuse_a_model_not_added(INSTALL_CALL, workspace, False)


def test_what_one_workspace_has_not_named_is_never_another_workspaces_answer(sessions, db):
    named_nothing = add_azure_workspace(db, name="Named nothing")
    named_it = add_azure_workspace(db, name="Named it")
    _name(sessions, named_it)

    own.refuse_a_model_not_added(INSTALL_CALL, named_nothing, False)  # remembered for this workspace only

    with pytest.raises(own.ModelNotAdded):
        own.refuse_a_model_not_added(INSTALL_CALL, named_it, False)


def test_a_failed_read_is_never_remembered_and_refuses(monkeypatch, sessions, db):
    workspace = add_azure_workspace(db)

    def _broken():
        raise RuntimeError("database down")

    monkeypatch.setattr(own, "_open_session", _broken)
    with pytest.raises(own.ModelNotAdded) as refused:
        own.refuse_a_model_not_added(INSTALL_CALL, workspace, False)
    assert str(refused.value) == own.NAMED_CHECK_FAILED.format(model_id=NAME)
    assert own._not_named == {}


# ── the context guard's window ─────────────────────────────────────────────


def test_a_deployments_window_is_kept_and_a_change_is_seen_at_once(monkeypatch, sessions, db):
    workspace = add_azure_workspace(db)
    row_id = _name(sessions, workspace)
    read = []
    deployment_row = own.deployment_row
    monkeypatch.setattr(own, "deployment_row",
                        lambda *args, **kwargs: read.append(1) or deployment_row(*args, **kwargs))

    windows = [context_guard.get_context_window(NAME, db, provider=AZURE, workspace_id=workspace, own_key=True)
               for _ in range(3)]
    assert windows == [GPT_4O["context_length"]] * 3 and len(read) == 1

    changed = client_for(sessions, workspace).patch(f"{DEPLOYMENTS}/{row_id}", json={"base_model": "gpt-4o-mini"})
    assert changed.status_code == 200, changed.text
    db.expire_all()
    window = context_guard.get_context_window(NAME, db, provider=AZURE, workspace_id=workspace, own_key=True)
    assert window == GPT_4O_MINI["context_length"]


def test_a_failed_window_read_is_never_kept(monkeypatch, sessions, db):
    workspace = add_azure_workspace(db)

    def _broken(*_args, **_kwargs):
        raise RuntimeError("database down")

    monkeypatch.setattr(own, "deployment_row", _broken)
    window = context_guard.get_context_window(NAME, db, provider=AZURE, workspace_id=workspace, own_key=True)

    assert window == context_guard._DEFAULT_CONTEXT_WINDOW  # the read by name answers: no row of the name
    assert not any(key.startswith("deployment") for key in context_guard._context_windows)
