"""PRD-287 US-307 (D29): a system admin names deployments on the install's own Azure OpenAI.

``/api/models/azure/deployments`` (list, name, change, remove) over an in-memory SQLite database
(``helpers_prd287_w3_install_azure``). What is pinned here:

- a system admin names a deployment: a row on the ``azure`` route with no workspace, active, installed for
  nobody, its size, price and facts borrowed from the model the admin says it runs; changes which model it
  runs (borrowed again) and its shown name, never its name; removes it;
- anyone who is not a system admin is refused (403) on every route, and nothing is written;
- while the install cannot call Azure itself (no key of its own, or no endpoint) every write is refused
  (409) and nothing is written; under an install lock the lock refuses (422);
- the name, shown-name and cap refusals; a name the install already named is a 409, and a workspace's
  deployment of the same name is no clash; a workspace's row is never reached here (404);
- a deployment an agent it serves uses is not removed, and the answer counts the agents and their
  workspaces and names none; an agent whose workspace named its own deployment of the name is not counted;
- the routes are plain functions, in the route manifest, and mounted.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.llm import install_azure_deployments as install
from core.llm import own_server_models as own
from core.models.core import LLMModel, WorkspaceModel
from tests.helpers_prd285_w1_own_server import add_agent
from tests.helpers_prd287_w2_azure import (
    AZURE,
    DEPLOYMENTS,
    GPT_4O,
    GPT_4O_MINI,
    add_azure_workspace,
    add_catalogue_entry,
    azure_callable,
    deployments_named,
)
from tests.helpers_prd287_w3_install_azure import (
    INSTALL_DEPLOYMENTS,
    admin_client,
    install_has_azure,
    install_rows_named,
    install_sessions,
    name_on_install,
    owner_who_is_not_a_system_admin,
)

NAME = "team-gpt"
ORCH = Path(__file__).resolve().parents[1]


@pytest.fixture
def sessions(monkeypatch):
    azure_callable(monkeypatch)
    install_has_azure(monkeypatch)
    return install_sessions()


@pytest.fixture
def db(sessions):
    session = sessions()
    add_catalogue_entry(session, GPT_4O)
    add_catalogue_entry(session, GPT_4O_MINI)
    yield session
    session.close()


@pytest.fixture
def client(sessions, db):
    """The platform super-admin, in a workspace with no Azure key of its own."""
    return admin_client(sessions, add_azure_workspace(db, name="Admin's", own_key=False))


# ── a system admin names, changes and removes ──────────────────────────────


def test_a_named_deployment_is_the_installs_and_borrows_its_models_facts(client, db):
    answer = name_on_install(client, f" {NAME} ", display_name="Team GPT")

    assert answer.status_code == 201, answer.text
    body = answer.json()
    assert (body["model_id"], body["serving_provider"], body["model_family"], body["display_name"]) == (
        NAME, AZURE, "gpt-4o", "Team GPT")
    assert body["key_available"] is True and "is_installed" not in body
    (row,) = install_rows_named(db, NAME)
    assert (row.workspace_id, row.status, row.provider, row.external_id) == (None, own.ACTIVE, AZURE, NAME)
    assert (row.context_window, row.max_output_tokens) == (GPT_4O["context_length"], GPT_4O["max_completion_tokens"])
    assert row.input_cost_per_1k_tokens == pytest.approx(GPT_4O["prompt_cost"] * 1_000)
    assert (row.supports_functions, row.supports_vision) == (True, True)
    assert db.query(WorkspaceModel).count() == 0  # installed for nobody: every workspace lists it
    assert [m["model_id"] for m in client.get(INSTALL_DEPLOYMENTS).json()] == [NAME]


def test_a_change_borrows_again_keeps_the_name_and_a_removal_removes_it(client, db):
    row_id = name_on_install(client, NAME).json()["id"]

    changed = client.patch(f"{INSTALL_DEPLOYMENTS}/{row_id}", json={"base_model": "gpt-4o-mini", "display_name": "Mini"})
    assert changed.status_code == 200, changed.text
    (row,) = install_rows_named(db, NAME)
    assert (row.model_family, row.display_name, row.context_window) == ("gpt-4o-mini", "Mini", 64_000)
    assert (row.supports_vision, row.input_modalities) == (False, ["text"])

    renamed = client.patch(f"{INSTALL_DEPLOYMENTS}/{row_id}", json={"model_id": "renamed"})
    assert (renamed.status_code, renamed.json()["detail"]) == (422, own.NAME_FIXED)

    assert client.delete(f"{INSTALL_DEPLOYMENTS}/{row_id}").status_code == 204
    assert install_rows_named(db, NAME) == []
    assert client.get(INSTALL_DEPLOYMENTS).json() == []


def test_a_model_with_no_catalogue_entry_takes_the_typed_size_and_no_price(client, db):
    answer = name_on_install(client, NAME, base_model="our-own-tune", context_window=32_000)

    assert answer.status_code == 201, answer.text
    (row,) = install_rows_named(db, NAME)
    assert (row.context_window, row.input_cost_per_1k_tokens, row.supports_functions) == (32_000, None, None)


# ── anyone else is refused ─────────────────────────────────────────────────


def test_a_workspace_owner_who_is_not_a_system_admin_is_refused_and_nothing_is_written():
    client, db = owner_who_is_not_a_system_admin()

    answers = (client.get(INSTALL_DEPLOYMENTS), name_on_install(client, NAME),
               client.patch(f"{INSTALL_DEPLOYMENTS}/1", json={"display_name": "Team"}),
               client.delete(f"{INSTALL_DEPLOYMENTS}/1"))

    assert [answer.status_code for answer in answers] == [403, 403, 403, 403]
    assert (db.add.called, db.delete.called, db.commit.called, db.query.called) == (False, False, False, False)


# ── the install must be able to call Azure itself ──────────────────────────


@pytest.mark.parametrize("missing", [{"key": False}, {"endpoint": False}])
def test_with_no_azure_of_its_own_the_install_names_changes_and_removes_nothing(monkeypatch, client, db, missing):
    row_id = name_on_install(client, NAME).json()["id"]
    install_has_azure(monkeypatch, **missing)

    answers = (name_on_install(client, "another"),
               client.patch(f"{INSTALL_DEPLOYMENTS}/{row_id}", json={"base_model": "gpt-4o-mini"}),
               client.delete(f"{INSTALL_DEPLOYMENTS}/{row_id}"))

    assert [(a.status_code, a.json()["detail"]) for a in answers] == [(409, install.INSTALL_CANNOT_CALL)] * 3
    assert install_rows_named(db, "another") == []
    assert [row.model_family for row in install_rows_named(db, NAME)] == ["gpt-4o"]
    listed = client.get(INSTALL_DEPLOYMENTS).json()
    assert [(m["model_id"], m["key_available"]) for m in listed] == [(NAME, False)]


def test_under_an_install_lock_the_lock_refuses(monkeypatch, client, db):
    from core.llm import model_policy_install

    row_id = name_on_install(client, NAME).json()["id"]
    lock = SimpleNamespace(provider="bedrock", allowed_models=("eu.amazon.nova-lite-v1:0",),
                           allows_provider=lambda provider: provider == "bedrock")
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: lock)

    answers = (name_on_install(client, "another"),
               client.patch(f"{INSTALL_DEPLOYMENTS}/{row_id}", json={"base_model": "gpt-4o-mini"}),
               client.delete(f"{INSTALL_DEPLOYMENTS}/{row_id}"))

    assert all(a.status_code == 422 and "install model policy" in a.json()["detail"] for a in answers)
    assert install_rows_named(db, "another") == []
    assert [row.model_family for row in install_rows_named(db, NAME)] == ["gpt-4o"]


# ── names, shown names, the cap ────────────────────────────────────────────


@pytest.mark.parametrize("body", [{"model_id": "prod\nchat", "base_model": "gpt-4o"},
                                  {"model_id": "prod", "base_model": "gpt-4o\x07"},
                                  {"model_id": "   ", "base_model": "gpt-4o"},
                                  {"model_id": "prod", "base_model": "gpt-4o", "display_name": "Team\tGPT"},
                                  {"model_id": "prod", "base_model": "our-own-tune", "context_window": 100}])
def test_a_name_shown_name_or_size_refused_writes_nothing(client, db, body):
    answer = client.post(INSTALL_DEPLOYMENTS, json=body)

    assert answer.status_code == 422, answer.text
    assert db.query(LLMModel).filter(LLMModel.serving_provider == AZURE).count() == 0


def test_a_shown_name_with_a_control_character_is_refused_on_change(client, db):
    row_id = name_on_install(client, NAME, display_name="Team").json()["id"]
    changed = client.patch(f"{INSTALL_DEPLOYMENTS}/{row_id}", json={"display_name": "Team\x07"})

    assert (changed.status_code, changed.json()["detail"]) == (422, own.NAME_HAS_CONTROL_CHARACTERS)
    assert [row.display_name for row in install_rows_named(db, NAME)] == ["Team"]


def test_a_name_the_install_named_is_a_409_and_a_workspaces_of_the_name_is_no_clash(sessions, client, db):
    workspace = add_azure_workspace(db, name="Own key")
    assert admin_client(sessions, workspace).post(
        DEPLOYMENTS, json={"model_id": NAME, "base_model": "gpt-4o-mini"}).status_code == 201

    assert name_on_install(client, NAME).status_code == 201
    again = name_on_install(client, NAME, base_model="gpt-4o-mini")

    assert (again.status_code, again.json()["detail"]) == (409, install.ALREADY_NAMED.format(model_id=NAME))
    assert {row.workspace_id: row.model_family for row in deployments_named(db, NAME)} == {
        workspace: "gpt-4o-mini", None: "gpt-4o"}


def test_the_install_names_no_more_than_the_most_it_may(monkeypatch, client, db):
    monkeypatch.setattr(install, "MAX_INSTALL_DEPLOYMENTS", 2)
    first = name_on_install(client, "first").json()["id"]
    assert name_on_install(client, "second").status_code == 201

    refused = name_on_install(client, "third")

    assert (refused.status_code, refused.json()["detail"]) == (409, install.TOO_MANY.format(limit=2))
    assert install_rows_named(db, "third") == []
    assert client.delete(f"{INSTALL_DEPLOYMENTS}/{first}").status_code == 204
    assert name_on_install(client, "third").status_code == 201


def test_a_workspaces_deployment_is_never_reached_here(sessions, client, db):
    workspace = add_azure_workspace(db, name="Own key")
    row_id = admin_client(sessions, workspace).post(
        DEPLOYMENTS, json={"model_id": NAME, "base_model": "gpt-4o"}).json()["id"]

    changed = client.patch(f"{INSTALL_DEPLOYMENTS}/{row_id}", json={"base_model": "gpt-4o-mini"})
    removed = client.delete(f"{INSTALL_DEPLOYMENTS}/{row_id}")

    assert (changed.status_code, changed.json()["detail"]) == (404, install.NOT_THE_INSTALLS)
    assert (removed.status_code, removed.json()["detail"]) == (404, install.NOT_THE_INSTALLS)
    assert [(row.workspace_id, row.model_family) for row in deployments_named(db, NAME)] == [(workspace, "gpt-4o")]
    assert client.get(INSTALL_DEPLOYMENTS).json() == []


# ── removal while in use ───────────────────────────────────────────────────


def test_a_deployment_in_use_is_not_removed_and_the_answer_counts_without_names(sessions, client, db):
    row_id = name_on_install(client, NAME).json()["id"]
    first = add_azure_workspace(db, name="First Secret Co", own_key=False)
    second = add_azure_workspace(db, name="Second Secret Co", own_key=False)
    agents = [add_agent(db, first, "Hidden analyst", NAME, provider=AZURE),
              add_agent(db, second, "Hidden writer", NAME, provider="azure_openai"),  # an alias counts
              add_agent(db, second, "Hidden editor", NAME, provider=AZURE)]
    add_agent(db, second, "Elsewhere", NAME, provider="openrouter")  # another provider's model of the name

    refused = client.delete(f"{INSTALL_DEPLOYMENTS}/{row_id}")

    assert (refused.status_code, refused.json()["detail"]) == (409, install.in_use_sentence(NAME, 3, 2))
    assert "3 agents in 2 workspaces" in refused.json()["detail"]
    assert not any(word in refused.json()["detail"] for word in ("Hidden", "Secret"))
    assert len(install_rows_named(db, NAME)) == 1

    for agent in agents:
        agent.model_config = {"provider": "openrouter", "model_id": "openai/gpt-4o-mini"}
    db.commit()
    assert client.delete(f"{INSTALL_DEPLOYMENTS}/{row_id}").status_code == 204


def test_an_agent_its_workspaces_own_deployment_serves_does_not_hold_the_installs(sessions, client, db):
    row_id = name_on_install(client, NAME).json()["id"]
    owner = add_azure_workspace(db, name="Own key")
    assert admin_client(sessions, owner).post(
        DEPLOYMENTS, json={"model_id": NAME, "base_model": "gpt-4o-mini"}).status_code == 201
    add_agent(db, owner, "Analyst", NAME, provider=AZURE)

    assert install.agents_served(db, NAME) == (0, 0)
    assert client.delete(f"{INSTALL_DEPLOYMENTS}/{row_id}").status_code == 204
    assert [row.workspace_id for row in deployments_named(db, NAME)] == [owner]


def test_agents_on_other_models_are_not_counted(client, db):
    name_on_install(client, NAME)
    owner = add_azure_workspace(db, name="Elsewhere Co", own_key=False)
    add_agent(db, owner, "Other deployment", "another-gpt", provider=AZURE)
    add_agent(db, owner, "Other model", "openai/gpt-4o-mini", provider="openrouter")
    db.commit()
    assert install.agents_served(db, NAME) == (0, 0)

    add_agent(db, owner, "On the deployment", NAME, provider="azure_openai")

    assert install.agents_served(db, NAME) == (1, 1)


def test_the_count_reads_one_agent_and_one_workspace_in_the_singular():
    assert install.in_use_sentence(NAME, 1, 1) == f"{NAME} is the model of 1 agent in 1 workspace. Give them another model first."


# ── wiring ─────────────────────────────────────────────────────────────────


def test_the_routes_are_plain_functions_in_the_route_manifest_and_mounted():
    import api.install_azure_deployments as route
    from router_manifest import MANIFEST_ROUTERS, RouterSpec

    for handler in (route.list_install_deployments, route.add_install_deployment, route.change_install_deployment,
                    route.remove_install_deployment):
        assert not inspect.iscoroutinefunction(handler)
    manifest = json.loads((ORCH / "reports" / "route-manifest.json").read_text(encoding="utf-8"))
    for method, path in (("GET", INSTALL_DEPLOYMENTS), ("POST", INSTALL_DEPLOYMENTS),
                         ("PATCH", f"{INSTALL_DEPLOYMENTS}/{{model_row_id}}"),
                         ("DELETE", f"{INSTALL_DEPLOYMENTS}/{{model_row_id}}")):
        assert {"method": method, "path": path} in manifest["routes"]
    assert manifest["route_count"] == len(manifest["routes"])
    assert RouterSpec("api.install_azure_deployments") in MANIFEST_ROUTERS
