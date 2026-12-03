"""PRD-287 US-301 (§4.3): policy is shown, not discovered, and under the install lock the answer is the
lock's models only.

- A model a workspace quarantined (PRD-223, ``workspace_models.approval_status``) is returned, not
  choosable, with the save's own sentence, for every purpose.
- For Auto's seat (``purpose=auto``): a role list that leaves the seat out, and the platform's
  orchestrator quarantine and strict allowlist, each bar the model with the save's own sentence; for an
  agent they do not. The platform's two lists are read once for the whole page, and only for Auto.
- The install lock's own rule bars a model outside it, with its sentence (unit level: the lock's answer
  never lists one).
- Under the install lock the answer is the lock's models and nothing else, with no providers block.
- No query per model: a page of six models runs the same statements as a page of two.

In-memory SQLite over the real tables, the real callable rule (``helpers_prd287_w3_read``).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from config import config
from core.llm.model_policy import check_model_for_agent
from core.llm.model_policy_install import check_install_chat_model, policy_from_values
from services.model_choice import ChoiceRules, not_choosable_reason
from services.provider_access import REASON_NO_KEY
from tests.helpers_prd287_w3_read import (
    add_model,
    add_row,
    add_workspace,
    auto_lists,
    by_id,
    catalog,
    install_key,
    open_world,
    routes,
    sqlite_sessions,
    statements,
)

OPENROUTER = "openrouter"
OWN = "own_server"
LOCKED_MODEL = "gpt-oss-20b"
SERVER_ADDRESS = "http://model-server:8000/v1"


@pytest.fixture
def world(monkeypatch):
    """A workspace on the install's OpenRouter key, with two models that do tool calling."""
    recorded = open_world(monkeypatch)
    install_key(monkeypatch, OPENROUTER)
    sessions = sqlite_sessions()
    db = sessions()
    workspace = add_workspace(db)
    kept = add_model(db, OPENROUTER, "vendor/kept", installs=2)
    other = add_model(db, OPENROUTER, "vendor/other", installs=1)
    yield SimpleNamespace(db=db, sessions=sessions, workspace=workspace, kept=kept, other=other, recorded=recorded)
    db.close()


def _reason(world, model_id, **params):
    return by_id(catalog(world.sessions, world.workspace, **params))[model_id]


def _save_says(world, model_id, *, auto):
    """What the model saves answer for the same model today (``check_model_for_agent``)."""
    allowed, sentence = check_model_for_agent(world.db, world.workspace, model_id, orchestrator_seat=auto,
                                              provider=OPENROUTER)
    assert allowed is False
    return sentence


# ── a workspace's quarantine ────────────────────────────────────────────────


@pytest.mark.parametrize("purpose", ["auto", "agent", "list"])
def test_a_quarantined_model_is_shown_not_choosable_with_the_saves_sentence(world, purpose):
    add_row(world.db, world.workspace, world.kept, approval_status="quarantined", active=False)

    model = _reason(world, "vendor/kept", purpose=purpose)

    assert (model["callable"], model["choosable"]) == (True, False)
    assert model["not_choosable_reason"] == {
        "code": "quarantined", "message": _save_says(world, "vendor/kept", auto=purpose == "auto")}
    assert _reason(world, "vendor/other", purpose=purpose)["choosable"] is True


def test_another_workspaces_quarantine_bars_nothing_here(world):
    other = add_workspace(world.db, name="Other")
    add_row(world.db, other, world.kept, approval_status="quarantined")

    assert _reason(world, "vendor/kept", purpose="agent")["not_choosable_reason"] is None


# ── Auto's seat ─────────────────────────────────────────────────────────────


def test_a_role_list_without_autos_seat_bars_it_for_auto_only(world):
    add_row(world.db, world.workspace, world.kept, approved_roles=["research"])

    for_auto = _reason(world, "vendor/kept", purpose="auto")
    assert for_auto["not_choosable_reason"] == {
        "code": "not_approved_for_auto", "message": _save_says(world, "vendor/kept", auto=True)}
    assert _reason(world, "vendor/kept", purpose="agent")["choosable"] is True
    assert "is_installed" not in _reason(world, "vendor/kept")  # PRD-287 §4.3: the row bars, it lists nothing


def test_the_platforms_orchestrator_quarantine_bars_it_for_auto_only(world, monkeypatch):
    auto_lists(monkeypatch, quarantine=["vendor/kept"])

    assert _reason(world, "vendor/kept", purpose="auto")["not_choosable_reason"] == {
        "code": "quarantined_for_auto", "message": _save_says(world, "vendor/kept", auto=True)}
    assert _reason(world, "vendor/kept", purpose="agent")["choosable"] is True


def test_the_platforms_strict_allowlist_bars_what_it_does_not_list(world, monkeypatch):
    auto_lists(monkeypatch, allowlist=["vendor/kept"])

    models = by_id(catalog(world.sessions, world.workspace, purpose="auto"))

    assert models["vendor/kept"]["choosable"] is True
    assert models["vendor/other"]["not_choosable_reason"] == {
        "code": "not_on_auto_allowlist", "message": _save_says(world, "vendor/other", auto=True)}


def test_the_orchestrator_lists_are_read_once_a_page_and_only_for_auto(world, monkeypatch):
    recorded = auto_lists(monkeypatch)

    catalog(world.sessions, world.workspace, purpose="agent")
    assert recorded.reads == []
    catalog(world.sessions, world.workspace, purpose="auto")
    assert sorted(recorded.reads) == ["orchestrator_allowlist", "orchestrator_quarantine"]


# ── the install lock ────────────────────────────────────────────────────────


def test_the_install_locks_own_rule_bars_a_model_outside_it_with_its_sentence():
    lock = policy_from_values(OWN, LOCKED_MODEL, LOCKED_MODEL, LOCKED_MODEL, "")
    outside = SimpleNamespace(id=1, serving_provider=OPENROUTER, model_id="vendor/kept", supports_functions=True)
    inside = SimpleNamespace(id=2, serving_provider=OWN, model_id=LOCKED_MODEL, supports_functions=True)
    rules = ChoiceRules(purpose="agent", access={}, lock=lock)

    reason = not_choosable_reason(outside, rules)

    assert (reason.code, reason.message) == ("locked", check_install_chat_model(OPENROUTER, "vendor/kept",
                                                                                policy=lock)[1])
    assert not_choosable_reason(inside, rules).code == REASON_NO_KEY  # past the lock: the next rule (no access here)


def test_under_the_install_lock_the_answer_is_the_locks_models_only(world, monkeypatch):
    from tests.helpers_prd285_w1_own_server import add_install_model

    add_install_model(world.db, LOCKED_MODEL)
    add_install_model(world.db, "another-own-model")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", OWN)
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", LOCKED_MODEL)
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", LOCKED_MODEL)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", SERVER_ADDRESS)

    for params in ({}, {"purpose": "auto"}, {"purpose": "agent", "include_no_tools": True}):
        answer = catalog(world.sessions, world.workspace, **params)
        assert routes(answer) == [(OWN, LOCKED_MODEL)], params
        assert (answer["total"], answer["providers"], answer["provider_groups"]) == (1, {OWN: 1}, None)
        model = answer["models"][0]
        assert (model["callable"], model["who_pays"], model["choosable"]) == (True, "own_server", True)


# ── speed ───────────────────────────────────────────────────────────────────


def test_no_query_per_model(world):
    def statements_for_a_page(limit):
        seen = statements(world.sessions)
        catalog(world.sessions, world.workspace, purpose="auto", limit=limit)
        return len(seen)

    for number in range(4):
        add_model(world.db, OPENROUTER, f"vendor/more-{number}")
    add_row(world.db, world.workspace, world.kept, approval_status="quarantined")

    assert statements_for_a_page(6) == statements_for_a_page(2)
