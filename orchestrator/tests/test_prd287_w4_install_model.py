"""PRD-287 US-404 (D10, D23): the model an installed agent takes, and what the install says about it.

A copy of a Marketplace template (``cascade_installer.clone_agent_to_workspace``, which every agent install and
a playbook's cascade use) takes the template's model when this workspace can choose it; else the same model
through OpenRouter, the fallback a call takes; else the workspace's default. A session template where session
mode is off becomes an ordinary agent on the default. Each answer carries a stable code and a plain sentence,
and nothing adds a ``workspace_models`` row.

Over the in-memory SQLite world of ``helpers_prd287_w4_limit``: the local edition, the install's made-up
OpenRouter key and no other, two OpenRouter models (``IN``, which the workspace added, and ``OUT``), Auto on
``IN`` (the workspace's default).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest

import services.agent_install_model as aim
import services.agent_quota as agent_quota
from config import config
from core.llm import new_agent_model
from core.llm import providers as registry
from core.llm.no_key import provider_label
from core.models import Agent
from core.models.openrouter_cache import OpenRouterModelCache
from modules.tools.discovery import cascade_installer as ci
from services.package_installer import InstallManifest, _absorb_cascade
from tests.helpers_prd287_w3_read import add_model
from tests.helpers_prd287_w4_limit import (
    IN,
    OPENROUTER,
    OUT,
    limit_world,
    switch_on,
    workspace_model_rows,
)

VENDOR = "openai"                  # a vendor OpenRouter serves, with no key here
VENDOR_MODEL = "gpt-t"
LONE_MODEL = "gpt-lone"            # on the vendor only: OpenRouter has no row for it
DEFAULT = (OPENROUTER, IN)
DEFAULT_WORDS = aim.route_words(*DEFAULT)


@pytest.fixture
def world(monkeypatch):
    made = limit_world(monkeypatch)
    # A model with no row on OpenRouter is looked for in OpenRouter's cached list (the catalogue's own lookup).
    OpenRouterModelCache.__table__.create(bind=made.db.get_bind(), checkfirst=True)
    monkeypatch.setattr(new_agent_model, "default_route", lambda: ("anthropic", "claude-x"))
    monkeypatch.setattr(agent_quota, "require_agent_room", lambda _db, _ws: None)
    monkeypatch.setattr(config, "CLI_RUNTIME_ENABLED", False)
    made.vendor = add_model(made.db, VENDOR, VENDOR_MODEL)
    made.twin_id = registry.openrouter_model_id(VENDOR, VENDOR_MODEL)
    made.twin = add_model(made.db, OPENROUTER, made.twin_id)
    add_model(made.db, VENDOR, LONE_MODEL)
    return made


@pytest.fixture
def quiet_cascade(monkeypatch):
    """The cascade's plugin and tool steps read tables this world has not got; an agent with none skips them."""
    for name in ("_copy_tool_assignments", "_connect_no_sign_in_apps"):
        monkeypatch.setattr(ci, name, lambda *_a, **_k: [])

    async def no_plugins(*_args):
        return None

    monkeypatch.setattr(ci, "_cascade_plugins", no_plugins)


def _template(provider=None, model_id=None, configuration=None, **extra):
    model_config = {"provider": provider, "model_id": model_id, "temperature": 0.2, **extra} if model_id else None
    return NS(id=900, name="Bookkeeper", description="d", agent_type="custom", configuration=configuration or {},
              model_config=model_config, tags=[], status="active", original_creator_id=None, version="1.0.0",
              persona_id=None, custom_persona_prompt=None, use_custom_persona=False, skills=[])


def _install(world, template):
    cloned, _name = ci.clone_agent_to_workspace(world.db, world.workspace, template)
    world.db.commit()
    return cloned, getattr(cloned, ci.MODEL_OUTCOME_ATTR)


def _route(agent):
    return agent.model_config["provider"], agent.model_config["model_id"]


def test_a_template_model_the_workspace_can_choose_is_the_copys_model(world):
    cloned, outcome = _install(world, _template(OPENROUTER, OUT))

    assert _route(cloned) == (OPENROUTER, OUT) and cloned.model_config["temperature"] == 0.2
    assert (outcome.code, outcome.reason) == (aim.CODE_TEMPLATE_MODEL, None)
    assert outcome.message == f"Installed on {aim.route_words(OPENROUTER, OUT)}, the template's model."


def test_a_vendor_with_no_key_gives_the_same_model_through_openrouter_and_says_so(world):
    assert "/" in world.twin_id and not registry.stays_put(VENDOR)  # the fallback a call takes (R6)

    cloned, outcome = _install(world, _template(VENDOR, VENDOR_MODEL))

    assert _route(cloned) == (OPENROUTER, world.twin_id)
    assert (outcome.code, outcome.reason) == (aim.CODE_TEMPLATE_MODEL_ELSEWHERE, "no_key")
    assert outcome.message == (f"Installed on {aim.route_words(OPENROUTER, world.twin_id)}, the template's model "
                               f"through {provider_label(OPENROUTER)}: this workspace has no key for "
                               f"{provider_label(VENDOR)}.")
    assert (outcome.template_provider, outcome.template_model_id) == (VENDOR, VENDOR_MODEL)


def test_a_vendor_with_no_key_and_no_openrouter_twin_gives_the_workspaces_default(world):
    cloned, outcome = _install(world, _template(VENDOR, LONE_MODEL))

    assert _route(cloned) == DEFAULT
    assert (outcome.code, outcome.reason) == (aim.CODE_WORKSPACE_DEFAULT, "no_key")
    assert outcome.message == (f"Installed on {DEFAULT_WORDS}, this workspace's default model: this workspace "
                               f"has no key for {provider_label(VENDOR)}.")


def test_a_model_the_owners_limit_keeps_out_gives_the_default_with_the_limits_sentence(world):
    switch_on(world.db, world.workspace)

    cloned, outcome = _install(world, _template(OPENROUTER, OUT))

    assert _route(cloned) == DEFAULT and outcome.reason == "outside_limit"
    assert outcome.message.startswith(f"Installed on {DEFAULT_WORDS}, this workspace's default model: the "
                                      f"template's model, {aim.route_words(OPENROUTER, OUT)}, cannot be chosen here.")


@pytest.mark.parametrize("template,reason,why", [
    (lambda: _template("anthropic", "claude-gone"), aim.REASON_NOT_IN_CATALOGUE,
     "is not in this install's model list."),
    (lambda: _template(), aim.REASON_NO_TEMPLATE_MODEL, "the template names no model."),
])
def test_a_template_model_that_cannot_be_found_gives_the_default(world, template, reason, why):
    cloned, outcome = _install(world, template())

    assert _route(cloned) == DEFAULT
    assert (outcome.code, outcome.reason) == (aim.CODE_WORKSPACE_DEFAULT, reason) and outcome.message.endswith(why)


def test_a_retired_template_model_gives_the_default(world):
    add_model(world.db, OPENROUTER, "vendor/old", status="deprecated")

    cloned, outcome = _install(world, _template(OPENROUTER, "vendor/old"))

    assert _route(cloned) == DEFAULT and outcome.reason == aim.REASON_RETIRED


def test_a_session_template_is_installed_as_an_ordinary_agent_while_session_mode_is_off(world):
    session = {"runtime": "cli", "provider": "claude_code", "model": "opus", "working_directory": "/w"}

    cloned, outcome = _install(world, _template(configuration=session))

    assert cloned.configuration["runtime"] == "api"
    assert not {"provider", "model"} & set(cloned.configuration)
    assert _route(cloned) == DEFAULT
    assert (outcome.code, outcome.reason) == (aim.CODE_SESSION_MADE_ORDINARY, aim.REASON_SESSION_MODE_OFF)
    assert outcome.message == (f"Installed as an ordinary agent on {DEFAULT_WORDS}, this workspace's default "
                               "model: the template runs as a session agent, and session mode is off on this "
                               "install.")


def test_a_session_template_stays_a_session_agent_where_session_mode_is_on(world, monkeypatch):
    monkeypatch.setattr(config, "CLI_RUNTIME_ENABLED", True)
    session = {"runtime": "cli", "provider": "claude_code", "model": "opus"}

    cloned, outcome = _install(world, _template(configuration=session))

    assert cloned.configuration == session and outcome.code == aim.CODE_SESSION_AGENT


def test_an_install_and_its_cascade_add_no_workspace_models_row_and_answer_with_the_sentence(world, quiet_cascade):
    before = workspace_model_rows(world.db, world.workspace)
    template = _template(VENDOR, LONE_MODEL)
    cloned, outcome = _install(world, template)
    cascade = asyncio.run(ci.cascade_agent_dependencies(world.db, world.workspace, template, cloned))

    assert workspace_model_rows(world.db, world.workspace) == before
    [answer] = cascade.installed_dependencies
    assert (answer["type"], answer["status"], answer["code"]) == ("model", outcome.code, outcome.code)
    assert answer["message"] == outcome.message and answer["agent_id"] == cloned.id
    assert ci.install_message("Bookkeeper", cascade) == f"Bookkeeper installed successfully. {outcome.message}"
    manifest = InstallManifest()
    _absorb_cascade(manifest, cascade)
    assert [(r.type, r.status, r.message) for r in manifest.registrations] == [
        ("llm", outcome.code, outcome.message)]
    assert manifest.added == []


def test_a_reused_copy_keeps_its_model_and_the_cascade_reports_none(world, quiet_cascade):
    first, _outcome = _install(world, _template(OPENROUTER, OUT))
    world.db.expunge_all()
    reused = world.db.get(Agent, first.id)  # the workspace's copy, read again as a re-install finds it

    cascade = asyncio.run(ci.cascade_agent_dependencies(world.db, world.workspace, _template(VENDOR, LONE_MODEL),
                                                        reused))

    assert cascade.installed_dependencies == [] and _route(reused) == (OPENROUTER, OUT)


def test_a_refused_key_is_never_fallen_back_from_where_the_edition_bills(world, monkeypatch):
    from tests.helpers_prd287_w3_read import own_key

    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    own_key(world.db, world.workspace, VENDOR, check_status="refused")

    cloned, outcome = _install(world, _template(VENDOR, VENDOR_MODEL))

    assert _route(cloned) == DEFAULT
    assert (outcome.code, outcome.reason) == (aim.CODE_WORKSPACE_DEFAULT, "key_refused")
    assert provider_label(VENDOR) in outcome.message and "refused" in outcome.message


def test_a_refused_key_where_the_edition_does_not_bill_follows_the_fallback_rule(world, monkeypatch):
    from services import provider_access
    from services.model_fallback import fallback_serves
    from tests.helpers_prd287_w3_read import own_key

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    own_key(world.db, world.workspace, VENDOR, check_status="refused")
    access = provider_access.workspace_provider_access(world.db, world.workspace)
    serves = fallback_serves(VENDOR, VENDOR_MODEL, access)

    cloned, outcome = _install(world, _template(VENDOR, VENDOR_MODEL))

    expected = (aim.CODE_TEMPLATE_MODEL_ELSEWHERE, (OPENROUTER, world.twin_id)) if serves else (
        aim.CODE_WORKSPACE_DEFAULT, DEFAULT)
    assert (outcome.code, _route(cloned)) == expected
