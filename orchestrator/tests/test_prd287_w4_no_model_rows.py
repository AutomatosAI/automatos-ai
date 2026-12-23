"""PRD-287 US-404 (D10): no installer adds a ``workspace_models`` row.

- A package's model member installs nothing: its answer says whether the workspace can already give it to an
  agent, needs a key for it (the no-key sentence), or cannot find it.
- A new workspace starts with no rows: the base-model seed is gone.
- Under an install lock (your own model server here), the lock's catalogue sync gives no workspace a row,
  and a new workspace with none can still choose the lock's models, is given the lock's default, runs them
  through the saves' check, and installs an agent on them.

In-memory SQLite over the real tables, the real callable rule (``helpers_prd287_w3_read``).
"""
from __future__ import annotations

import asyncio
import importlib.util
from types import SimpleNamespace as NS

import pytest

import services.agent_install_model as aim
import services.agent_quota as agent_quota
import services.package_installer as pi
from config import config
from core.llm.model_policy import check_model_for_agent
from core.llm.model_policy_install import current_install_policy
from core.llm.no_key import no_key_sentence
from core.llm.own_server_lock import sync_locked_own_server_catalog
from core.models.openrouter_cache import OpenRouterModelCache
from modules.tools.discovery import cascade_installer as ci
from services.package_model_member import STATUS_NEEDS_KEY, STATUS_NOT_IN_CATALOGUE, STATUS_NO_INSTALL_NEEDED
from services.workspace_default_model import workspace_new_agent_model_config
from tests.helpers_prd285_w1_own_server import add_install_model
from tests.helpers_prd287_w3_read import (
    add_model,
    add_workspace,
    by_id,
    catalog,
    install_key,
    open_world,
    sqlite_sessions,
)
from tests.helpers_prd287_w4_limit import workspace_model_rows

OPENROUTER = "openrouter"
VENDOR = "openai"            # no key here
OWN = "own_server"
LOCKED = "gpt-oss-20b"
OTHER_OWN = "qwen3-8b"
SERVER_ADDRESS = "http://model-server:8000/v1"


@pytest.fixture
def world(monkeypatch):
    """The local edition on the install's OpenRouter key; one OpenRouter model and one on a vendor with no key."""
    open_world(monkeypatch)
    install_key(monkeypatch, OPENROUTER)
    monkeypatch.setattr(agent_quota, "require_agent_room", lambda _db, _ws: None)
    sessions = sqlite_sessions()
    db = sessions()
    OpenRouterModelCache.__table__.create(bind=db.get_bind(), checkfirst=True)  # a name no row holds is looked up
    made = NS(db=db, sessions=sessions, workspace=add_workspace(db),
              open=add_model(db, OPENROUTER, "vendor/open"), keyless=add_model(db, VENDOR, "gpt-keyless"))
    yield made
    db.close()


def _member(world, ref):
    manifest = asyncio.run(pi._install_leaf(world.db, world.workspace, "llm", ref))
    [registration] = manifest.registrations
    return registration


# ── a package's model member ────────────────────────────────────────────────


def test_a_model_the_workspace_can_call_needs_no_install_and_gets_no_row(world):
    member = _member(world, "vendor/open")

    assert (member.type, member.status) == ("llm", STATUS_NO_INSTALL_NEEDED)
    assert member.message.startswith("Nothing is installed for ") and not member.added
    assert workspace_model_rows(world.db, world.workspace) == []


def test_a_model_whose_provider_has_no_key_says_so_and_gets_no_row(world):
    member = _member(world, "gpt-keyless")

    assert member.status == STATUS_NEEDS_KEY
    assert member.message == no_key_sentence(VENDOR, "gpt-keyless")
    assert workspace_model_rows(world.db, world.workspace) == []


def test_a_model_this_install_does_not_list_says_so(world):
    member = _member(world, "vendor/unknown")

    assert member.status == STATUS_NOT_IN_CATALOGUE
    assert member.message == "Nothing is installed for vendor/unknown: it is not in this install's model list."


def test_the_answer_carries_the_sentence_to_the_package_screen(world):
    manifest = asyncio.run(pi._install_leaf(world.db, world.workspace, "llm", "gpt-keyless"))

    [shown] = manifest.to_dict()["registrations"]
    assert (shown["status"], shown["message"]) == (STATUS_NEEDS_KEY, no_key_sentence(VENDOR, "gpt-keyless"))
    assert manifest.to_dict()["added_count"] == 0


# ── a new workspace ─────────────────────────────────────────────────────────


def test_the_new_workspace_model_seed_is_gone():
    assert importlib.util.find_spec("services.workspace_model_seeding") is None


# ── under an install lock ───────────────────────────────────────────────────


@pytest.fixture
def locked(world, monkeypatch):
    """The install locked to its own model server, allowing ``LOCKED`` (its default); the lock's sync run."""
    add_install_model(world.db, LOCKED)
    add_install_model(world.db, OTHER_OWN)
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", OWN)
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", LOCKED)
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", LOCKED)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", SERVER_ADDRESS)
    counts = sync_locked_own_server_catalog(world.db, current_install_policy())
    world.fresh = add_workspace(world.db, name="Fresh")
    world.counts = counts
    return world


def _template(provider, model_id):
    return NS(id=901, name="Clerk", description="d", agent_type="custom", configuration={},
              model_config={"provider": provider, "model_id": model_id}, tags=[], status="active",
              original_creator_id=None, version="1.0.0", persona_id=None, custom_persona_prompt=None,
              use_custom_persona=False, skills=[])


def test_the_locks_sync_gives_no_workspace_a_row(locked):
    assert "workspace_installed" not in locked.counts
    for workspace_id in (locked.workspace, locked.fresh):
        assert workspace_model_rows(locked.db, workspace_id) == []


def test_a_new_workspace_with_no_row_can_choose_and_run_the_locks_model(locked):
    model = by_id(catalog(locked.sessions, locked.fresh, purpose="agent"))[LOCKED]

    assert (model["callable"], model["choosable"]) == (True, True)
    assert check_model_for_agent(locked.db, locked.fresh, LOCKED, orchestrator_seat=False,
                                 provider=OWN) == (True, "allowed")


def test_a_new_workspace_is_given_the_locks_default(locked):
    config_given = workspace_new_agent_model_config(locked.db, locked.fresh)

    assert (config_given["provider"], config_given["model_id"]) == (OWN, LOCKED)


def test_an_agent_installed_in_a_new_workspace_runs_on_the_locks_model_with_no_row(locked):
    on_lock, _name = ci.clone_agent_to_workspace(locked.db, locked.fresh, _template(OWN, LOCKED))
    assert getattr(on_lock, ci.MODEL_OUTCOME_ATTR).code == aim.CODE_TEMPLATE_MODEL
    assert (on_lock.model_config["provider"], on_lock.model_config["model_id"]) == (OWN, LOCKED)

    elsewhere, _name = ci.clone_agent_to_workspace(locked.db, locked.fresh, _template(OPENROUTER, "vendor/open"))
    moved = getattr(elsewhere, ci.MODEL_OUTCOME_ATTR)
    assert (moved.code, moved.provider, moved.model_id) == (aim.CODE_WORKSPACE_DEFAULT, OWN, LOCKED)
    locked.db.commit()
    assert workspace_model_rows(locked.db, locked.fresh) == []
