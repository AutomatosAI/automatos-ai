"""PRD-287 US-501 (1): ``platform_list_llms`` answers from the model popup's read.

- It lists the models this workspace can call now, with who pays and the facts, and nothing it cannot call.
- It lists what the popup lists for the same purpose (``GET /api/marketplace/llm/catalog``, callable only).
- It is bounded by a named constant, says how many more match, and refuses a filter outside its closed set.
- Asked what a key would add (or with nothing callable), it names the providers a key would open.
- Under the owner's limit it lists the workspace's list only; under the install lock, the lock's models
  only and no providers a key would open.
- It never reads OpenRouter's cache: no statement it runs names that table (which this database lacks).

In-memory SQLite over the real tables, the real callable rule (``helpers_prd287_w3_read``).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from config import config
from modules.tools.discovery import handlers_tools_llms
from modules.tools.discovery.llm_listing import LISTED_DEFAULT, LISTED_MAX, list_llms
from tests.helpers_prd287_w3_read import (
    add_model,
    add_workspace,
    catalog,
    install_key,
    open_world,
    routes,
    sqlite_sessions,
    statements,
)
from tests.helpers_prd287_w4_limit import IN, OUT, limit_world, switch_on

OPENROUTER = "openrouter"
ANTHROPIC = "anthropic"
OWN = "own_server"
LOCKED_MODEL = "gpt-oss-20b"
SERVER_ADDRESS = "http://model-server:8000/v1"


@pytest.fixture
def world(monkeypatch):
    """A workspace on the install's OpenRouter key; an Anthropic model it has no key for."""
    open_world(monkeypatch)
    install_key(monkeypatch, OPENROUTER)
    sessions = sqlite_sessions()
    db = sessions()
    workspace = add_workspace(db)
    add_model(db, OPENROUTER, "vendor/sees", vision=True, installs=2)
    add_model(db, OPENROUTER, "vendor/plain", installs=1)
    add_model(db, ANTHROPIC, "claude-closed")
    yield SimpleNamespace(db=db, sessions=sessions, workspace=workspace)
    db.close()


def _ids(answer):
    return [(m["provider"], m["model_id"]) for m in answer["models"]]


def test_it_lists_only_what_the_workspace_can_call_with_who_pays(world):
    answer = asyncio.run(handlers_tools_llms.list_llms(world.db, world.workspace, {}))
    assert answer["success"] is True
    assert sorted(_ids(answer)) == [(OPENROUTER, "vendor/plain"), (OPENROUTER, "vendor/sees")]
    model = answer["models"][0]
    assert (model["who_pays"], model["paid_by"]) == ("install_key", "Install's key")
    assert model["price_per_1k_tokens"] == {"input": 0.001, "output": 0.002}
    assert model["context_window"] == 32_768 and "tools" in model["can"]
    assert (answer["limited"], answer["locked"], answer["more"]) == (False, False, False)
    assert "providers_a_key_would_open" not in answer


def test_it_lists_what_the_popup_lists_for_the_same_purpose(world):
    for purpose in ("agent", "auto"):
        popup = catalog(world.sessions, world.workspace, purpose=purpose, callable_only=True)
        answer = list_llms(world.db, world.workspace, {"purpose": purpose, "sort_by": "name"})
        assert sorted(_ids(answer)) == sorted(routes(popup)), purpose


def test_it_is_bounded_and_says_how_many_more(world):
    for number in range(LISTED_DEFAULT + 3):
        add_model(world.db, OPENROUTER, f"vendor/more-{number:02d}")
    answer = list_llms(world.db, world.workspace, {})
    assert answer["count"] == LISTED_DEFAULT and answer["total"] == LISTED_DEFAULT + 5
    assert answer["more"] is True and answer["more_words"].startswith("5 more models match")
    assert list_llms(world.db, world.workspace, {"limit": 500})["limit"] == LISTED_MAX
    assert list_llms(world.db, world.workspace, {"limit": "many"})["limit"] == LISTED_DEFAULT


def test_it_filters_and_refuses_a_value_outside_the_closed_set(world):
    seeing = list_llms(world.db, world.workspace, {"capability": "vision"})
    assert _ids(seeing) == [(OPENROUTER, "vendor/sees")]
    assert list_llms(world.db, world.workspace, {"search": "plain"})["total"] == 1
    assert list_llms(world.db, world.workspace, {"capability": "json_mode"})["success"] is True
    refused = list_llms(world.db, world.workspace, {"tier": "luxury"})
    assert refused == {"success": False, "error": "tier must be one of: free, budget, mid, premium."}


def test_asked_what_a_key_would_add_it_names_the_providers_a_key_opens(world):
    answer = list_llms(world.db, world.workspace, {"what_a_key_would_add": True})
    closed = {group["provider"]: group for group in answer["providers_a_key_would_open"]}
    assert set(closed) == {ANTHROPIC}
    assert closed[ANTHROPIC]["models_a_key_would_add"] == 1
    assert closed[ANTHROPIC]["why_closed"] and closed[ANTHROPIC]["key_card"] is True


def test_where_the_install_keeps_keys_no_provider_offers_the_key_card(world, monkeypatch):
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", False)
    closed = list_llms(world.db, world.workspace, {"what_a_key_would_add": True})["providers_a_key_would_open"]
    assert closed and not any(group["key_card"] for group in closed)


def test_with_nothing_callable_it_names_what_a_key_would_open(monkeypatch):
    open_world(monkeypatch)
    sessions = sqlite_sessions()
    db = sessions()
    workspace = add_workspace(db)
    add_model(db, ANTHROPIC, "claude-closed")
    answer = list_llms(db, workspace, {})
    assert answer["total"] == 0
    assert [group["provider"] for group in answer["providers_a_key_would_open"]] == [ANTHROPIC]


def test_a_search_that_matches_nothing_does_not_list_providers_a_key_would_open(world):
    for narrowed in ({"search": "no-such-model"}, {"provider": "no-such-provider"}, {"capability": "reasoning"}):
        answer = list_llms(world.db, world.workspace, narrowed)
        assert answer["total"] == 0 and "providers_a_key_would_open" not in answer, narrowed
    asked = list_llms(world.db, world.workspace, {"search": "no-such-model", "what_a_key_would_add": True})
    assert [group["provider"] for group in asked["providers_a_key_would_open"]] == [ANTHROPIC]


def test_under_the_owners_limit_it_lists_the_workspaces_list_only(monkeypatch):
    world = limit_world(monkeypatch)
    assert {m["model_id"] for m in list_llms(world.db, world.workspace, {})["models"]} == {IN, OUT}
    switch_on(world.db, world.workspace)
    answer = list_llms(world.db, world.workspace, {})
    assert [m["model_id"] for m in answer["models"]] == [IN]
    assert answer["limited"] is True


def test_under_the_install_lock_it_lists_the_locks_models_only(world, monkeypatch):
    from tests.helpers_prd285_w1_own_server import add_install_model

    add_install_model(world.db, LOCKED_MODEL)
    add_install_model(world.db, "another-own-model")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", OWN)
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", LOCKED_MODEL)
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", LOCKED_MODEL)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", SERVER_ADDRESS)

    answer = list_llms(world.db, world.workspace, {"what_a_key_would_add": True})
    assert _ids(answer) == [(OWN, LOCKED_MODEL)]
    assert answer["locked"] is True and "providers_a_key_would_open" not in answer


def test_it_never_reads_openrouters_cache(world):
    seen = statements(world.sessions)
    db = world.sessions()
    list_llms(db, world.workspace, {"what_a_key_would_add": True, "capability": "tools"})
    db.close()
    assert seen and not [statement for statement in seen if "openrouter_model_cache" in statement]


def test_the_listing_runs_off_the_event_loop(world, monkeypatch):
    ran = []

    async def threaded(function, *args, **kwargs):
        ran.append(function.__name__)
        return function(*args, **kwargs)

    monkeypatch.setattr(handlers_tools_llms, "run_in_threadpool", threaded)
    assert asyncio.run(handlers_tools_llms.list_llms(world.db, world.workspace, {}))["success"] is True
    assert ran == ["list_llms"]
