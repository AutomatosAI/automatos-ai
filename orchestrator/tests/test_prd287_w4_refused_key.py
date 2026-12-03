"""PRD-287 Wave 4, US-405's first box (D26): a workspace's own key its provider refused.

With "use my key" on for the provider:

- where the edition bills (``saas``), the workspace's calls to that provider stop: the resolver raises
  ``OwnKeyRefusedError`` (a credit stop, code ``key_refused``) whose sentence names the key by its saved
  name, never the key, even with an install key and OpenRouter there to take over; the callable rule
  answers not callable with the same code and sentence; the agent factory never routes the call through
  OpenRouter instead; a chat turn shows the sentence with the code;
- where it does not bill (``local``), the install's key takes over, as for a key that failed when saved;
- with the switch off, or the key ``works`` or ``not_checked``, nothing changes;
- a Test that passes puts it right at once (no cache on the path);
- another workspace's refused key changes nothing for this one.

An in-memory SQLite database holds the workspaces and their keys (``helpers_prd285_w1_own_server``); the
install's keys are the env's only.
"""
from __future__ import annotations

import asyncio
import sys
import types
from types import SimpleNamespace

import pytest

from config import config
from consumers.chatbot.turn_errors import describe_turn_error
from core.llm import install_credentials, key_state
from core.llm import providers as registry
from core.llm.key_resolver import resolve_provider_key
from core.llm.refused_key import refused_key_sentence
from core.models.core import UserApiKey
from core.models.model_catalog_columns import KEY_NOT_CHECKED, KEY_REFUSED, KEY_WORKS
from core.models.workspaces import Workspace
from services import provider_access
from services.credits import routing
from services.credits.routing import (
    FUNDED_BY_CREDITS,
    FUNDED_BY_LOCAL,
    CreditsExhaustedError,
    Funding,
    OwnKeyRefusedError,
    is_credit_stop,
)
from tests.helpers_prd285_w1_own_server import add_workspace, keys_read_as_stored, sqlite_sessions

PROVIDER = "openrouter"
OWN_KEY = "sk-own-01"       # the workspace's key (made up, 9 characters)
INSTALL_KEY = "sk-inst-1"   # the install's env key (made up)
KEY_NAME = "Team key"
SENTENCE = ('OpenRouter refused your key "Team key". Replace it in Settings, or switch off \'use my key\' '
            "for OpenRouter to run on credits.")


@pytest.fixture
def world(monkeypatch):
    """No lock, no install key but the env's, a workspace with no key yet; the local edition until a test
    says the edition bills."""
    for spec in registry.REGISTRY.values():
        if spec.env_key:
            monkeypatch.setattr(config, spec.env_key, "", raising=False)
    for name in ("ENTERPRISE_LLM_PROVIDER", "ENTERPRISE_ALLOWED_MODELS", "ENTERPRISE_DEFAULT_MODEL",
                 "ENTERPRISE_SYSTEM_MODEL", "ENTERPRISE_EMBEDDING_MODEL", "OWN_MODEL_BASE_URL"):
        monkeypatch.setattr(config, name, "")
    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", False)
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", True)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", INSTALL_KEY)
    keys_read_as_stored(monkeypatch)
    monkeypatch.setitem(sys.modules, "core.llm.workspace_keys",
                        types.SimpleNamespace(get_platform_workspace_key=lambda _provider: None))
    monkeypatch.setattr(install_credentials, "install_credential_data", lambda _name: {})
    monkeypatch.setattr(provider_access, "operator_workspace_slugs", lambda _db: [])
    monkeypatch.setattr(provider_access, "credential_store_slugs", lambda _db, _slugs: [])
    state = SimpleNamespace(funding=Funding(FUNDED_BY_LOCAL))
    monkeypatch.setattr(routing, "workspace_funding", lambda _db, _ws, background=False: state.funding)
    db = sqlite_sessions()()
    state.db, state.workspace, state.other = db, add_workspace(db), add_workspace(db, name="Other")
    yield state
    db.close()


def _bills(world, monkeypatch) -> None:
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    world.funding = Funding(FUNDED_BY_CREDITS, spendable=100)


def _key(world, workspace, status: str, *, switch: bool = True, provider: str = PROVIDER) -> UserApiKey:
    """``workspace`` saves a key for ``provider`` in state ``status`` and sets its "use my key" switch."""
    row = world.db.get(Workspace, workspace)
    row.settings = {**(row.settings or {}), "byok_overrides": {provider: switch}}
    key = UserApiKey(workspace_id=workspace, provider=provider, encrypted_key=OWN_KEY, display_name=KEY_NAME,
                     is_active=True, check_status=status)
    world.db.add(key)
    world.db.commit()
    return key


def _resolve(world, workspace=None, **kwargs):
    return resolve_provider_key(world.db, PROVIDER, workspace_id=workspace or world.workspace, agent_name="t",
                                **kwargs)


def _access(world, workspace=None) -> provider_access.ProviderAccess:
    return provider_access.workspace_provider_access(world.db, workspace or world.workspace)[PROVIDER]


# ── where the edition bills: the calls stop, naming the key ─────────────────


def test_the_sentence_names_the_key_by_its_saved_name_and_gives_both_ways_out():
    assert refused_key_sentence(PROVIDER, KEY_NAME) == SENTENCE
    assert refused_key_sentence(PROVIDER, "") == SENTENCE.replace('your key "Team key"', "your own key")
    long_name = "n" * 200
    assert len(refused_key_sentence(PROVIDER, long_name)) < len(SENTENCE) + 100


@pytest.mark.parametrize("own_keys_only", [False, True])
def test_where_it_bills_a_refused_key_stops_the_call_with_the_install_key_there(world, monkeypatch, own_keys_only):
    _bills(world, monkeypatch)
    _key(world, world.workspace, KEY_REFUSED)

    with pytest.raises(OwnKeyRefusedError) as stopped:
        _resolve(world, own_keys_only=own_keys_only)

    assert str(stopped.value) == SENTENCE and OWN_KEY not in str(stopped.value)
    assert stopped.value.error_code == routing.KEY_REFUSED_CODE == "key_refused"
    assert is_credit_stop(stopped.value) and isinstance(stopped.value, CreditsExhaustedError)


def test_where_it_bills_the_callable_rule_says_not_callable_with_the_code_and_the_sentence(world, monkeypatch):
    _bills(world, monkeypatch)
    _key(world, world.workspace, KEY_REFUSED)

    access = _access(world)

    assert (access.is_callable, access.lane, access.pays) == (False, None, None)
    assert (access.reason, access.message) == (provider_access.REASON_KEY_REFUSED, SENTENCE)
    assert provider_access.own_key_slugs(world.db, world.workspace) == frozenset({PROVIDER})
    assert provider_access.provider_lanes(world.db, world.workspace)[PROVIDER].install is None


def test_where_it_bills_a_model_row_and_a_refused_save_name_the_key(world, monkeypatch):
    """What the popup shows on a model of the provider, and what a save of one is refused with, is the
    access answer's own sentence: the key by the name it was saved under, not the words for no key."""
    from services import model_choice

    _bills(world, monkeypatch)
    _key(world, world.workspace, KEY_REFUSED)
    access = _access(world)
    model = SimpleNamespace(id=1, model_id="some/model", serving_provider=PROVIDER, workspace_id=None)
    rules = model_choice.ChoiceRules(purpose=model_choice.PURPOSE_LIST, access={PROVIDER: access})

    reason = model_choice.not_choosable_reason(model, rules)

    assert (reason.code, reason.message) == (provider_access.REASON_KEY_REFUSED, SENTENCE)
    assert model_choice.refusal_sentence(model, access) == f"OpenRouter some/model: {SENTENCE}"


def test_a_provider_the_answer_does_not_name_keeps_the_no_key_words(world):
    from services import model_choice

    model = SimpleNamespace(id=1, model_id="some/model", serving_provider="anthropic", workspace_id=None)
    rules = model_choice.ChoiceRules(purpose=model_choice.PURPOSE_LIST, access={})

    reason = model_choice.not_choosable_reason(model, rules)

    assert reason.code == provider_access.REASON_NO_KEY
    assert reason.message == provider_access.reason_message(provider_access.REASON_NO_KEY)


def test_where_it_bills_the_factory_never_routes_the_call_through_openrouter(world, monkeypatch):
    from modules.agents.factory.agent_factory import AgentFactory

    _bills(world, monkeypatch)
    _key(world, world.workspace, KEY_REFUSED, provider="anthropic")
    factory = AgentFactory(db_session=world.db)
    monkeypatch.setattr(factory, "_platform_unfunded", lambda _ws: None)

    with pytest.raises(OwnKeyRefusedError) as stopped:
        asyncio.run(factory._activation_key({"provider": "anthropic", "model": "claude-haiku-5-5"}, "Auto",
                                            world.workspace))

    assert str(stopped.value) == refused_key_sentence("anthropic", KEY_NAME)


def test_a_chat_turn_shows_the_sentence_with_the_code():
    error = describe_turn_error(OwnKeyRefusedError(SENTENCE, provider=PROVIDER), agent_name="Auto")
    assert (error.code, error.message) == ("key_refused", SENTENCE)


# ── nothing changes for a key that works, one not checked, or the switch off ─


@pytest.mark.parametrize("status", [KEY_WORKS, KEY_NOT_CHECKED])
@pytest.mark.parametrize("edition_bills", [True, False])
def test_a_key_that_works_or_is_not_checked_is_used_as_before(world, monkeypatch, status, edition_bills):
    if edition_bills:
        _bills(world, monkeypatch)
    _key(world, world.workspace, status)

    resolved = _resolve(world)

    assert (resolved.api_key, resolved.is_byok) == (OWN_KEY, True)
    assert (_access(world).is_callable, _access(world).lane) == (True, provider_access.LANE_OWN_KEY)


def test_with_the_switch_off_a_refused_key_changes_nothing(world, monkeypatch):
    _bills(world, monkeypatch)
    _key(world, world.workspace, KEY_REFUSED, switch=False)

    resolved = _resolve(world)

    assert (resolved.api_key, resolved.is_byok) == (INSTALL_KEY, False)
    assert (_access(world).is_callable, _access(world).pays) == (True, provider_access.PAYS_CREDITS)


# ── where it does not bill: the install's key takes over ────────────────────


def test_where_it_does_not_bill_the_installs_key_takes_over(world):
    _key(world, world.workspace, KEY_REFUSED)

    resolved = _resolve(world)
    access = _access(world)

    assert (resolved.api_key, resolved.is_byok) == (INSTALL_KEY, False)
    assert (access.is_callable, access.lane, access.pays) == (True, provider_access.LANE_ENV,
                                                             provider_access.PAYS_INSTALL_KEY)
    assert provider_access.own_key_slugs(world.db, world.workspace) == frozenset()


def test_where_it_does_not_bill_a_working_key_beside_a_refused_one_is_used(world):
    _key(world, world.workspace, KEY_REFUSED)
    _key(world, world.workspace, KEY_WORKS)

    assert _resolve(world).is_byok is True


# ── a Test that passes puts it right at once ────────────────────────────────


def test_a_test_that_passes_opens_the_provider_at_once(world, monkeypatch):
    _bills(world, monkeypatch)
    key = _key(world, world.workspace, KEY_REFUSED)
    with pytest.raises(OwnKeyRefusedError):
        _resolve(world)

    passed = SimpleNamespace(valid=True, checked=True, failure=None, message="ok", tested_at=None)
    assert key_state.record_test(key, passed, OWN_KEY) is True
    world.db.commit()

    assert _resolve(world).api_key == OWN_KEY
    assert _access(world).is_callable is True


# ── one workspace's key state is its own ────────────────────────────────────


def test_another_workspaces_refused_key_changes_nothing_here(world, monkeypatch):
    _bills(world, monkeypatch)
    _key(world, world.other, KEY_REFUSED)
    _key(world, world.workspace, KEY_WORKS)

    assert _resolve(world).api_key == OWN_KEY
    assert _access(world).is_callable is True
    with pytest.raises(OwnKeyRefusedError):
        _resolve(world, world.other)


# ── the routes that reach a workspace's own model server ────────────────────


def test_the_own_server_routes_answer_a_refused_key_with_its_sentence(monkeypatch):
    """``_workspace_server`` is the one place the own-server routes resolve the workspace's key: a refused
    key where the edition bills is a 409 with the sentence, not an unhandled error."""
    from fastapi import HTTPException

    import api.own_server_models as osm

    def _refused(*_args, **_kwargs):
        raise OwnKeyRefusedError(SENTENCE, provider=osm.own.OWN_SERVER)

    monkeypatch.setattr(osm, "_require_own_server", lambda _db, _workspace_id: None)
    monkeypatch.setattr(osm.key_resolver, "resolve_provider_key", _refused)

    with pytest.raises(HTTPException) as answered:
        osm._workspace_server(None, "workspace")

    assert (answered.value.status_code, answered.value.detail) == (409, SENTENCE)
