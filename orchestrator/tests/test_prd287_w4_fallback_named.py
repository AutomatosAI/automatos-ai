"""PRD-287 R6 (US-405's third box): a fallback is named.

- ``services.model_fallback.call_state``: a model whose own provider cannot be called is served by
  OpenRouter when OpenRouter can be called and has a name for it, as the agent factory routes it; never for
  a provider whose key was refused where the edition bills (D26), and never for one whose calls are never
  rerouted (your own model server). Its words are R6's, built from the labels.
- The catalogue (``GET /api/marketplace/llm/catalog``) carries ``served_by`` for such a model, and nothing for
  a model its own provider serves. The model stays not callable and not choosable: a new choice never relies
  on the fallback.

In-memory SQLite over the real tables and the real callable rule (``helpers_prd287_w3_read``).
"""
from __future__ import annotations

import pytest

from services import model_fallback
from services.provider_access import REASON_KEY_REFUSED, REASON_NO_KEY, ProviderAccess
from tests.helpers_prd287_w3_read import (
    add_model,
    add_workspace,
    catalog,
    install_key,
    open_world,
    own_key,
    sqlite_sessions,
)

ANTHROPIC = "anthropic"
OPENAI = "openai"
OPENROUTER = "openrouter"
GPT = "gpt-x"
CLAUDE = "claude-o"


def _closed(provider, reason=REASON_NO_KEY):
    return ProviderAccess(provider=provider, is_callable=False, reason=reason)


def _open(provider):
    return ProviderAccess(provider=provider, is_callable=True, lane="env", pays="install_key")


def test_openrouter_serves_a_model_whose_provider_has_no_key_and_says_so():
    access = {OPENAI: _closed(OPENAI), OPENROUTER: _open(OPENROUTER)}

    state = model_fallback.call_state(OPENAI, GPT, access)

    assert (state.served, state.served_by) == (True, OPENROUTER)
    assert state.running_through == "running through OpenRouter (no OpenAI key)"


def test_a_model_its_own_provider_serves_names_no_fallback():
    state = model_fallback.call_state(OPENAI, GPT, {OPENAI: _open(OPENAI), OPENROUTER: _open(OPENROUTER)})

    assert (state.served, state.served_by, state.running_through) == (True, None, None)


@pytest.mark.parametrize("access", [
    {OPENAI: _closed(OPENAI), OPENROUTER: _closed(OPENROUTER)},                      # OpenRouter has no key
    {OPENAI: _closed(OPENAI, REASON_KEY_REFUSED), OPENROUTER: _open(OPENROUTER)},    # D26: the call stops
])
def test_no_fallback_serves_it(access):
    assert model_fallback.call_state(OPENAI, GPT, access).served is False


def test_a_provider_whose_calls_are_never_rerouted_is_never_served_by_openrouter():
    access = {"own_server": _closed("own_server"), OPENROUTER: _open(OPENROUTER)}

    assert model_fallback.call_state("own_server", "qwen3-8b", access).served is False


@pytest.fixture
def world(monkeypatch):
    open_world(monkeypatch)
    sessions = sqlite_sessions()
    db = sessions()
    workspace = add_workspace(db)
    add_model(db, OPENAI, GPT)
    add_model(db, ANTHROPIC, CLAUDE)
    own_key(db, workspace, ANTHROPIC)
    yield sessions, workspace
    db.close()


def _served_by(sessions, workspace):
    return {m["model_id"]: (m["served_by"], m["callable"], m["choosable"])
            for m in catalog(sessions, workspace)["models"]}


def test_the_catalogue_names_the_provider_that_serves_a_closed_model(world, monkeypatch):
    sessions, workspace = world
    before = _served_by(sessions, workspace)
    install_key(monkeypatch, OPENROUTER)

    after = _served_by(sessions, workspace)

    assert before[GPT] == (None, False, False)          # nothing serves it
    assert after[GPT] == (OPENROUTER, False, False)     # OpenRouter serves it; still not a choice
    assert after[CLAUDE] == (None, True, True)          # its own provider serves it
