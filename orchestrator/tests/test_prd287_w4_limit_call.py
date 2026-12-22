"""PRD-287 US-401 (D21): the owner's limit stops calls too.

- ``services.model_limit_call.refuse_outside_the_limit``, called directly: a call on a model outside the
  list is refused with the limit's reason; a listed model's own route passes, and so does the OpenRouter
  route an agent on it falls back to; with the limit off, for a call built from the install's settings, and
  for a call no workspace makes, nothing is refused. A failed read refuses the call and is not remembered.
- Its cache: a second call reads nothing; each workspace has its own answer, never another's; switching
  the limit, adding to the list and taking off it (the routes) clear that workspace's answer.
- Through ``LLMManager``: the call is refused before a client is built.
  ``test_a_call_outside_the_limit_is_refused_before_a_client_is_built`` WAITS for the one line in
  ``LLMManager._credit_gate`` that runs the check (added when the lanes are combined); until then it fails.

In-memory SQLite over the real tables (``helpers_prd287_w4_limit``); the check's own session is the test's.
"""
from __future__ import annotations

import pytest

from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.manager import LLMManager
from services import model_limit, model_limit_call
from services.model_limit_call import CHECK_FAILED, ModelOutsideLimit, refuse_outside_the_limit
from tests.helpers_prd287_w3_read import add_model, add_row, add_workspace
from tests.helpers_prd287_w4_limit import (
    ANTHROPIC,
    IN,
    LIMIT,
    OPENROUTER,
    OUT,
    REMOVE,
    SWITCH,
    client_for,
    limit_world,
    switch_on,
)

CALL_KEY = "call-k1"  # made up
MESSAGES = [{"role": "user", "content": "hi"}]


class _ClientBuilt(Exception):
    """Raised where the client would be built: the call was let through."""


@pytest.fixture
def world(monkeypatch):
    built = limit_world(monkeypatch)
    monkeypatch.setattr(model_limit_call, "_remembered", {})
    opened = []

    def _session():
        opened.append(1)
        return built.sessions()

    monkeypatch.setattr(model_limit_call, "_open_session", _session)
    built.opened = opened
    yield built
    built.db.close()


def _config(provider, model_id):
    return LLMConfig(provider=provider, model=model_id, api_key=CALL_KEY)


def _refused(config, workspace, **kwargs):
    with pytest.raises(ModelOutsideLimit) as refused:
        refuse_outside_the_limit(config, workspace, **kwargs)
    return str(refused.value)


# ── the check ───────────────────────────────────────────────────────────────


def test_on_a_call_outside_the_list_is_refused_with_the_reason(world):
    switch_on(world.db, world.workspace)

    assert _refused(_config(LLMProvider.OPENROUTER, OUT), world.workspace) == (
        model_limit.outside_limit_sentence(OPENROUTER, OUT))
    refuse_outside_the_limit(_config(LLMProvider.OPENROUTER, IN), world.workspace)  # on the list


def test_on_an_agent_on_a_listed_model_still_runs_by_its_openrouter_fallback(world):
    claude = add_model(world.db, ANTHROPIC, "claude-haiku-5-5")
    add_row(world.db, world.workspace, claude)
    switch_on(world.db, world.workspace)

    refuse_outside_the_limit(_config(LLMProvider.ANTHROPIC, "claude-haiku-5-5"), world.workspace)
    refuse_outside_the_limit(_config(LLMProvider.OPENROUTER, "anthropic/claude-haiku-5.5"), world.workspace)
    _refused(_config(LLMProvider.OPENROUTER, "anthropic/claude-opus-5.5"), world.workspace)


def test_off_and_for_the_installs_own_calls_nothing_is_refused(world):
    refuse_outside_the_limit(_config(LLMProvider.OPENROUTER, OUT), world.workspace)  # off
    switch_on(world.db, world.workspace)
    model_limit_call.forget(world.workspace)

    refuse_outside_the_limit(_config(LLMProvider.OPENROUTER, OUT), world.workspace, from_settings=True)
    refuse_outside_the_limit(_config(LLMProvider.OPENROUTER, OUT), None)


def test_a_failed_read_refuses_the_call_and_is_not_remembered(world, monkeypatch):
    def _broken():
        raise RuntimeError("database away")

    monkeypatch.setattr(model_limit_call, "_open_session", _broken)

    assert _refused(_config(LLMProvider.OPENROUTER, IN), world.workspace) == CHECK_FAILED.format(model=IN)
    assert model_limit_call._remembered == {}


def test_a_failed_read_serves_the_last_answer_and_waits_before_asking_again(world, monkeypatch):
    """A workspace this process already has an answer for keeps it through a database fault: its listed
    model still runs, a model off its list is still refused, and the database is not asked on every call."""
    switch_on(world.db, world.workspace)
    refuse_outside_the_limit(_config(LLMProvider.OPENROUTER, IN), world.workspace)  # read and remembered
    expires, answer, read_at = model_limit_call._remembered[world.workspace]
    model_limit_call._remembered[world.workspace] = (0.0, answer, read_at)  # the answer has run out
    asked = []

    def _broken():
        asked.append(1)
        raise RuntimeError("database away")

    monkeypatch.setattr(model_limit_call, "_open_session", _broken)

    refuse_outside_the_limit(_config(LLMProvider.OPENROUTER, IN), world.workspace)
    assert _refused(_config(LLMProvider.OPENROUTER, OUT), world.workspace) == (
        model_limit.outside_limit_sentence(OPENROUTER, OUT))
    assert len(asked) == 1  # the second call is inside the wait
    kept_until, kept, kept_read_at = model_limit_call._remembered[world.workspace]
    assert kept is answer and 0.0 < kept_until < expires  # kept for the short wait, not a full term
    assert kept_read_at == read_at  # a served answer is no newer than its read


def test_a_failed_read_never_serves_an_answer_older_than_the_bound(world, monkeypatch):
    """An answer read too long ago is not served through a fault: the call is refused, as with no answer."""
    refuse_outside_the_limit(_config(LLMProvider.OPENROUTER, OUT), world.workspace)  # off: read, remembered
    _expires, answer, read_at = model_limit_call._remembered[world.workspace]
    too_old = read_at - model_limit_call.STALE_SECONDS - 1.0
    model_limit_call._remembered[world.workspace] = (0.0, answer, too_old)

    def _broken():
        raise RuntimeError("database away")

    monkeypatch.setattr(model_limit_call, "_open_session", _broken)

    assert _refused(_config(LLMProvider.OPENROUTER, OUT), world.workspace) == CHECK_FAILED.format(model=OUT)


# ── its cache ───────────────────────────────────────────────────────────────


def test_a_second_call_reads_nothing(world):
    switch_on(world.db, world.workspace)

    refuse_outside_the_limit(_config(LLMProvider.OPENROUTER, IN), world.workspace)
    _refused(_config(LLMProvider.OPENROUTER, OUT), world.workspace)
    refuse_outside_the_limit(_config(LLMProvider.OPENROUTER, IN), world.workspace)

    assert len(world.opened) == 1


def test_each_workspace_has_its_own_answer(world):
    other = add_workspace(world.db, name="Other")
    add_row(world.db, other, world.off_list)
    switch_on(world.db, world.workspace)

    _refused(_config(LLMProvider.OPENROUTER, OUT), world.workspace)
    refuse_outside_the_limit(_config(LLMProvider.OPENROUTER, OUT), other)  # not limited: its own answer
    switch_on(world.db, other)
    model_limit_call.forget(other)
    refuse_outside_the_limit(_config(LLMProvider.OPENROUTER, OUT), other)  # on ITS list
    _refused(_config(LLMProvider.OPENROUTER, IN), other)

    assert len(world.opened) == 3


@pytest.mark.parametrize("change", [
    lambda client: client.put(SWITCH, json={"limited": False, "confirm": True}),
    lambda client: client.post(LIMIT, json={"models": [{"provider": OPENROUTER, "model_id": OUT}]}),
    lambda client: client.post(REMOVE, json={"models": [{"provider": OPENROUTER, "model_id": IN}],
                                             "confirm": True}),
])
def test_a_change_to_the_switch_or_the_list_clears_that_workspaces_answer(world, change):
    other = add_workspace(world.db, name="Other")
    switch_on(world.db, world.workspace)
    switch_on(world.db, other)
    _refused(_config(LLMProvider.OPENROUTER, OUT), world.workspace)
    _refused(_config(LLMProvider.OPENROUTER, OUT), other)

    answer = change(client_for(world.sessions, world.workspace))

    assert answer.status_code == 200, answer.text
    assert world.workspace not in model_limit_call._remembered
    assert other in model_limit_call._remembered


# ── through the manager ─────────────────────────────────────────────────────


@pytest.fixture
def no_client(monkeypatch):
    """No credit gate and no client: a call that gets past the checks raises ``_ClientBuilt``."""
    monkeypatch.setattr("services.credits.gate.before_platform_call", lambda **_kw: None)

    def _built(_config):
        raise _ClientBuilt()

    monkeypatch.setattr(LLMManager, "_create_provider", staticmethod(_built))


def test_a_call_inside_the_limit_reaches_the_client(world, no_client):
    switch_on(world.db, world.workspace)
    manager = LLMManager(config=_config(LLMProvider.OPENROUTER, IN), workspace_id=world.workspace, agent_id=1)

    with pytest.raises(_ClientBuilt):
        manager.generate_response_sync(MESSAGES)


def test_a_call_outside_the_limit_is_refused_before_a_client_is_built(world, no_client):
    """WAITS for the line in ``LLMManager._credit_gate`` (see the module docstring)."""
    switch_on(world.db, world.workspace)
    manager = LLMManager(config=_config(LLMProvider.OPENROUTER, OUT), workspace_id=world.workspace, agent_id=1)

    with pytest.raises(ModelOutsideLimit) as refused:
        manager.generate_response_sync(MESSAGES)

    assert str(refused.value) == model_limit.outside_limit_sentence(OPENROUTER, OUT)
