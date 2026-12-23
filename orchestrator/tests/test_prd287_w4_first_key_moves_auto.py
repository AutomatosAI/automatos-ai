"""PRD-287 US-402 (§4.6, R13, R14, R16, D8): a first key gets Auto running.

- A key that passes, while Auto's model cannot be called, moves Auto to that provider's suggested model, and
  marks the row as the workspace's own choice (it no longer follows the install's default), even when the
  suggested model is the install's default pair.
- An Auto that can run is never moved: on its own provider, or through the OpenRouter fallback (R6).
- The move obeys every rule Auto's save obeys: a suggested model Auto's seat policy bars, one outside the
  owner's limit, one without tool calling, and a provider with no suggested model each move nothing, and the
  answer says Auto still needs a model, with the reason.
- The Save's answer and the Test's answer carry the same ``auto_move`` (R16). A failure inside the move never
  undoes the key: the key is saved and the answer says Auto did not move.
- Where the install keeps keys to itself (D14) nothing runs.

In-memory SQLite over the real tables and the real callable rule (``helpers_prd287_w4_moves``).
"""
from __future__ import annotations

import pytest

from config import config
from core.llm.auto_model_sync import (
    SOURCE_KEY,
    WORKSPACE_CHOICE_SOURCE,
    inheriting_model_config,
    is_inheriting,
)
from core.llm.no_key import provider_label
from core.models.core import UserApiKey
from services import auto_model_move as auto_move
from services import key_follow_up, model_limit
from services.model_choice import NOTE_MESSAGES, NOTE_NO_TOOL_CALLING
from tests.helpers_prd287_w3_read import add_model, add_workspace, auto_lists, install_key, own_key
from tests.helpers_prd287_w4_limit import switch_on
from tests.helpers_prd287_w4_moves import (
    ANTHROPIC,
    GPT,
    KEY,
    KEYS,
    OPENAI,
    OPENROUTER,
    OTHER,
    SUGGESTED,
    add_auto,
    client_for,
    key_check_passes,
    key_rows,
    model_config_of,
    moves_world,
    route_of,
)


DEEPSEEK = "deepseek"
GROK = "grok"


@pytest.fixture
def world(monkeypatch):
    built = moves_world(monkeypatch)
    yield built
    built.db.close()


def _key_passed(world, provider=ANTHROPIC):
    """The workspace's key for ``provider`` saved and passed (its row, its switch on), then the move."""
    own_key(world.db, world.workspace, provider)
    return auto_move.move_auto_after_key(world.db, world.workspace, provider)


# ── Auto moves only when it cannot run ──────────────────────────────────────


def test_an_auto_that_cannot_run_moves_to_the_providers_suggested_model(world):
    auto = add_auto(world.db, world.workspace, OPENAI, GPT)  # no OpenAI key, no OpenRouter: it cannot run

    moved = _key_passed(world)

    assert (moved.moved, moved.code, moved.provider, moved.model_id) == (True, auto_move.CODE_MOVED, ANTHROPIC,
                                                                         SUGGESTED)
    assert moved.reason is None
    assert route_of(world.db, auto.id) == (ANTHROPIC, SUGGESTED)


def test_the_moved_row_is_the_workspaces_choice_even_on_the_installs_default_pair(world, monkeypatch):
    inheriting = inheriting_model_config({"provider": OPENAI, "model_id": GPT, "temperature": 0.4})
    auto = add_auto(world.db, world.workspace, OPENAI, GPT, model_config=inheriting)
    assert is_inheriting(model_config_of(world.db, auto.id))
    # The install's default is now the suggested pair: an ordinary Settings save of it would follow it.
    monkeypatch.setattr("core.llm.new_agent_model.default_route", lambda: (ANTHROPIC, SUGGESTED))

    assert _key_passed(world).moved is True

    stored = model_config_of(world.db, auto.id)
    assert stored[SOURCE_KEY] == WORKSPACE_CHOICE_SOURCE and not is_inheriting(stored)
    assert (stored["provider"], stored["model_id"], stored["temperature"]) == (ANTHROPIC, SUGGESTED, 0.4)


def test_an_auto_that_can_run_on_its_own_provider_is_never_moved(world):
    auto = add_auto(world.db, world.workspace, ANTHROPIC, OTHER)

    answer = _key_passed(world)

    assert (answer.moved, answer.code, answer.provider, answer.model_id) == (False, auto_move.CODE_CAN_RUN,
                                                                             ANTHROPIC, OTHER)
    assert route_of(world.db, auto.id) == (ANTHROPIC, OTHER)


def test_an_auto_the_openrouter_fallback_serves_can_run_and_is_not_moved(world, monkeypatch):
    install_key(monkeypatch, OPENROUTER)  # OpenAI has no key; OpenRouter serves openai/gpt-x (R6)
    auto = add_auto(world.db, world.workspace, OPENAI, GPT)

    answer = _key_passed(world)

    assert (answer.moved, answer.code) == (False, auto_move.CODE_CAN_RUN)
    assert route_of(world.db, auto.id) == (OPENAI, GPT)


# ── the move obeys every rule a save obeys (R14) ────────────────────────────


def _still_needs(answer, reason_part):
    assert answer.moved is False and answer.code == auto_move.CODE_REFUSED
    assert (answer.provider, answer.model_id) == (ANTHROPIC, SUGGESTED)
    assert answer.reason.startswith("Auto still needs a model: ") and reason_part in answer.reason


def test_a_suggested_model_autos_seat_policy_bars_moves_nothing_and_says_so(world, monkeypatch):
    auto_lists(monkeypatch, quarantine=[SUGGESTED])
    auto = add_auto(world.db, world.workspace, OPENAI, GPT)

    _still_needs(_key_passed(world), "orchestrator")

    assert route_of(world.db, auto.id) == (OPENAI, GPT)


def test_a_suggested_model_outside_the_owners_limit_moves_nothing_and_says_so(world):
    auto = add_auto(world.db, world.workspace, OPENAI, GPT)
    switch_on(world.db, world.workspace)  # the list is empty: the suggested model is not on it

    _still_needs(_key_passed(world), model_limit.outside_limit_sentence(ANTHROPIC, SUGGESTED))

    assert route_of(world.db, auto.id) == (OPENAI, GPT)


def test_a_suggested_model_without_tool_calling_moves_nothing_and_says_so(world):
    world.suggested.supports_functions = False
    world.db.commit()
    auto = add_auto(world.db, world.workspace, OPENAI, GPT)

    _still_needs(_key_passed(world), NOTE_MESSAGES[NOTE_NO_TOOL_CALLING])

    assert route_of(world.db, auto.id) == (OPENAI, GPT)


def test_a_provider_with_no_suggested_model_moves_nothing_and_says_so(world):
    add_model(world.db, DEEPSEEK, "deepseek-x")
    auto = add_auto(world.db, world.workspace, DEEPSEEK, "deepseek-x")  # no DeepSeek key: it cannot run

    answer = _key_passed(world, provider=GROK)  # the catalogue holds no suggested model for Grok

    assert (answer.moved, answer.code) == (False, auto_move.CODE_NO_SUGGESTED)
    assert answer.reason == auto_move.STILL_NEEDS.format(
        reason=auto_move.NO_SUGGESTED.format(provider=provider_label(GROK)))
    assert route_of(world.db, auto.id) == (DEEPSEEK, "deepseek-x")


# ── the same answer wherever a key is saved; a failed move never undoes the key ─


def test_the_saves_answer_carries_the_move(world, monkeypatch):
    key_check_passes(monkeypatch)
    auto = add_auto(world.db, world.workspace, OPENAI, GPT)

    answer = client_for(world.sessions, world.workspace).post(KEYS, json={"provider": ANTHROPIC, "api_key": KEY})

    assert answer.status_code == 201, answer.text
    assert answer.json()["auto_move"] == {"moved": True, "code": "moved", "provider": ANTHROPIC,
                                          "model_id": SUGGESTED, "reason": None}
    assert answer.json()["agents_to_move"]["agents"] == []
    assert route_of(world.db, auto.id) == (ANTHROPIC, SUGGESTED)


def test_a_test_that_passes_carries_the_same_move(world, monkeypatch):
    key_check_passes(monkeypatch)
    auto = add_auto(world.db, world.workspace, OPENAI, GPT)
    own_key(world.db, world.workspace, ANTHROPIC, active=False, check_status="not_checked")
    key_id = world.db.query(UserApiKey.id).filter(UserApiKey.workspace_id == world.workspace).scalar()

    answer = client_for(world.sessions, world.workspace).post(f"{KEYS}/{key_id}/test")

    assert answer.status_code == 200, answer.text
    assert answer.json()["valid"] is True
    assert answer.json()["auto_move"]["code"] == "moved"
    assert route_of(world.db, auto.id) == (ANTHROPIC, SUGGESTED)


def test_a_failed_move_leaves_the_key_saved_and_says_auto_did_not_move(world, monkeypatch):
    key_check_passes(monkeypatch)
    auto = add_auto(world.db, world.workspace, OPENAI, GPT)

    def _breaks(*_args):
        raise RuntimeError("the move broke")

    monkeypatch.setattr(auto_move, "_move", _breaks)

    answer = client_for(world.sessions, world.workspace).post(KEYS, json={"provider": ANTHROPIC, "api_key": KEY})

    assert answer.status_code == 201, answer.text
    assert answer.json()["auto_move"] == {"moved": False, "code": "failed", "provider": None, "model_id": None,
                                          "reason": auto_move.FAILED}
    assert key_rows(world.db, world.workspace) == [(ANTHROPIC, True, "works")]
    assert route_of(world.db, auto.id) == (OPENAI, GPT)


def test_where_the_install_keeps_keys_to_itself_nothing_runs(world, monkeypatch):
    add_auto(world.db, world.workspace, OPENAI, GPT)
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", False)

    assert key_follow_up.after_a_passing_key(world.db, world.workspace, ANTHROPIC) is None


def test_another_workspaces_auto_is_never_moved(world):
    other = add_workspace(world.db, name="Other")
    theirs = add_auto(world.db, other, OPENAI, GPT)

    assert _key_passed(world).code == auto_move.CODE_NO_AUTO  # this workspace has no Auto of its own

    assert route_of(world.db, theirs.id) == (OPENAI, GPT)
