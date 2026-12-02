"""PRD-285 US-104 (§5.5 rule 2): the context guard compacts before the request and its answer pass the window.

``ContextGuard.check_and_compact`` compacted at a share of the window (0.80 for a 32K model), whatever
the call asked the model to write. On a 32,767-token model with an 8,000-token answer, a request at
that share plus the answer is 34,213 tokens: the server refuses it. The threshold is now

    min(the tier's threshold, window - the call's output budget - CONTEXT_FIT_MARGIN x window)

with the output budget the manager's own (``_call_budget``, capped by the row's ``max_output_tokens``).
A large model, or a call whose numbers already fit, keeps today's threshold; no manager keeps it too.
Only your own server under 128,000 is lowered (``request_fit.checks_the_fit``): your own server at
128,000 or more, and every other provider at any window, keep the tier's threshold whatever the
output budget.

The window comes from the row for the server that receives the call: an in-memory SQLite database
holds the install's row (``helpers_prd285_w1_own_server``).
"""
from __future__ import annotations

import asyncio

import pytest

from config import config
from core import context_guard as cg
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.manager import LLMManager
from core.llm.providers import NO_KEY_PLACEHOLDER
from tests.helpers_prd285_w1_own_server import (
    add_install_model,
    add_priced_model,
    keys_read_as_stored,
    sqlite_sessions,
)

MODEL = "qwen3-32b"
SMALL = 32_767
MARGIN = int(SMALL * 0.05)  # 1,638 at the default CONTEXT_FIT_MARGIN


@pytest.fixture
def db(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "CONTEXT_FIT_MARGIN", 0.05)
    keys_read_as_stored(monkeypatch)
    monkeypatch.setattr(cg, "_context_windows", type(cg._context_windows)())
    session = sqlite_sessions()()
    yield session
    session.close()


def _manager(max_tokens: int, ceiling=None, provider=LLMProvider.OWN_SERVER, model=MODEL) -> LLMManager:
    return LLMManager(config=LLMConfig(provider=provider, model=model, api_key=NO_KEY_PLACEHOLDER,
                                       max_tokens=max_tokens, output_ceiling=ceiling))


def _tier(window: int) -> int:
    share, _turns = cg._thresholds_for_model(window)
    return int(window * share)


# ── a small window: threshold + output fit ─────────────────────────────────


@pytest.mark.parametrize("budget, ceiling, expected_output", [
    (8_000, None, 8_000),    # an agent run's default budget (F196), no ceiling known
    (1_024, None, 1_024),    # a small budget: the tier's threshold already fits
    (8_000, 4_096, 4_096),   # the row's max_output_tokens caps the budget
])
def test_a_32767_rows_threshold_plus_its_output_fits_the_window(db, budget, ceiling, expected_output):
    add_install_model(db, MODEL, window=SMALL)
    manager = _manager(budget, ceiling)

    window, threshold, _turns = cg._guard_sizes(MODEL, db, manager)

    assert window == SMALL
    assert threshold + expected_output + MARGIN <= SMALL, (threshold, expected_output, MARGIN)
    assert threshold == min(_tier(SMALL), SMALL - expected_output - MARGIN)


def test_the_default_budget_lowers_the_threshold_below_the_tiers(db):
    add_install_model(db, MODEL, window=SMALL)
    _window, threshold, _turns = cg._guard_sizes(MODEL, db, _manager(8_000))
    assert threshold == SMALL - 8_000 - MARGIN == 23_129
    assert threshold < _tier(SMALL) == 26_213  # today's: 26,213 + 8,000 = 34,213 tokens, over the window


def test_the_guard_compacts_a_request_that_fits_the_tier_but_not_with_its_answer(db, monkeypatch):
    add_install_model(db, MODEL, window=SMALL)
    messages = _conversation_between(SMALL - 8_000 - MARGIN, _tier(SMALL))

    async def _summary(_self, _text, _manager):
        return "earlier turns, summarised"

    monkeypatch.setattr(cg.ContextGuard, "_summarize", _summary)
    compacted, was_compacted, _tools = asyncio.run(cg.ContextGuard().check_and_compact(
        messages=messages, model_name=MODEL, llm_manager=_manager(8_000), db_session=db))

    assert was_compacted
    assert cg.count_message_tokens(compacted) < cg.count_message_tokens(messages)


def test_with_no_manager_the_threshold_is_todays(db):
    add_install_model(db, MODEL, window=SMALL)
    assert cg._guard_sizes(MODEL, db, None)[1] == _tier(128_000)  # by name: never an own_server row
    assert cg._guard_sizes("", db, None)[1] == _tier(128_000)


def test_an_out_of_range_margin_is_refused_when_read(db, monkeypatch):
    from core.llm.fit_settings import FitSettingRefused

    add_install_model(db, MODEL, window=SMALL)
    monkeypatch.setattr(config, "CONTEXT_FIT_MARGIN", 0.9)
    with pytest.raises(FitSettingRefused, match="CONTEXT_FIT_MARGIN"):
        cg._guard_sizes(MODEL, db, _manager(8_000))


# ── large windows: today's threshold ───────────────────────────────────────


@pytest.mark.parametrize("window", [128_000, 200_000])
@pytest.mark.parametrize("budget, ceiling", [(8_000, None), (8_000, 4_096), (4_096, None)])
def test_a_large_window_with_a_default_budget_keeps_todays_threshold(db, window, budget, ceiling):
    add_install_model(db, MODEL, window=window)
    found, threshold, _turns = cg._guard_sizes(MODEL, db, _manager(budget, ceiling))
    assert found == window
    assert threshold == _tier(window)  # 108,800 and 180,000, as before


def _another_providers_row(db, window: int) -> None:
    row = add_priced_model(db, MODEL, provider="openrouter")
    row.context_window = window
    db.commit()


@pytest.mark.parametrize("provider", [LLMProvider.OWN_SERVER, LLMProvider.OPENROUTER])
@pytest.mark.parametrize("window", [128_000, 200_000])
@pytest.mark.parametrize("budget", [16_000, 32_000, 64_000])
def test_a_large_window_keeps_the_tiers_threshold_whatever_the_output_budget(db, provider, window, budget):
    if provider == LLMProvider.OWN_SERVER:
        add_install_model(db, MODEL, window=window)
    else:
        _another_providers_row(db, window)
    found, threshold, _turns = cg._guard_sizes(MODEL, db, _manager(budget, provider=provider))
    assert found == window
    assert threshold == _tier(window)  # at 200,000 with 64,000, the lowered one would be 126,000


@pytest.mark.parametrize("window", [32_767, 8_192])
@pytest.mark.parametrize("budget", [4_096, 8_000])
def test_another_providers_small_window_keeps_the_tiers_threshold(db, window, budget):
    _another_providers_row(db, window)
    found, threshold, _turns = cg._guard_sizes(MODEL, db, _manager(budget, provider=LLMProvider.OPENROUTER))
    assert (found, threshold) == (window, _tier(window))


def _conversation_between(low: int, high: int) -> list:
    """Alternating turns whose counted tokens lie strictly above ``low`` and at most ``high``."""
    target = (low + high) // 2
    words = 2_000
    for _ in range(8):
        messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": "hello " * words} for i in range(10)]
        total = cg.count_message_tokens(messages)
        if low < total <= high:
            return messages
        words = max(1, int(words * target / total))
    raise AssertionError(f"could not build a conversation between {low} and {high} tokens (last {total})")
