"""The two settings that make a call fit its model's window (PRD-285 §5.5 rules 2 and 4).

- ``CONTEXT_FIT_MARGIN``: the share of a model's window kept free. The platform counts tokens with its
  own tokenizer (``core.context_guard``), and an open model counts the same text its own way, so a
  request the platform counts as just fitting may not fit the model.
- ``OWN_MODEL_MIN_INPUT_TOKENS``: the least room to read a model may leave: its window, less the most
  it may write, less the margin. Its default (``config.OWN_MODEL_MIN_INPUT_TOKENS_DEFAULT``, 24,000) is
  what ``tests/test_prd285_w1_what_a_turn_needs.py`` measured a turn needs before any conversation
  (1 Dec 2026: at most 19,976 tokens), plus about a fifth; that test fails if the measure passes it.

Both are read when used, and a value outside a sensible range is refused there with a sentence that
names the setting: a margin that eats the window, or a smallest size of nothing, would make every
other size rule meaningless. The start is refused too (:func:`verify_fit_settings`), so a bad value
is found at boot, not at the first call or the first seed.
"""
from __future__ import annotations

from typing import Any

from config import config

MIN_FIT_MARGIN = 0.0
MAX_FIT_MARGIN = 0.25  # a quarter of the window: beyond it the margin, not the prompt, fills the model


class FitSettingRefused(ValueError):
    """A size setting holds a value outside its range. The message names the setting and the range."""


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def fit_margin_share() -> float:
    """``CONTEXT_FIT_MARGIN``, checked: a share of the window from 0 to ``MAX_FIT_MARGIN``."""
    share = config.CONTEXT_FIT_MARGIN
    if not _number(share) or not MIN_FIT_MARGIN <= share <= MAX_FIT_MARGIN:
        raise FitSettingRefused(
            f"CONTEXT_FIT_MARGIN must be a share of the window from {MIN_FIT_MARGIN} to {MAX_FIT_MARGIN}; "
            f"it is {share!r}.")
    return float(share)


def fit_margin(context_window: int) -> int:
    """The tokens of ``context_window`` kept free (``CONTEXT_FIT_MARGIN`` of it, rounded down)."""
    return int(max(0, int(context_window or 0)) * fit_margin_share())


def min_input_tokens() -> int:
    """``OWN_MODEL_MIN_INPUT_TOKENS``, checked: a positive number of tokens."""
    tokens = config.OWN_MODEL_MIN_INPUT_TOKENS
    if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens <= 0:
        raise FitSettingRefused(f"OWN_MODEL_MIN_INPUT_TOKENS must be a positive number of tokens; it is {tokens!r}.")
    return tokens


def verify_fit_settings() -> None:
    """Refuse the start when either size setting is out of range (``main.lifespan``, before the seeds
    and before the server listens). Each is still checked where it is read."""
    fit_margin_share()
    min_input_tokens()


def room_to_read(context_window: int, max_output_tokens: int) -> int:
    """What a model leaves to read: its window, less the most it may write, less the margin."""
    return int(context_window) - int(max_output_tokens) - fit_margin(context_window)


__all__ = [
    "FitSettingRefused", "MAX_FIT_MARGIN", "MIN_FIT_MARGIN", "fit_margin", "fit_margin_share",
    "min_input_tokens", "room_to_read", "verify_fit_settings",
]
