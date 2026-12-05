"""Auto's thinking level as Claude's own thinking setting (PRD-293 US-206, D26).

One mapping for both routes to Claude: the Messages API (``reasoning_anthropic``) and Bedrock's
Converse API, which takes the same fields in ``additionalModelRequestFields``
(``reasoning_bedrock``). Two request shapes, by model, from Anthropic's thinking guide (the
per-model configuration table) and AWS Bedrock's adaptive-thinking page:

- Claude 4.6 and later (Opus 4.6, 4.7, 4.8, 5 and 5.5; Sonnet 4.6, 5 and 5.5; Haiku 5.5; Fable;
  Mythos) take adaptive thinking, ``{"type": "adaptive"}``, with the level as
  ``output_config.effort``. A fixed budget is refused there (400 from 4.7 on).
- Claude Opus 4, 4.1 and 4.5, Sonnet 4 and 4.5, Haiku 4.5 and Sonnet 3.7 take only a fixed budget,
  ``{"type": "enabled", "budget_tokens": N}``: at least 1,024, and below ``max_tokens`` (thinking
  counts toward it). Adaptive thinking is refused there.

Any other model, an older Claude included, gets nothing. ``max_tokens`` is never raised here: a
budget is taken from inside it, so a model the catalogue already treats as thinking keeps the one
allowance ``core.llm.output_budget.with_thinking`` gave it.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional

# Claude 4.6 and later, by API, Bedrock and inference-profile id ("claude-opus-4-6",
# "anthropic.claude-sonnet-5-5", "global.anthropic.claude-opus-5-5").
_ADAPTIVE = re.compile(r"claude-(?:(?:opus|sonnet)-4[.-][6-9]|(?:opus|sonnet|haiku)-[5-9]|fable|mythos)")
# The Claude models that take only a fixed budget. Read after _ADAPTIVE, so "opus-4" here is
# Opus 4, 4.1 or 4.5 ("claude-opus-4-1-20250805", "anthropic.claude-sonnet-4-5-20250929-v1:0").
_BUDGETED = re.compile(r"claude-(?:opus-4|sonnet-4|haiku-4[.-]5|3[.-]7-sonnet)")

# The thinking budget each level asks of a fixed-budget model, before the cap below.
THINKING_BUDGETS: Dict[str, int] = {"low": 1024, "medium": 4096, "high": 10240}
# The API's smallest budget: a request whose cap falls below it asks for no thinking.
MIN_THINKING_BUDGET = 1024
# What a fixed budget leaves of max_tokens for the answer itself.
ANSWER_ROOM_TOKENS = 1024


def thinking_mode(model: Optional[str]) -> Optional[str]:
    """``"adaptive"``, ``"budget"`` or None (``model`` takes no thinking setting from us)."""
    name = (model or "").strip().lower()
    if _ADAPTIVE.search(name):
        return "adaptive"
    if _BUDGETED.search(name):
        return "budget"
    return None


def thinking_budget(effort: str, max_tokens: int) -> Optional[int]:
    """The fixed budget for ``effort``, capped so the answer keeps ANSWER_ROOM_TOKENS of
    ``max_tokens``; None when that leaves less than the API's minimum."""
    budget = min(THINKING_BUDGETS[effort], max_tokens - ANSWER_ROOM_TOKENS)
    return budget if budget >= MIN_THINKING_BUDGET else None


def thinking_fields(model: Optional[str], effort: Optional[str], max_tokens: int) -> Optional[Dict[str, Any]]:
    """The request fields that ask ``model`` to think at ``effort`` (``low``, ``medium`` or
    ``high``): ``thinking``, and ``output_config`` on an adaptive model. None when the level is
    off, unknown, the model takes no setting, or ``max_tokens`` leaves no room for a budget."""
    if effort not in THINKING_BUDGETS:
        return None
    mode = thinking_mode(model)
    if mode == "adaptive":
        return {"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}}
    if mode != "budget":
        return None
    budget = thinking_budget(effort, max_tokens)
    return None if budget is None else {"thinking": {"type": "enabled", "budget_tokens": budget}}


__all__ = ["ANSWER_ROOM_TOKENS", "MIN_THINKING_BUDGET", "THINKING_BUDGETS", "thinking_budget",
           "thinking_fields", "thinking_mode"]
