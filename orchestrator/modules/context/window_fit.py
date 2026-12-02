"""A small window's prompt leaves room for the tools, the answer and the margin (PRD-285 §5.5 rule 3, B16).

Behind the size rules' gate only (``core.llm.request_fit.checks_the_fit``: a call on your own server
whose window is under 128,000). Every other small window keeps today's scaled budget (:func:`scaled_budget`).

On a window under the mode's 128K budget, ``ContextService._get_budget`` used to scale the 128K
reservations down (the answer to at least 512 tokens) and give the sections the rest. The tool
definitions, sent beside the prompt, were never counted, and the answer reserved was not the one
the call asks for. A 32K model then got a prompt that, with its tools and its answer, did not fit.

Now, on a small window, before the sections get their share:

- the answer reserved is the call's own output budget (the manager's ``_call_budget``, capped by the
  model's maximum: ``core.llm.model_size.call_output_budget``), when the caller passed its manager;
- the margin (``CONTEXT_FIT_MARGIN`` of the window), the tool definitions as the guard counts them
  (``count_tool_tokens``) and the prompt's own allowance (the joins between sections and the AI
  rule appended after allocation) are set aside in ``TokenBudget.reserved_for_fit``.

``TokenBudgetManager.allocate`` then drops the lower-priority sections until the rest fit. It never
drops a priority 1-2 section, so the guarantee is: sections + tools + answer + margin fit the window
whenever the priority 1-2 sections do. A window of 128K or more is budgeted exactly as before.
"""
from __future__ import annotations

import asyncio
from typing import Any, Optional

from core.context_guard import count_tokens, count_tool_tokens
from core.llm.fit_settings import fit_margin
from modules.context.ai_identity_rule import (
    AI_IDENTITY_RULE_HEADING,
    AI_IDENTITY_RULE_TEMPLATE,
    MAX_PRINCIPAL_NAME_CHARS,
)
from modules.context.budget import DEFAULT_BUDGETS, TokenBudget
from modules.context.modes import ContextMode, ModeConfig

# A token is at least one UTF-8 byte and a character at most four, so a name of N characters is
# at most 4N tokens whatever its script.
MAX_TOKENS_PER_CHAR = 4
# "\n\n" between two blocks, with whatever it merges with at a boundary.
JOIN_TOKENS = 2
# Today's floor for a scaled answer reservation, kept when the call's own budget is not known.
MIN_SCALED_RESPONSE = 512
# On a small window the conversation may reserve at most this share of what the answer, the margin and
# the tools leave; the optional sections (memory, skills) can use the rest.
CONVERSATION_SHARE_OF_LEFT = 0.5


def base_budget(mode: ContextMode) -> TokenBudget:
    """The mode's 128K-sized budget (``DEFAULT_BUDGETS``), or the generic one."""
    return DEFAULT_BUDGETS.get(mode) or TokenBudget(total=128_000, reserved_for_response=4_096,
                                                    reserved_for_messages=0)


def is_small_window(mode: ContextMode, config: ModeConfig, budget: TokenBudget) -> bool:
    """Was ``budget`` sized to a window smaller than the mode's 128K budget (not a mode's own cap)?"""
    return config.max_tokens is None and 0 < budget.total < base_budget(mode).total


def rule_allowance() -> int:
    """The most the AI rule (``with_rule_for_mode``, appended after allocation) can add: its words
    with the longest name it may carry, and the join before it."""
    words = f"{AI_IDENTITY_RULE_HEADING}\n{AI_IDENTITY_RULE_TEMPLATE.format(principal='')}"
    return count_tokens(words) + MAX_PRINCIPAL_NAME_CHARS * MAX_TOKENS_PER_CHAR + JOIN_TOKENS


def prompt_allowance(section_count: int) -> int:
    """What assembling ``section_count`` sections adds beyond their own tokens: joins and the rule."""
    return rule_allowance() + JOIN_TOKENS * (max(0, section_count) + 1)


async def tool_tokens_sent(tools: Any, db_session: Any, route: Any) -> int:
    """The tokens of the tool definitions the call sends, as the guard counts them: none for a model on
    your own server whose row says it cannot use tools (PRD-285 §5.7, ``core.llm.tool_use``). Counting
    a new tool set is CPU work, so it runs in a thread."""
    from core.llm.tool_use import tools_the_route_takes  # the LLM stack loads on first use

    sent = await tools_the_route_takes(tools, db_session, route)
    return await asyncio.to_thread(count_tool_tokens, sent)


def small_window_budget(base: TokenBudget, total: int, output_budget: Optional[int], set_aside: int) -> TokenBudget:
    """The budget for a window ``total`` smaller than ``base.total``, on your own server (PRD-285 §5.5).

    The answer is ``output_budget`` when known, else today's scaled reservation. The conversation
    keeps today's scaled share, never more than ``CONVERSATION_SHARE_OF_LEFT`` of what the answer and
    the set-asides leave, so the optional sections (memory, skills) keep the rest. The margin and
    ``set_aside`` (tool definitions and the prompt allowance) go in ``reserved_for_fit``.
    """
    scale = total / base.total
    if isinstance(output_budget, int) and not isinstance(output_budget, bool) and output_budget > 0:
        response = output_budget
    else:
        response = max(MIN_SCALED_RESPONSE, int(base.reserved_for_response * scale))
    fit = fit_margin(total) + max(0, int(set_aside))
    left = max(0, total - response - fit)
    messages = min(int(base.reserved_for_messages * scale), int(left * CONVERSATION_SHARE_OF_LEFT))
    return TokenBudget(total=total, reserved_for_response=response, reserved_for_messages=messages,
                       reserved_for_fit=fit)


def scaled_budget(base: TokenBudget, total: int) -> TokenBudget:
    """Today's budget for a window ``total`` smaller than ``base.total``: the 128K reservations scaled
    down (the answer to at least ``MIN_SCALED_RESPONSE``). Every small window outside the size rules'
    gate (``core.llm.request_fit.checks_the_fit``) is budgeted this way, as before PRD-285."""
    scale = total / base.total
    return TokenBudget(total=total,
                       reserved_for_response=max(MIN_SCALED_RESPONSE, int(base.reserved_for_response * scale)),
                       reserved_for_messages=int(base.reserved_for_messages * scale))


__all__ = [
    "CONVERSATION_SHARE_OF_LEFT", "JOIN_TOKENS", "MAX_TOKENS_PER_CHAR", "MIN_SCALED_RESPONSE", "base_budget",
    "is_small_window", "prompt_allowance", "rule_allowance", "scaled_budget", "small_window_budget",
    "tool_tokens_sent",
]
