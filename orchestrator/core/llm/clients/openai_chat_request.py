"""
OpenAI-shaped Chat Completions requests (#873)
==============================================

#873: the Azure client sent ``max_tokens`` and ``temperature`` on every call.
Reasoning-model deployments (the o-series, GPT-5) take ``max_completion_tokens``
and refuse a custom temperature, so they answered with a 400. The direct OpenAI
client sent the same two parameters to o3 and gpt-5 and had the same fault.

Both clients now build the request here. ``sampling`` says whether temperature,
top_p and the penalties go out; ``completion_tokens`` says which name the output
budget travels under. Which models refuse sampling parameters is one rule,
``accepts_sampling_params`` in ``base.py``. PRD-256 US-008: the OpenRouter /
NVIDIA / DeepSeek adapter builds its request here too, so a Claude 4.6+ id on
OpenRouter goes out without them as it does on the Anthropic route.
"""
from typing import Any, Dict, List, Mapping, Optional

from core.llm.prompt_cache import strip_cache_hints
from core.llm.reasoning_openrouter import with_details, without_details
from core.llm.reasoning_request import (asks_reasoning_model, asks_thinking, merged, replays_reasoning,
                                        request_fragment, without_reasoning)

from .base import request_max_tokens, takes_one_sampling_param

SAMPLING_PARAMS = ("temperature", "top_p", "frequency_penalty", "presence_penalty")
COMPLETION_TOKENS = "max_completion_tokens"
LEGACY_MAX_TOKENS = "max_tokens"


def _sampling_kwargs(config: Any) -> Dict[str, Any]:
    """The config's sampling settings; temperature always, the rest when set (a
    Claude id never gets top_p beside temperature: ``takes_one_sampling_param``)."""
    one_only = takes_one_sampling_param(getattr(config, "model", None))
    values = {
        "temperature": config.temperature,
        "top_p": None if one_only else getattr(config, "top_p", None),
        "frequency_penalty": getattr(config, "frequency_penalty", None),
        "presence_penalty": getattr(config, "presence_penalty", None),
    }
    return {k: v for k, v in values.items() if k == "temperature" or v is not None}


def chat_kwargs(
    config: Any,
    messages: List[Dict[str, Any]],
    *,
    sampling: bool,
    completion_tokens: bool,
) -> Dict[str, Any]:
    """Keyword arguments for ``client.chat.completions.create`` (tools excluded).

    The output budget is this call's (``request_max_tokens``), sent as
    ``max_completion_tokens`` when ``completion_tokens`` is true, else as the
    older ``max_tokens``. Sampling parameters go out only when ``sampling`` is
    true. ``stop`` goes out whenever the config sets it.

    PRD-293 US-204: the thinking level goes out as the route asks for it
    (``reasoning_request.request_fragment``), with the budget its level enlarged;
    OpenAI and Azure then send a reasoning model's request: no sampling, the budget
    as ``max_completion_tokens``. On OpenRouter a request with the level sends each
    assistant message's ``reasoning_details`` back (``reasoning_openrouter``); every
    other request sends no message's ``reasoning_blocks``.

    No request carries the assembler's ``cache_prefix`` hint (``prompt_cache``): a
    server that checks its input refuses a message with a key it does not know.
    """
    messages = strip_cache_hints(messages)
    fragment = request_fragment(config)
    reasoning_model = asks_reasoning_model(config, fragment)
    sent = with_details(messages) if replays_reasoning(config, fragment) else without_details(messages)
    token_key = COMPLETION_TOKENS if completion_tokens or reasoning_model else LEGACY_MAX_TOKENS
    kwargs: Dict[str, Any] = {
        "model": config.model,
        "messages": sent,
        token_key: request_max_tokens(config, with_level=asks_thinking(fragment)),
    }
    if sampling and not reasoning_model:
        kwargs.update(_sampling_kwargs(config))
    stop = getattr(config, "stop", None)
    if stop is not None:
        kwargs["stop"] = stop
    return merged(kwargs, fragment)


def level_off_kwargs(
    kwargs: Mapping[str, Any],
    config: Any,
    *,
    sampling: bool,
    completion_tokens: bool,
) -> Dict[str, Any]:
    """``kwargs`` (a request ``chat_kwargs`` built with the thinking level, and what
    the client added: tools, stream) as ``chat_kwargs`` would have built it with the
    level off: no reasoning parameter, the budget saved before the level enlarged it
    under the name the route takes without the level, the sampling parameters when
    the route sends them, and no replayed reasoning in the messages."""
    out = {key: value for key, value in without_reasoning(kwargs).items()
           if key not in (COMPLETION_TOKENS, LEGACY_MAX_TOKENS)}
    out[COMPLETION_TOKENS if completion_tokens else LEGACY_MAX_TOKENS] = request_max_tokens(config)
    if sampling:
        out.update(_sampling_kwargs(config))
    if "messages" in out:
        out["messages"] = without_details(out["messages"])
    return out


def tool_calls_from(message: Any) -> Optional[List[Dict[str, Any]]]:
    """The message's tool calls as plain dicts, or None when it made none."""
    calls = getattr(message, "tool_calls", None)
    if not calls:
        return None
    return [
        {
            "id": tc.id,
            "type": tc.type,
            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
        }
        for tc in calls
    ]
