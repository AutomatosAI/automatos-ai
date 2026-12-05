"""Auto's thinking level on Bedrock's Converse API (PRD-293 US-206).

Converse asks a Claude model to think through ``additionalModelRequestFields``, with the same
fields as the Messages API (``reasoning_claude``): ``{"thinking": {"type": "adaptive"},
"output_config": {"effort": ...}}`` on Claude 4.6 and later, ``{"thinking": {"type": "enabled",
"budget_tokens": N}}`` on the models that take only a budget (AWS Bedrock's adaptive-thinking and
extended-thinking pages, "Using adaptive thinking with the Converse API"). ``temperature`` and
``topP`` are left out of ``inferenceConfig`` while thinking is on: thinking is not compatible with
them.

The answer's ``reasoningContent`` blocks are read and replayed by ``bedrock_converse`` (``answer``
keeps an answer that reasoned, all its blocks in order, as ``reasoning_blocks``;
``converse_messages`` sends them back as they came). ``BedrockProvider._converse`` sends each call
through ``converse_with_thinking``, which builds the request with or without the level
(``request_for(with_level)``: the budget its level enlarged, or the one saved before).

Bedrock refuses thinking content in a tool round with thinking off. So a config that carries a level
but whose call goes without one (a model that takes none, no room for a budget, a refusal remembered,
or the retry after a refusal) sends the request without the replayed reasoning. A config with no level
sends its request as it is.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from core.llm.reasoning_claude import thinking_fields
from core.llm.reasoning_request import effort_for, level_effort
from core.llm.reasoning_retry import asked_once_more

# What inferenceConfig leaves out while thinking is on.
_SAMPLING = frozenset({"temperature", "topP"})
_ROUTE = "bedrock"
_REASONING = "reasoningContent"

Send = Callable[..., Dict[str, Any]]
RequestFor = Callable[[bool], Dict[str, Any]]


def thinking_converse(request: Dict[str, Any], effort: str) -> Optional[Dict[str, Any]]:
    """``request`` asking the model to think at ``effort``; None when the model takes no setting or
    its ``maxTokens`` leaves no room for one."""
    inference = request.get("inferenceConfig") or {}
    fields = thinking_fields(request.get("modelId"), effort, int(inference.get("maxTokens") or 0))
    if fields is None:
        return None
    return {
        **request,
        "inferenceConfig": {key: value for key, value in inference.items() if key not in _SAMPLING},
        "additionalModelRequestFields": {**(request.get("additionalModelRequestFields") or {}), **fields},
    }


def _without_reasoning(turn: Dict[str, Any]) -> Dict[str, Any]:
    return {**turn, "content": [block for block in turn.get("content") or [] if _REASONING not in block]}


def without_reasoning(request: Dict[str, Any]) -> Dict[str, Any]:
    """``request`` with no ``reasoningContent`` in its turns; a turn left with nothing is left out."""
    turns: List[Dict[str, Any]] = [_without_reasoning(turn) for turn in request.get("messages") or []]
    return {**request, "messages": [turn for turn in turns if turn["content"]]}


def converse_with_thinking(send: Send, request_for: RequestFor, config: Any) -> Dict[str, Any]:
    """One Converse call (``send`` is the runtime client's ``converse``) at Auto's thinking level.
    With no level on ``config`` the request goes as it is; with a level that this call does not carry,
    it goes without the level and without the replayed reasoning."""
    effort = effort_for(config)
    if effort is None and level_effort(getattr(config, "reasoning_effort", None)) is None:
        return send(**request_for(False))

    def plain() -> Dict[str, Any]:
        return send(**without_reasoning(request_for(False)))

    asked = thinking_converse(request_for(True), effort) if effort else None
    if asked is None:
        return plain()
    return asked_once_more(lambda: send(**asked), plain, route=_ROUTE, model=str(asked.get("modelId")))


__all__ = ["converse_with_thinking", "thinking_converse", "without_reasoning"]
