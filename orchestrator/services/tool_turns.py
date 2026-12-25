"""One turn of a tool loop, read and replayed: the calls a model response made, the model's turn as the
next request carries it, and a tool's answer as the model reads it. The check-in loop
(``services.proactive.loop``) and the orchestrator heartbeat (``services.orchestrator_heartbeat_tools``)
both read their turns here."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

# A tool's answer as the model reads it, cut to this many characters.
TOOL_RESULT_CHARS = 2000
NO_ARGUMENTS = "{}"
BAD_ARGUMENTS = "The arguments were not valid JSON. Nothing ran."


@dataclass(frozen=True)
class ToolCall:
    """A call the model made; ``arguments`` is None when they were not a JSON object."""

    id: str
    name: str
    raw_arguments: Any
    arguments: Optional[Dict[str, Any]]


def _field(item: Any, name: str, default: Any) -> Any:
    return item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)


def _parsed(raw: Any) -> Optional[Dict[str, Any]]:
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw) if isinstance(raw, str) and raw.strip() else {}
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def calls_of(response: Any) -> Tuple[ToolCall, ...]:
    """The tool calls a model response made, each with its arguments parsed (None: not JSON)."""
    calls = []
    for item in getattr(response, "tool_calls", None) or []:
        function = _field(item, "function", {}) or {}
        raw = _field(function, "arguments", NO_ARGUMENTS)
        calls.append(ToolCall(id=str(_field(item, "id", "") or ""), name=str(_field(function, "name", "") or ""),
                              raw_arguments=raw, arguments=_parsed(raw)))
    return tuple(calls)


def _arguments_text(call: ToolCall) -> str:
    """The arguments as the next call replays them: as sent when they parsed, else ``{}``,
    which every provider parses."""
    if call.arguments is None:
        return NO_ARGUMENTS
    sent = call.raw_arguments
    return sent if isinstance(sent, str) and sent.strip() else json.dumps(call.arguments, default=str)


def assistant_message(response: Any, calls: Tuple[ToolCall, ...]) -> Dict[str, Any]:
    """The model's turn as the next call reads it: its words and each call it made."""
    made = [{"id": call.id, "type": "function", "function": {"name": call.name, "arguments": _arguments_text(call)}}
            for call in calls]
    return {"role": "assistant", "content": getattr(response, "content", "") or None, "tool_calls": made}


def shown(result: Any) -> str:
    """A tool's answer as the model reads it."""
    return json.dumps(result, default=str)[:TOOL_RESULT_CHARS]


__all__ = ["BAD_ARGUMENTS", "TOOL_RESULT_CHARS", "ToolCall", "assistant_message", "calls_of", "shown"]
