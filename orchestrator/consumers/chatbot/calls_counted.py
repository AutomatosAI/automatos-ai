"""PRD-300 (15 Dec 2026, a real turn): which tool calls count towards the chat's cap of calls to one tool in a reply.

The cap (``service._stream_tool_loop``, eight) counts by the tool's name, and every platform action goes through one
tool, ``platform_execute``. Auto's dashboard guide is read one part a call, five parts, so drafting a tile spent the cap
on reading: the owner asked for three things in one sentence, six of the nine calls were ``platform_read_dashboard``,
and the reply was cut short with one of the three not made.

A read of a dashboard or its guide is not counted. It changes nothing, and it stays bounded: the same call is never run
twice, the tracker holds each action to its own limit (``ToolExecutionTracker.TOOL_RETRY_LIMITS``), and the reply has
its own limits of steps and of cost. Every other call counts as before. Stdlib only.
"""
from __future__ import annotations

from typing import Any

DISPATCHER = "platform_execute"
NOT_COUNTED = frozenset({"platform_read_dashboard"})


def counts_to_cap(tool_name: str, args: Any) -> int:
    """1 when the call counts towards the cap of calls to ``tool_name`` in one reply, else 0 (module docstring)."""
    action = args.get("action") if tool_name == DISPATCHER and isinstance(args, dict) else tool_name
    return 0 if isinstance(action, str) and action in NOT_COUNTED else 1


__all__ = ["counts_to_cap"]
