"""The context guard for a run, and the runs it stops (PRD-201 S5, PRD-285 §5.5 and D-5).

``AgentFactory.execute_with_prompt`` guards a run's messages and tools once, before its first model
call, as the chat does. On a window under 128,000 the guard also measures the request
(``core.llm.request_fit``):

- tools that do not fit beside the task are left out. A run without its tools gives an answer that
  looks finished and is wrong, so the run is stopped before it starts (D-5): its result is an error
  whose text is ``request_fit.run_stopped_sentence``, with how many tokens the tools take and how many
  the model reads. A board run's ticket closes ``failed`` with that sentence
  (``api.board_tasks.finalize_board_task_run``);
- a request that does not fit even without its tools is stopped the same way, with the guard's own
  sentence (``request_fit.cannot_fit_sentence``);
- a model on your own server that cannot use tools is sent none, as its row says, and the run goes on.

A guard that fails for any other reason never fails the run (as before): it is logged and the run
goes on with its messages and tools unchanged.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class GuardedRun:
    """A run's messages and tools after the guard; ``stopped`` is why it must not start (None: it may)."""

    messages: List[Dict[str, Any]]
    tools: List[Dict[str, Any]]
    stopped: Optional[str] = None


def stopped_result(agent_runtime: Any, sentence: str) -> Dict[str, Any]:
    """The error result of a run stopped before its first model call."""
    return {
        "status": "error",
        "error": sentence,
        "agent": {
            "id": agent_runtime.agent_id,
            "name": agent_runtime.metadata.name,
            "type": agent_runtime.metadata.agent_type,
        },
    }


def _model_of(agent_runtime: Any) -> str:
    return getattr(getattr(agent_runtime.llm_manager, "config", None), "model", None) or ""


def _after_the_guard(guard: Any, guarded: tuple, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]],
                     log: logging.Logger, agent_id: Any) -> GuardedRun:
    from core.llm.request_fit import run_stopped_sentence

    compacted, was_compacted, guarded_tools = guarded
    record = guard.last_fit
    if record is not None and record.tools_left_out:
        log.warning("[PRD-285] Run for agent %s stopped: tools of %d tokens do not fit %s's %d-token window",
                    agent_id, record.tool_tokens, record.model, record.context_window)
        return GuardedRun(messages, tools, run_stopped_sentence(record))
    if was_compacted:
        log.info("[PRD-201 S5] ContextGuard compacted headless context for agent %s", agent_id)
    kept = tools
    if guarded_tools is None and tools:
        kept = []
        log.warning("[PRD-201 S5] ContextGuard sent no tools for agent %s (over budget, or the model "
                    "cannot use tools)", agent_id)
    return GuardedRun(compacted if was_compacted else messages, kept)


async def guard_the_run(agent_runtime: Any, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]],
                        db_session: Any, log: logging.Logger) -> GuardedRun:
    """Guard a run before its first model call: compacted messages, the tools it sends, or why it stops."""
    from core.context_guard import ContextGuard
    from core.llm.request_fit import RequestDoesNotFit

    guard = ContextGuard()
    agent_id = agent_runtime.agent_id
    try:
        guarded = await guard.check_and_compact(
            messages=messages, model_name=_model_of(agent_runtime), llm_manager=agent_runtime.llm_manager,
            workspace_id=str(agent_runtime.workspace_id), agent_id=agent_id, db_session=db_session, tools=tools,
        )
    except RequestDoesNotFit as refused:
        log.warning("[PRD-285] Run for agent %s stopped: the request does not fit its model", agent_id)
        return GuardedRun(messages, tools, str(refused))
    except Exception:
        log.exception("[PRD-201 S5] ContextGuard skipped for agent %s; the run goes on unguarded", agent_id)
        return GuardedRun(messages, tools)
    return _after_the_guard(guard, guarded, messages, tools, log, agent_id)


__all__ = ["GuardedRun", "guard_the_run", "stopped_result"]
