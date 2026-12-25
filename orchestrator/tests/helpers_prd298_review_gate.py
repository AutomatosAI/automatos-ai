"""PRD-298: a Playbook with a review gate through the real step loop.

The same faked edges as ``tests/helpers_playbook_run.py`` (``patch_edges``): the
step's agent call answers from a script, one answer per call, and every call's
arguments are kept. On top of that the run keeps every board-card progress call
and every question staged for the owner (the card parks as it would).
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

from api import recipe_executor as rex
from core.models import Agent
from core.models.core import BoardTask, RecipeExecution, WorkflowTemplate
from core.models.workspaces import Workspace
from modules.tools.discovery import handlers_asks
from services import board_task_bridge
from tests.helpers_playbook_run import LOG, WS, _Pad, _Session, patch_edges

BUILD = "Write the change."
TEST = "Run the tests on the change."
REVIEW = "Review the change."
PUBLISH = "Publish the change."
EXECUTION_ID = "exec-298"
PLAYBOOK_ID = 298
TOKENS = 1_000


def said(output: str, tokens: int = TOKENS, **extra: Any) -> Dict[str, Any]:
    """A step the agent completed with ``output``."""
    return {"status": "success", "result": output, "execution": {"tokens_used": tokens, "tool_calls": []}, **extra}


def verdict(name: str, feedback: str = "", prose: str = "I reviewed the work.") -> str:
    """A reviewer's answer: its prose, then the verdict in a fenced JSON block."""
    return f"{prose}\n\n```json\n{json.dumps({'verdict': name, 'feedback': feedback})}\n```"


def step(order: int, prompt: str, **extra: Any) -> Dict[str, Any]:
    """An agent step of the test Playbook."""
    return {"step_id": f"s{order}", "order": order, "agent_id": 7, "prompt_template": prompt,
            "error_handling": "stop", "max_retries": 0, **extra}


def gate(send_back_to: int, max_loops: Optional[int] = None) -> Dict[str, Any]:
    """A ``review_gate`` (max_loops left out when None)."""
    return {"send_back_to": send_back_to, **({"max_loops": max_loops} if max_loops is not None else {})}


def build_then_review(max_loops: Optional[int] = 2) -> List[Dict[str, Any]]:
    """Build, then a review that sends the work back to the build."""
    return [step(1, BUILD), step(2, REVIEW, review_gate=gate(1, max_loops))]


def run_gated(monkeypatch, *, steps: List[Dict[str, Any]], outcomes: List[Dict[str, Any]],
              exec_config: Optional[Dict[str, Any]] = None, step_seconds: int = 5, pad: type = _Pad,
              on_call: Optional[Callable[[Dict[str, Any]], None]] = None) -> SimpleNamespace:
    """Run ``steps`` through the real loop; each agent call takes the next of
    ``outcomes``. Returns the execution, its card, every call's kwargs, every
    card progress ``(current, total)``, every question staged for the owner and
    every step log stored ``(order, run)``. ``on_call`` is called inside each agent
    call, ``pad`` is the scratchpad class."""
    clock, results, calls, progress, questions, logs = [1_000_000.0], iter(outcomes), [], [], [], []

    def _log(workspace_id, execution_id, order, log, run=1):
        logs.append((order, run))
        return LOG.format(order)

    async def _step(**kwargs):
        clock[0] += step_seconds
        calls.append(kwargs)
        if on_call is not None:
            on_call(kwargs)
        return next(results)

    async def _stage(db, workspace_id, **kwargs):
        questions.append(kwargs)
        kwargs["park"].status = "blocked"
        return {"success": True, "ask_id": 41, "parked": True}

    execution = SimpleNamespace(
        execution_id=EXECUTION_ID, recipe_id=PLAYBOOK_ID, workspace_id=WS, status="pending", current_step=0,
        step_results=None, error_message=None, completed_at=None, started_at=None, output_data=None,
        execution_metadata={},
    )
    card = SimpleNamespace(id=760, status="in_progress", result=None, error_message=None, review_feedback=None,
                           completed_at=None)
    session = _Session({
        WorkflowTemplate: [SimpleNamespace(id=PLAYBOOK_ID, name="Build and review", steps=steps,
                                           execution_config=exec_config or {}, inputs=None)],
        RecipeExecution: [execution],
        Workspace: [SimpleNamespace(deleted_at=None, paused_at=None, paused_reason=None)],
        Agent: [SimpleNamespace(id=7, name="BUILDER", configuration={}, status="active")],
        BoardTask: [card],
    })
    patch_edges(monkeypatch, session=session, step=_step, pad=pad, clock=clock)
    monkeypatch.setattr(board_task_bridge, "update_recipe_board_task_progress",
                        lambda db, execution_id, current, total: progress.append((current, total)))
    monkeypatch.setattr(handlers_asks, "stage_question", _stage)
    monkeypatch.setattr(rex, "_upload_step_log_to_s3", _log)
    asyncio.run(rex._execute_recipe_inner(EXECUTION_ID, PLAYBOOK_ID, WS, {}, None))
    return SimpleNamespace(execution=execution, card=card, calls=calls, progress=progress, questions=questions, logs=logs,
                           prompts=[call["clean_prompt"] for call in calls],
                           templates=[call["prompt_for_hints"] for call in calls])
