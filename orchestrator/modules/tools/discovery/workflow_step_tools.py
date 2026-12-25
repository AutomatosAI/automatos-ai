"""PRD-320 4.1: an agent that takes a step of a workflow can read, and write a few things inside the workspace. It cannot
change anything outside, because a run changes things outside only through a check, after the approval that covers it.

The Missions tick runs a workflow's agent steps inside ``a_step_of``. While that is on, ``UnifiedToolExecutor.execute_tool``
runs a tool only when it is known to be one of these, and refuses everything else before anything routes it:

* a platform action that only reads, inside the platform (``reads_the_workspace``), and needs no admin;
* one of ``WRITES``: a document, a report, a file or a memory of the workspace. Nothing on it sends, publishes, runs code, or
  starts another agent's work, and each new one has to be added here;
* one of the searches in ``SEARCHES``;
* an action of a connected app that only reads, by the rule dashboards use (``composio_reads.read_level``).

A shell, HTTP and SSH are on none of them. Nor is the web, whose address would carry out what the agent has read."""
from __future__ import annotations

import copy
import functools
import inspect
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Iterator, List, Optional

from modules.tools.discovery.check_in_lane import CHAT_ONLY_ACTIONS, PLATFORM_DISPATCHER, needs_an_admin, reads_the_workspace
from modules.tools.discovery.later_run_tools import READS_NARROWED_TO_THE_ROOM

logger = logging.getLogger(__name__)

WRITES = frozenset({
    "platform_upload_document", "platform_generate_document", "platform_submit_report", "platform_store_memory",
    "workspace_write_file",
})
SEARCHES = READS_NARROWED_TO_THE_ROOM | {"search_knowledge"}
SANDBOX_STEP_TOOLS = frozenset({"sandbox_exec", "sandbox_read_artifacts"})
_ALL_SANDBOX_TOOLS = frozenset({
    "sandbox_create",
    "sandbox_list",
    "sandbox_sync_repo",
    "sandbox_exec",
    "sandbox_read_artifacts",
    "sandbox_destroy",
})
COMPOSIO_DISPATCHER = "composio_execute"
REFUSAL = ("An agent in a workflow can read, and write documents, reports, files and memories in this workspace. It cannot use "
           "{tool}. If the workflow needs this done, say so in your answer.")


@dataclass(frozen=True)
class WorkflowStepSandboxContext:
    """Engine-owned sandbox session bound to one workflow agent step (PRD-321 §4.6)."""

    session_id: str
    workflow_run_id: str
    step_id: str
    app_id: str
    branch: str
    allow_write: bool = False
    agent_id: Optional[int] = None


_in_a_step: ContextVar[bool] = ContextVar("workflow_agent_step", default=False)
_workflow_sandbox: ContextVar[Optional[WorkflowStepSandboxContext]] = ContextVar(
    "workflow_step_sandbox", default=None,
)

ExecuteTool = Callable[..., Awaitable[Dict[str, Any]]]


@contextmanager
def a_step_of(
    is_workflow: bool,
    *,
    sandbox: Optional[WorkflowStepSandboxContext] = None,
) -> Iterator[None]:
    """What runs inside is an agent's step of a workflow, when ``is_workflow``."""
    step_token = _in_a_step.set(is_workflow)
    sbx_token = _workflow_sandbox.set(sandbox if is_workflow else None)
    try:
        yield
    finally:
        _workflow_sandbox.reset(sbx_token)
        _in_a_step.reset(step_token)


@contextmanager
def a_sandbox_step(ctx: Optional[WorkflowStepSandboxContext]) -> Iterator[None]:
    """Bind an engine-owned ``WorkflowStepSandboxContext`` for the current workflow step."""
    token = _workflow_sandbox.set(ctx)
    try:
        yield
    finally:
        _workflow_sandbox.reset(token)


def in_a_workflow_step() -> bool:
    return _in_a_step.get()


def current_workflow_sandbox() -> Optional[WorkflowStepSandboxContext]:
    return _workflow_sandbox.get()


def may_use(db: Any, name: str, parameters: Any, *, composio: bool) -> bool:
    """Whether a step may make this call. ``name`` is the action that would run, not the dispatcher that it goes through."""
    if composio:
        from modules.tools.execution.composio_reads import read_level

        return read_level(db, name, parameters) is not None
    if name in _ALL_SANDBOX_TOOLS:
        return current_workflow_sandbox() is not None and name in SANDBOX_STEP_TOOLS
    return name in WRITES or name in SEARCHES or _reads_inside(name)


def _reads_inside(name: str) -> bool:
    if name in _ALL_SANDBOX_TOOLS:
        return False
    from modules.tools.discovery import get_action_registry

    action = get_action_registry().get(name)
    return (action is not None and name not in CHAT_ONLY_ACTIONS and reads_the_workspace(action) and not needs_an_admin(action))


def _pin_sandbox_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Return a deep copy of a sandbox tool schema with ``session_id`` optional and auto-pinned."""
    cloned = copy.deepcopy(schema)
    fn = cloned.get("function")
    params = fn.get("parameters") if isinstance(fn, dict) else None
    if not isinstance(params, dict):
        return cloned
    required = params.get("required")
    if isinstance(required, list):
        params["required"] = [field for field in required if field != "session_id"]
    props = params.get("properties")
    if isinstance(props, dict) and isinstance(props.get("session_id"), dict):
        props["session_id"]["description"] = (
            "Optional in this workflow step (automatically pinned to the step's assigned sandbox session)."
        )
    return cloned


def offered_in_a_step(schemas: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``schemas`` without the tools that a step could not use, so that the agent is not shown them. An app's action is left
    in: what it does is looked up when it is called."""
    if not in_a_workflow_step():
        return schemas
    from modules.tools.tool_router import _is_composio_tool_name

    has_sandbox = current_workflow_sandbox() is not None
    kept = []
    for schema in schemas:
        name = schema["function"]["name"]
        if name in (PLATFORM_DISPATCHER, COMPOSIO_DISPATCHER) or _is_composio_tool_name(name) or may_use(None, name, {}, composio=False):
            kept.append(_pin_sandbox_schema(schema) if has_sandbox and name in SANDBOX_STEP_TOOLS else schema)
    return kept


def nothing_outside_in_a_workflow(execute_tool: ExecuteTool) -> ExecuteTool:
    """Wrap ``UnifiedToolExecutor.execute_tool``: see the module docstring. Outside a workflow's step, nothing changes."""
    signature = inspect.signature(execute_tool)

    @functools.wraps(execute_tool)
    async def wrapped(self: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        if not in_a_workflow_step():
            return await execute_tool(self, *args, **kwargs)
        from modules.tools.execution.unified_executor import TOOL_ALIASES

        call = signature.bind(self, *args, **kwargs).arguments
        asked = TOOL_ALIASES.get(call["tool_name"], call["tool_name"])
        name, parameters, composio = self._resolve_effective_call(asked, call["parameters"])
        if not may_use(getattr(self, "db", None), name, parameters, composio=composio):
            logger.warning("[workflows] tool %s refused in an agent's step", name)
            return {"success": False, "error": REFUSAL.format(tool=name), "tool": asked}
        return await execute_tool(self, *args, **kwargs)
    return wrapped


__all__ = [
    "SANDBOX_STEP_TOOLS",
    "SEARCHES",
    "WRITES",
    "WorkflowStepSandboxContext",
    "a_sandbox_step",
    "a_step_of",
    "current_workflow_sandbox",
    "in_a_workflow_step",
    "may_use",
    "nothing_outside_in_a_workflow",
    "offered_in_a_step",
]
