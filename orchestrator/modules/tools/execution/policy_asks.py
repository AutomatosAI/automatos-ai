"""What a policy ask does while the plane enforces (PRD-174, PRD-192): the call runs on a person's yes, or a card asks.

``PolicyGate`` answers "ask" for a class of call and knows nothing of approvals, so on its own an ask was a dead end:
no card was raised for it, and a call a person had approved was asked about again when it ran. ``settled`` is where the
executor's chokepoint (``_policy_gate_check``) takes an ask it would block:

* **A gate further on asks for it.** A platform, module or workspace action that requires confirmation meets
  ``confirmation_gate`` next, with its own rules (the instructing owner or admin, the grant, the card). It decides, so
  nobody is asked twice. The coding sandboxes consult the grant and raise the card themselves
  (``sandbox_tools._check_sandbox_gates``).
* **This call already has its yes:** the owner's click on a send (``owner_only.asks_before_a_send``), claimed as the
  call came in, or a grant on exactly this call, claimed here.
* **Otherwise a card.** The same grant and card every other ask makes (``tool_grants.attach_ask_grant``), so the click
  runs the call through ``execute_tool`` again, where it meets its grant.

A yes covers one run. The claim is kept for the length of the call (``one_yes_per_call``), so a gate further on that
asks for the same yes finds it, and a call that did nothing gives it back (F193). A platform action's grant for a write
keeps its window instead, as at the platform's own gate, which may claim it next.
"""
from __future__ import annotations

import functools
import inspect
import logging
from contextvars import ContextVar
from typing import Any, Awaitable, Callable, Dict, NamedTuple, Optional

logger = logging.getLogger(__name__)

PLATFORM_EXECUTE = "platform_execute"
CONFIRMED_BY_THEIR_OWN_GATE = ("platform_", "workspace_")

Execute = Callable[..., Awaitable[Dict[str, Any]]]


class AskedCall(NamedTuple):
    """The call the gate asks about: as it was made (``tool``, ``params``) and as it resolves (``action``, ``inner``)."""

    db: Any
    workspace_id: Any
    agent_id: Any
    tool: str
    params: Any
    action: str
    inner: Any
    caller_context: Optional[Dict[str, Any]]


class _CallsYes:
    """The yes one ``execute_tool`` call runs on. Shared by reference, because the policy check runs on another thread."""

    def __init__(self) -> None:
        self.grant: Any = None
        self.claimed_here = False


_YES: ContextVar[Optional[_CallsYes]] = ContextVar("policy_asks_the_calls_yes", default=None)


def one_yes_per_call(execute_tool: Execute) -> Execute:
    """Wrap ``UnifiedToolExecutor.execute_tool``: the yes a call runs on is kept for that call alone. A yes the policy
    ask claimed is given back when the call did nothing, and marks the result with its grant."""
    @functools.wraps(execute_tool)
    async def wrapped(self: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        yes = _CallsYes()
        token = _YES.set(yes)
        try:
            result = await execute_tool(self, *args, **kwargs)
        finally:
            _YES.reset(token)
        if not yes.claimed_here:
            return result
        from modules.tools.discovery.owner_only import after_the_click

        return after_the_click(getattr(self, "db", None), yes.grant, result)

    wrapped.__signature__ = inspect.signature(execute_tool)
    return wrapped


def runs_on(grant: Any) -> None:
    """Record the yes a gate has just claimed for the call in progress."""
    yes = _YES.get()
    if yes is not None:
        yes.grant = grant


def the_calls_yes() -> Any:
    """The yes the call in progress already runs on, or None."""
    yes = _YES.get()
    return yes.grant if yes is not None else None


async def off_the_loop(check: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run the policy check, which reads the database, on a threadpool thread while the call waits for it (F105). With
    the plane off it reads nothing, so it runs in place."""
    from starlette.concurrency import run_in_threadpool

    from modules.policy import policy_plane_mode

    if policy_plane_mode() == "off":
        return check(*args, **kwargs)
    return await run_in_threadpool(functools.partial(check, *args, **kwargs))


def asks_for(action_def: Any) -> bool:
    """Whether the plane enforces this tool's class at its stage now, so a connector tool that needs a person's yes meets
    ``settled``. When it does not, the connector's own lane refuses the call."""
    from modules.policy import FAIL_CLOSED_RISK_CLASSES, classify_action, policy_plane_mode

    mode = policy_plane_mode()
    return mode == "on" or (mode == "destructive" and classify_action(
        action_def.name, action_def=action_def) in FAIL_CLOSED_RISK_CLASSES)


def settled(call: AskedCall, blocked: Dict[str, Any], risk: Optional[str]) -> Optional[Dict[str, Any]]:
    """None when the call may go on; otherwise what it answers: ``blocked``, with its card when one was raised. A fault
    here leaves the call blocked."""
    try:
        return _settled(call, blocked, risk)
    except Exception:  # noqa: BLE001 — logged; an ask nobody answered never runs
        logger.exception("[policy-asks] the ask for '%s' could not be settled: it stays blocked", call.action)
        return blocked


def _settled(call: AskedCall, blocked: Dict[str, Any], risk: Optional[str]) -> Optional[Dict[str, Any]]:
    from modules.tools.sandbox_tools import SANDBOX_TOOL_NAMES

    if call.action in SANDBOX_TOOL_NAMES:
        return None if call.tool == PLATFORM_EXECUTE else blocked
    action_def = _definition(call.action)
    if _asked_by_its_own_gate(call.action, action_def):
        return None
    if the_calls_yes() is not None or _claimed(call, action_def):
        return None
    return _card(call, action_def, blocked, risk)


def _definition(action: str) -> Any:
    from modules.tools.discovery import get_action_registry

    return get_action_registry().get(action)


def _is_the_platforms(action: str) -> bool:
    """A platform, module or workspace action: ``PlatformActionExecutor.clear`` is its own gate."""
    from services.module_host.built_in.tools import is_built_in_tool

    return action.startswith(CONFIRMED_BY_THEIR_OWN_GATE) or is_built_in_tool(action)


def _asked_by_its_own_gate(action: str, action_def: Any) -> bool:
    return bool(getattr(action_def, "requires_confirmation", False)) and _is_the_platforms(action)


def _as_asked(call: AskedCall) -> tuple:
    """(name, params) the grant is keyed by and the click runs: a platform action by its own name, as its own gate keys
    it; any other call as it was made, as a send's card is."""
    return (call.action, call.inner) if _is_the_platforms(call.action) else (call.tool, call.params)


def _claimed(call: AskedCall, action_def: Any) -> bool:
    """Whether a person said yes to exactly this call; their yes is claimed for it. A server key's call is opened only
    by the resume of its own card (PRD-299)."""
    from modules.tools.execution import key_asks, tool_grants

    name, params = _as_asked(call)
    if not key_asks.opens_on_this_call(call.db, call.workspace_id, name, params, call.caller_context):
        return False
    grant = tool_grants.consume_tool_grant(
        call.db, call.workspace_id, action=name, params=params,
        permission_level=getattr(action_def, "permission_level", None),
        single_use=key_asks.a_keys_call() or not _is_the_platforms(call.action))
    if grant is None:
        return False
    runs_on(grant)
    yes = _YES.get()
    if yes is not None:
        yes.claimed_here = True
    logger.info("[policy-asks] '%s' runs on approval %s", name, getattr(grant, "id", None))
    return True


def _card(call: AskedCall, action_def: Any, blocked: Dict[str, Any], risk: Optional[str]) -> Dict[str, Any]:
    """``blocked`` with the card a person answers. A send keeps its own card: who to, about what, its first line."""
    from modules.tools.discovery.owner_only import is_composio_send, send_ask
    from modules.tools.execution import tool_grants
    from modules.tools.execution.subject_targets import subject_line

    name, params = _as_asked(call)
    asker = {**params, "_agent_id": call.agent_id} if isinstance(params, dict) and call.agent_id else params
    if is_composio_send(call.action):
        return {**blocked, **send_ask(call.db, call.workspace_id, name, call.action, asker, call.caller_context,
                                      sent=call.inner)}
    level = getattr(action_def, "permission_level", None)
    ask = {**blocked, "requires_confirmation": True, "action": name, "permission_level": level or risk,
           "message": blocked.get("error"), "params": params}
    return tool_grants.attach_ask_grant(
        call.db, call.workspace_id, action=name, params=asker, ask=ask, permission_level=level,
        description=getattr(action_def, "description", None), caller_context=call.caller_context,
        subject=subject_line(call.inner))


__all__ = ["AskedCall", "asks_for", "off_the_loop", "one_yes_per_call", "runs_on", "settled", "the_calls_yes"]
