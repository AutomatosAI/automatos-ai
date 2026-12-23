"""What a policy ask does while the plane enforces (PRD-174, PRD-192): the call runs on a person's yes, or a card asks.

``PolicyGate`` answers "ask" for a class of call and knows nothing of approvals, so on its own an ask was a dead end:
no card was raised for it, and a call a person had approved was asked about again when it ran. ``settled`` is where the
executor's chokepoint (``_policy_gate_check``) takes an ask it would block:

* **A gate further on asks for it.** A platform, module or workspace action that requires confirmation, or that waits
  for a person on a server key's turn (PRD-299), meets ``confirmation_gate`` next, with its own rules (the instructing
  owner or admin, the grant, the card). It decides, so nobody is asked twice. The coding sandboxes consult the grant and
  raise the card themselves (``sandbox_tools._check_sandbox_gates``).
* **This call already has its yes:** the owner's click on a send (``owner_only.asks_before_a_send``), claimed as the
  call came in, or a grant on exactly this call, claimed here.
* **No card could show what would run**, so nobody is asked and the call is refused with what to change
  (``_not_askable``): a connected app's action under a name the executor may resolve onto another, params that are not an
  object, or an argument the grant's key leaves out. A send, whose own card comes before the plane's check, is refused
  the same way before that card (``refused_before_a_card``).
* **Otherwise a card.** The same grant and card every other ask makes (``tool_grants.attach_ask_grant``), so the click
  runs the call through ``execute_tool`` again, where it meets its grant.

A yes covers one run. It is kept for the length of the call (``one_yes_per_call``), so the ask is settled once, and a
call that did nothing gives it back (F193). A command's yes is never given back: one that failed may have changed
something first. A platform action's grant for a write inside Automatos keeps its window instead, as at the
platform's own gate, which may claim it next.
"""
from __future__ import annotations

import functools
import inspect
import logging
from contextvars import ContextVar
from typing import Any, Awaitable, Callable, Dict, NamedTuple, Optional

logger = logging.getLogger(__name__)

PLATFORM_EXECUTE = "platform_execute"
WORKSPACE = "workspace_"
CONFIRMED_BY_THEIR_OWN_GATE = ("platform_", WORKSPACE)
RUNS_A_COMMAND = (WORKSPACE, "execute_command", "ssh_execute")
NOT_ASKABLE = "call_not_askable"
NOT_THE_NAME = ("'{name}' is not the exact name of an action in the catalogue, so nobody could be asked to approve it. "
                "Look up the exact action name and call it again with that name.")
NOT_AN_OBJECT = "The params of '{name}' must be an object, so a person can see what they approve. Call it again with one."
NOT_CHECKED = "'{name}' could not be checked just now, so nobody was asked about it. Nothing ran. Try again in a moment."
LEFT_OUT = ("'{name}' was called with {keys}. An argument whose name starts with an underscore cannot be shown to the "
            "person who approves the call. Leave it out and call again.")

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
    is_composio: bool = False


class _CallsYes:
    """The yes one ``execute_tool`` call runs on. Shared by reference, because the policy check runs on another thread."""

    def __init__(self) -> None:
        self.grant: Any = None
        self.claimed_here = False
        self.comes_back = True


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

        return after_the_click(getattr(self, "db", None) if yes.comes_back else None, yes.grant, result)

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
    the plane off it judges nothing, and its one row is written on a thread of its own (PRD-313), so it runs in place.
    A stage that cannot be read is the check's to settle, so it goes to the check."""
    from starlette.concurrency import run_in_threadpool

    from modules.policy import policy_plane_mode

    try:
        off = policy_plane_mode() == "off"
    except Exception:  # noqa: BLE001 — logged; the check reads the stage again and says what a failure means
        logger.warning("[policy-asks] the plane's stage could not be read", exc_info=True)
        off = False
    if off:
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
    if _asked_by_its_own_gate(call, action_def):
        return None
    problem = _not_askable(call)
    if problem is not None:
        return _refused(blocked, problem)
    if the_calls_yes() is not None or _claimed(call, action_def, risk):
        return None
    return _card(call, action_def, blocked, risk)


def refused_before_a_card(call: AskedCall) -> Optional[Dict[str, Any]]:
    """While the plane enforces, the refusal of a send that no card could show, before its own card asks anybody. At
    every other stage the send's own rules stand as they are."""
    from modules.policy import enforcement_active

    if not enforcement_active():
        return None
    try:
        problem = _not_askable(call)
    except Exception:  # noqa: BLE001 — logged; a send that cannot be checked asks nobody and never runs
        logger.exception("[policy-asks] '%s' could not be checked before its card", call.action)
        problem = NOT_CHECKED.format(name=call.action)
    return _refused({"success": False, "tool": call.tool}, problem) if problem is not None else None


def _definition(action: str) -> Any:
    from modules.tools.discovery import get_action_registry

    return get_action_registry().get(action)


def _is_the_platforms(action: str) -> bool:
    """A platform, module or workspace action: ``PlatformActionExecutor.clear`` is its own gate."""
    from services.module_host.built_in.tools import is_built_in_tool

    return action.startswith(CONFIRMED_BY_THEIR_OWN_GATE) or is_built_in_tool(action)


def _asked_by_its_own_gate(call: AskedCall, action_def: Any) -> bool:
    """Whether ``confirmation_gate`` asks about this call by its own rules, a server key's (PRD-299) among them."""
    from modules.tools.execution.key_asks import a_key_must_ask
    from modules.tools.execution.key_waits import this_call_waits

    if action_def is None or not _is_the_platforms(call.action):
        return False
    return bool(action_def.requires_confirmation) or a_key_must_ask(action_def) or this_call_waits(
        call.db, call.workspace_id, call.action, call.inner)


def _not_askable(call: AskedCall) -> Optional[str]:
    """Why a person's yes could not cover exactly what would run, or None. The grant is keyed by the call without its
    ``_`` keys, which are the server's own on a platform action (``tool_grants.canonical_params``) and nobody's here."""
    from modules.tools.execution.composio_reads import runs_as_named

    if call.is_composio and not runs_as_named(call.db, call.action, call.params):
        return NOT_THE_NAME.format(name=call.action)
    name, params = _as_asked(call)
    if not isinstance(params, dict):
        return NOT_AN_OBJECT.format(name=name)
    hidden = [] if _is_the_platforms(call.action) else sorted(str(key) for key in params if str(key).startswith("_"))
    return LEFT_OUT.format(name=name, keys=", ".join(hidden)) if hidden else None


def _refused(blocked: Dict[str, Any], why: str) -> Dict[str, Any]:
    """``blocked`` saying what to change: no approval would open this call."""
    error = {**(blocked.get("policy_error") or {}), "code": NOT_ASKABLE, "message_for_model": why, "remediation": None}
    return {**blocked, "error": why, "llm_context": why, "error_type": NOT_ASKABLE, "requires_approval": False,
            "permission_denied": True, "policy_error": error}


def _as_asked(call: AskedCall) -> tuple:
    """(name, params) the grant is keyed by and the click runs: a platform action by its own name, as its own gate keys
    it; any other call as it was made, as a send's card is."""
    return (call.action, call.inner) if _is_the_platforms(call.action) else (call.tool, call.params)


def _claimed(call: AskedCall, action_def: Any, risk: Optional[str]) -> bool:
    """Whether a person said yes to exactly this call; their yes is claimed for it, for this run alone unless the call
    writes inside Automatos. A server key's call is opened only by the resume of its own card (PRD-299)."""
    from modules.policy import FAIL_CLOSED_RISK_CLASSES
    from modules.tools.execution import key_asks, tool_grants

    name, params = _as_asked(call)
    if not key_asks.opens_on_this_call(call.db, call.workspace_id, name, params, call.caller_context):
        return False
    grant = tool_grants.consume_tool_grant(
        call.db, call.workspace_id, action=name, params=params,
        permission_level=getattr(action_def, "permission_level", None),
        single_use=(key_asks.a_keys_call() or not _is_the_platforms(call.action)
                    or risk is None or risk in FAIL_CLOSED_RISK_CLASSES))
    if grant is None:
        return False
    runs_on(grant)
    yes = _YES.get()
    if yes is not None:
        yes.claimed_here, yes.comes_back = True, not call.action.startswith(RUNS_A_COMMAND)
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


__all__ = ["AskedCall", "asks_for", "off_the_loop", "one_yes_per_call", "refused_before_a_card", "runs_on", "settled",
           "the_calls_yes"]
