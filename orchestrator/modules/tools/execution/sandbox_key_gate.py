"""PRD-299 Wave 3 (section 5.5): a server key's coding sandbox call waits for a person, at the platform's gate.

The sandbox lane (``modules.tools.sandbox_tools``) has confirmation handling of its own for an agent's call.
On a server key's turn it does not use it: the call clears the gate the platform actions clear
(``PlatformActionExecutor.clear``, as ``exec_workspace.clear_declared_gates`` does for the workspace tools),
so the rules of section 5.5 hold for it as they do there, with no second copy of them:

- every sandbox action asks on a key's turn (``key_asks.a_key_must_ask``: create and exec ask for
  confirmation in the registry; the other four are on ``WAITS_FOR_A_PERSON``), whatever the dial or the
  policy plane says;
- the ask is opened only by the resume of the card a person granted (``key_asks.opens_on_this_call``), and its
  yes is single-use (``key_asks.a_keys_call``): the key calling the same thing again waits again;
- the card is the key's own and names the key (``tool_grants.tool_call_subject_id`` and ``asked_by``);
- a key holds at most 20 pending asks (``tool_grants.attach_ask_grant`` applies ``refused_over_the_cap``).

Before the gate the call is put to its rule for a key (``key_pre_ask.refused_before_the_ask``, whose rule is
``sandbox_key_rules.key_rule``), so nobody is asked about a call that could not run. The call runs only when
the gate cleared it on a person's yes (``approved_via_grant_id``); anything else is its answer.

The card names what will run (``card_subject``): for a create the ticket, image, repository, branch prefix,
whether a git connection that can push is bound, the egress and the time limit; for an exec the session and
the whole command; for a sync, a read and a destroy the session (and the paths read).
"""
from __future__ import annotations

import logging
import shlex
from typing import Any, Callable, Dict, Mapping, Optional
from uuid import UUID

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

DEFAULT_EGRESS = "proxy_only"
DEFAULT_BASE_REF = "main"


def _create_card(params: Mapping[str, Any]) -> str:
    from services.git_proxy.grants import validate_branch_prefix
    from services.sandbox.manager import effective_ttl_seconds

    task = str(params.get("task_id"))
    repo = params.get("repo")
    if repo and params.get("credential_id") is not None:
        git = ("a git connection that can push to those branches is bound" if params.get("allow_write", True)
               else "a git connection that can only read is bound")
    else:
        git = "no git connection is bound"
    return (f" for ticket {task}: a new coding sandbox from image {params.get('image_ref')!r}, "
            f"repository {repo or 'none'}, branch prefix {validate_branch_prefix(task)}, {git}, "
            f"egress {params.get('egress_mode') or DEFAULT_EGRESS}, "
            f"time limit {effective_ttl_seconds(params.get('ttl_seconds'))} seconds")


def _exec_card(params: Mapping[str, Any]) -> str:
    from services.sandbox.protocol import DEFAULT_EXEC_TIMEOUT_S, MAX_EXEC_TIMEOUT_S

    timeout = max(1, min(int(params.get("timeout_s") or DEFAULT_EXEC_TIMEOUT_S), MAX_EXEC_TIMEOUT_S))
    where = f", in {params['cwd']}" if params.get("cwd") else ""
    return (f" in sandbox session {params['session_id']}: the command {shlex.join(params['argv'])}{where}, "
            f"time limit {timeout} seconds")


def _sync_card(params: Mapping[str, Any]) -> str:
    branch = params.get("branch_name") or "its work branch"
    depth = f", depth {params['depth']}" if params.get("depth") is not None else ""
    return (f" in sandbox session {params['session_id']}: clone its repository from "
            f"{params.get('base_ref') or DEFAULT_BASE_REF} onto {branch}{depth}")


def _read_card(params: Mapping[str, Any]) -> str:
    return f" from sandbox session {params['session_id']}: {', '.join(params['paths'])}"


def _destroy_card(params: Mapping[str, Any]) -> str:
    return f" of sandbox session {params['session_id']}"


def _list_card(params: Mapping[str, Any]) -> str:
    which = "every" if params.get("include_inactive") else "the active"
    task = f" for task {params['task_id']}" if params.get("task_id") else ""
    return f" of {which} sandbox sessions of this workspace{task}"


CARDS: Mapping[str, Callable[[Mapping[str, Any]], str]] = {
    "sandbox_create": _create_card,
    "sandbox_exec": _exec_card,
    "sandbox_sync_repo": _sync_card,
    "sandbox_read_artifacts": _read_card,
    "sandbox_destroy": _destroy_card,
    "sandbox_list": _list_card,
}


def card_subject(action: str, params: Mapping[str, Any]) -> str:
    """What the card of a key's sandbox call says will run. The call passed its rule, so each parameter is as
    its action reads it; a card that cannot be written says nothing, and the gate's own line names the call."""
    said = CARDS.get(action)
    if said is None:
        return ""
    try:
        return said(params)
    except Exception:  # noqa: BLE001 — logged; the card falls back to the gate's own line
        logger.exception("[sandbox-key-gate] could not write the card of %s", action)
        return ""


def _not_asked(action: str) -> Dict[str, Any]:
    from modules.tools.execution.key_asks import CAP_UNREAD

    return {"success": False, "error": CAP_UNREAD, "tool": action}


def _clear(db: Any, workspace_id: Any, action: str, params: Dict[str, Any], caller_context: Any) -> Any:
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    ws = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
    context = caller_context if isinstance(caller_context, dict) else None
    return PlatformActionExecutor(db=db, workspace_id=ws).clear(action, params, context,
                                                               card_subject=card_subject(action, params))


async def cleared_for_the_key(db: Any, workspace_id: Any, action: str, params: Dict[str, Any],
                              caller_context: Any) -> Optional[Dict[str, Any]]:
    """On a server key's turn, None when the sandbox call may run: its rule passed it and the platform's gate
    cleared it on a person's yes to exactly this call, on its resume. Otherwise the call's answer: the rule's
    refusal, the gate's refusal or its ask (the approval it raised), and nothing has run."""
    from modules.tools.execution.key_pre_ask import refused_before_the_ask

    refused = await refused_before_the_ask(db, workspace_id, action, params)
    if refused is not None:
        return {**refused, "tool": action}
    if db is None or workspace_id is None:
        return _not_asked(action)
    # The gate's reads and the grant it consults or raises are synchronous database work: off the loop.
    cleared = await run_in_threadpool(_clear, db, workspace_id, action, params, caller_context)
    if isinstance(cleared, dict):
        return cleared
    if getattr(cleared, "approved_via_grant_id", None) is None:
        logger.warning("[sandbox-key-gate] %s cleared with no person's yes on a key's turn; not run", action)
        return _not_asked(action)
    logger.info("[sandbox-key-gate] %s runs on approval %s", action, cleared.approved_via_grant_id)
    return None


__all__ = ["CARDS", "card_subject", "cleared_for_the_key"]
