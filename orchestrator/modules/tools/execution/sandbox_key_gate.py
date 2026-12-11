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
the whole command; for a sync, a read and a destroy the session (and the refs, or the paths read); for a list,
that it lists the sessions this key started. Every value the key sent is shown quoted, as Python quotes it
(``repr``) or as a shell would (``shlex.join``). A card that cannot be written refuses the call with a plain
sentence (``CARD_UNWRITTEN``): nobody is asked about a call whose card does not say what will run.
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
CARD_UNWRITTEN = ("The approval card for this sandbox call could not be written, so nothing was asked. "
                  "Try again later.")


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
    where = repr(repo) if repo else "none"
    return (f" for ticket {task!r}: a new coding sandbox from image {params.get('image_ref')!r}, "
            f"repository {where}, branch prefix {validate_branch_prefix(task)!r}, {git}, "
            f"egress {params.get('egress_mode') or DEFAULT_EGRESS!r}, "
            f"time limit {effective_ttl_seconds(params.get('ttl_seconds'))} seconds")


def _exec_card(params: Mapping[str, Any]) -> str:
    from services.sandbox.protocol import DEFAULT_EXEC_TIMEOUT_S, MAX_EXEC_TIMEOUT_S

    timeout = max(1, min(int(params.get("timeout_s") or DEFAULT_EXEC_TIMEOUT_S), MAX_EXEC_TIMEOUT_S))
    where = f", in {params['cwd']!r}" if params.get("cwd") else ""
    return (f" in sandbox session {params['session_id']!r}: the command {shlex.join(params['argv'])}{where}, "
            f"time limit {timeout} seconds")


def _sync_card(params: Mapping[str, Any]) -> str:
    branch = repr(params["branch_name"]) if params.get("branch_name") else "its work branch"
    depth = f", depth {int(params['depth'])}" if params.get("depth") is not None else ""
    return (f" in sandbox session {params['session_id']!r}: clone its repository from "
            f"{params.get('base_ref') or DEFAULT_BASE_REF!r} onto {branch}{depth}")


def _read_card(params: Mapping[str, Any]) -> str:
    return f" from sandbox session {params['session_id']!r}: {', '.join(repr(p) for p in params['paths'])}"


def _destroy_card(params: Mapping[str, Any]) -> str:
    return f" of sandbox session {params['session_id']!r}"


def _list_card(params: Mapping[str, Any]) -> str:
    which = "every one" if params.get("include_inactive") else "the active ones"
    task = f" for task {params['task_id']!r}" if params.get("task_id") else ""
    return f" of the sandbox sessions this key started ({which}){task}"


CARDS: Mapping[str, Callable[[Mapping[str, Any]], str]] = {
    "sandbox_create": _create_card,
    "sandbox_exec": _exec_card,
    "sandbox_sync_repo": _sync_card,
    "sandbox_read_artifacts": _read_card,
    "sandbox_destroy": _destroy_card,
    "sandbox_list": _list_card,
}


def card_subject(action: str, params: Mapping[str, Any]) -> Optional[str]:
    """What the card of a key's sandbox call says will run, or None when it cannot be written (the call is
    then refused, never asked about with a card that does not say what will run). The call passed its rule,
    so each parameter is as its action reads it."""
    said = CARDS.get(action)
    if said is None:
        return ""
    try:
        return said(params)
    except Exception:  # noqa: BLE001 — logged; the call is refused with CARD_UNWRITTEN and nothing is asked
        logger.exception("[sandbox-key-gate] could not write the card of %s", action)
        return None


def _not_asked(action: str) -> Dict[str, Any]:
    from modules.tools.execution.key_asks import CAP_UNREAD

    return {"success": False, "error": CAP_UNREAD, "tool": action}


def _clear(db: Any, workspace_id: Any, action: str, params: Dict[str, Any], caller_context: Any,
           card: str) -> Any:
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    ws = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
    context = caller_context if isinstance(caller_context, dict) else None
    return PlatformActionExecutor(db=db, workspace_id=ws).clear(action, params, context, card_subject=card)


async def cleared_for_the_key(db: Any, workspace_id: Any, action: str, params: Dict[str, Any],
                              caller_context: Any) -> Optional[Dict[str, Any]]:
    """On a server key's turn, None when the sandbox call may run: its rule passed it and the platform's gate
    cleared it on a person's yes to exactly this call, on its resume. Otherwise the call's answer: the rule's
    refusal, a card that could not be written, the gate's refusal or its ask (the approval it raised), and
    nothing has run."""
    from modules.tools.execution.key_pre_ask import refused_before_the_ask

    refused = await refused_before_the_ask(db, workspace_id, action, params)
    if refused is not None:
        return {**refused, "tool": action}
    if db is None or workspace_id is None:
        return _not_asked(action)
    card = card_subject(action, params)
    if card is None:
        return {"success": False, "error": CARD_UNWRITTEN, "tool": action}
    # The gate's reads and the grant it consults or raises are synchronous database work: off the loop.
    cleared = await run_in_threadpool(_clear, db, workspace_id, action, params, caller_context, card)
    if isinstance(cleared, dict):
        return cleared
    if getattr(cleared, "approved_via_grant_id", None) is None:
        logger.warning("[sandbox-key-gate] %s cleared with no person's yes on a key's turn; not run", action)
        return _not_asked(action)
    logger.info("[sandbox-key-gate] %s runs on approval %s", action, cleared.approved_via_grant_id)
    return None


__all__ = ["CARDS", "CARD_UNWRITTEN", "card_subject", "cleared_for_the_key"]
