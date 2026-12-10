"""Whether each agent's model lets it run (PRD-287 US-501, §4.7): what ``platform_list_agents`` and
``platform_get_agent`` say beside each agent.

The judgement is ``services.agents_cannot_run`` (the Agents page's and the board's), read once for the
whole answer with the fixes (``services.agent_model_fix``), never per agent:

* an agent that cannot run carries ``model_cannot_run``: the stable code, the sentence why, the fix in
  words (the model the fix moves it to, and the key card where a key the person could add would open its
  provider), and the provider the key card would ask a key for;
* an agent that runs by the fallback carries ``served_by`` (the provider serving it) and
  ``running_through`` (R6's words).

``services.agent_availability`` then reads ``model_cannot_run`` into ``can_run`` and ``why``, so the
listing made to fit keeps it. A session agent (a CLI) runs on no model of ours and gets neither. Never on
a public widget turn. If the judgement cannot be read, the answer stands without it, carries
``model_state_unread`` with a sentence Auto can repeat, and that is logged.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional

from starlette.concurrency import run_in_threadpool

from services.agent_availability import MODEL_CANNOT_RUN

logger = logging.getLogger(__name__)

Handler = Callable[..., Awaitable[Dict[str, Any]]]
LISTS_THE_MODELS = "platform_list_llms"
NO_FIX = f"Choose another model for it: {LISTS_THE_MODELS} lists the models this workspace can use."
MODEL_STATE_UNREAD = "model_state_unread"
MODEL_STATE_UNREAD_NOTE = ("I could not check whether each agent's model can run, so this answer does not say "
                           "which agents are able to. Tell the person that, and do not call any agent ready.")
OUTSIDE_LIMIT_FIX = ("Choose a model on the workspace's list for it, or ask the owner to add this one in "
                     "Settings → Models.")


def _fix_words(state: Any, fix: Any, key_card: Optional[str]) -> str:
    """The fix in words: the model it moves to, and the key card where a key would open its provider."""
    from core.llm.no_key import provider_label
    from modules.tools.execution.key_card import SHOW_KEY_CARD
    from services.agents_cannot_run import REASON_OUTSIDE_LIMIT

    parts: List[str] = []
    if fix is not None:
        parts.append(f"Offer to move it to {fix.display_name} on {fix.provider_label} (model id '{fix.model_id}'). "
                     f"Change the agent (platform_update_agent) only after the person says yes.")
    if key_card:
        parts.append(f"Or offer to add a key for {provider_label(key_card)}: {SHOW_KEY_CARD} with provider "
                     f"'{key_card}' and agent_id {state.agent.agent_id} shows the key card; the person adds the "
                     f"key there.")
    if not parts:
        parts.append(OUTSIDE_LIMIT_FIX if state.reason.code == REASON_OUTSIDE_LIMIT else NO_FIX)
    return " ".join(parts)


def _key_card_for(state: Any, access: Mapping[str, Any]) -> Optional[str]:
    """The provider the key card would ask a key for, where its model is not callable and a key would
    open it (``agent_model_checks.key_card_offer``); else None."""
    from modules.tools.discovery.agent_model_checks import key_card_offer
    from services.agents_cannot_run import NOT_CALLABLE_REASONS

    if state.reason.code not in NOT_CALLABLE_REASONS:
        return None
    provider = state.agent.provider
    return provider if key_card_offer(provider, access.get(provider)) else None


def model_fields(state: Any, fix: Any, access: Mapping[str, Any]) -> Dict[str, Any]:
    """What one agent's answer gains: why its model stops it and the fix; or the fallback serving it."""
    if state.reason is not None:
        key_card = _key_card_for(state, access)
        return {MODEL_CANNOT_RUN: {"code": state.reason.code, "reason": state.reason.message,
                                   "fix": _fix_words(state, fix, key_card), "key_card": key_card}}
    if state.served_by:
        return {"served_by": state.served_by, "running_through": state.running_through}
    return {}


def read_model_states(db: Any, workspace_id: Any) -> Dict[int, Dict[str, Any]]:
    """Each agent's fields by its id, from one judgement of the workspace and one read of the fixes."""
    from services.agent_model_fix import fixes
    from services.agents_cannot_run import judge_agents

    read, states = judge_agents(db, workspace_id)
    fixed = fixes(db, workspace_id, read, states)
    fields = {state.agent.agent_id: model_fields(state, fixed.get(state.agent.agent_id), read.access)
              for state in states}
    return {agent_id: told for agent_id, told in fields.items() if told}


async def _states(db: Any, workspace_id: Any) -> Optional[Dict[int, Dict[str, Any]]]:
    """``read_model_states`` (off the event loop), or None when it can't be read: the answer stands either
    way, and says the judgement was not made (``_unread``)."""
    try:
        return await run_in_threadpool(read_model_states, db, workspace_id)
    except Exception:  # noqa: BLE001 — the model's state never fails the listing
        logger.exception("[agents] could not judge which agents' models run in workspace %s", workspace_id)
        return None


def _unread(result: Dict[str, Any]) -> Dict[str, Any]:
    """The answer, saying the judgement could not be made: no agent's silence here means it can run."""
    return {**result, MODEL_STATE_UNREAD: True, "model_state_unread_note": MODEL_STATE_UNREAD_NOTE}


def _told(agent: Any, states: Mapping[int, Dict[str, Any]]) -> Any:
    if not isinstance(agent, dict) or agent.get("id") not in states:
        return agent
    return {**agent, **states[agent["id"]]}


def says_if_its_model_runs(handler: Handler) -> Handler:
    """Wrap platform_list_agents or platform_get_agent: each agent says whether its model lets it run, why
    not and the fix, or the provider serving it by the fallback."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        from core.auth.scopes import AGENTS_READ
        from core.security.surface import visitor_view

        result = await handler(db, workspace_id, params)
        # PRD-299 US-103: a server key holding agents:read is told it too: the workspace's own judgement.
        if not isinstance(result, dict) or result.get("success") is not True or visitor_view(AGENTS_READ):
            return result
        agents, agent = result.get("agents"), result.get("agent")
        if isinstance(agents, list) and agents:
            states = await _states(db, workspace_id)
            if states is None:
                return _unread(result)
            return {**result, "agents": [_told(one, states) for one in agents]}
        if isinstance(agent, dict) and "id" in agent:
            states = await _states(db, workspace_id)
            return _unread(result) if states is None else {**result, "agent": _told(agent, states)}
        return result
    return wrapped


__all__ = ["MODEL_STATE_UNREAD", "MODEL_STATE_UNREAD_NOTE", "NO_FIX", "OUTSIDE_LIMIT_FIX", "model_fields", "read_model_states", "says_if_its_model_runs"]
