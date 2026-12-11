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

PRD-299 wave 4: the listing also says whether the owner limits the workspace to chosen models
(``model_limit_on``, as ``GET /api/models/agents/cannot-run`` says ``limited``), and its ``model_state``
keeps only the agents whose model cannot run (``'cannot_run'``) or that run by the fallback
(``'by_fallback'``); ``'any'``, the default, keeps every one. A filter that cannot be judged (the judgement
unread, or a visitor's view) is refused in ``MODEL_STATE_UNREAD_NOTE``: no silence there means an agent
runs. On a server key's turn the fix's words offer no key card (a key's caller cannot add a key there);
``key_card`` stays in the answer as data.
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
MODEL_STATE = "model_state"
ANY, CANNOT_RUN, BY_FALLBACK = "any", "cannot_run", "by_fallback"
MODEL_STATES = (ANY, CANNOT_RUN, BY_FALLBACK)
BAD_MODEL_STATE = "model_state is one of 'any', 'cannot_run' or 'by_fallback'. Nothing was listed."
MODEL_LIMIT_ON = "model_limit_on"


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


def model_fields(state: Any, fix: Any, access: Mapping[str, Any], offers_the_card: bool = True) -> Dict[str, Any]:
    """What one agent's answer gains: why its model stops it and the fix; or the fallback serving it. The fix's
    words offer the key card only when ``offers_the_card`` (never on a server key's turn)."""
    if state.reason is not None:
        key_card = _key_card_for(state, access)
        fix_words = _fix_words(state, fix, key_card if offers_the_card else None)
        return {MODEL_CANNOT_RUN: {"code": state.reason.code, "reason": state.reason.message,
                                   "fix": fix_words, "key_card": key_card}}
    if state.served_by:
        return {"served_by": state.served_by, "running_through": state.running_through}
    return {}


def read_model_states(db: Any, workspace_id: Any, on_a_keys_turn: bool = False) -> Dict[int, Dict[str, Any]]:
    """Each agent's fields by its id, from one judgement of the workspace and one read of the fixes."""
    from services.agent_model_fix import fixes
    from services.agents_cannot_run import judge_agents

    read, states = judge_agents(db, workspace_id)
    fixed = fixes(db, workspace_id, read, states)
    fields = {state.agent.agent_id: model_fields(state, fixed.get(state.agent.agent_id), read.access,
                                                 not on_a_keys_turn)
              for state in states}
    return {agent_id: told for agent_id, told in fields.items() if told}


async def _states(db: Any, workspace_id: Any) -> Optional[Dict[int, Dict[str, Any]]]:
    """``read_model_states`` (off the event loop), or None when it can't be read: the answer stands either
    way, and says the judgement was not made (``_unread``)."""
    from core.security.surface import server_key_turn

    told_to = (db, workspace_id, True) if server_key_turn() else (db, workspace_id)  # PRD-299: no card offer
    try:
        return await run_in_threadpool(read_model_states, *told_to)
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


def read_limit_on(db: Any, workspace_id: Any) -> bool:
    """Whether the owner limits the workspace to chosen models (``services.model_limit.is_limited``)."""
    from services.model_limit import is_limited

    return is_limited(db, workspace_id)


async def _limit_on(db: Any, workspace_id: Any) -> Dict[str, Any]:
    """``{model_limit_on: ...}`` (off the event loop), or nothing when it can't be read (logged)."""
    try:
        return {MODEL_LIMIT_ON: await run_in_threadpool(read_limit_on, db, workspace_id)}
    except Exception:  # noqa: BLE001 — the listing stands without it
        logger.exception("[agents] could not read whether workspace %s limits its models", workspace_id)
        return {}


def _in_state(agent: Any, wanted: str) -> bool:
    """Whether a listed agent is in the ``model_state`` the call asks for."""
    if wanted == CANNOT_RUN:
        return isinstance(agent, dict) and MODEL_CANNOT_RUN in agent
    if wanted == BY_FALLBACK:
        return isinstance(agent, dict) and bool(agent.get("served_by"))
    return True


async def _listing(db: Any, workspace_id: Any, result: Dict[str, Any], wanted: str) -> Dict[str, Any]:
    """The listing with each agent's model state, kept to ``wanted``, and whether the models are limited."""
    states = await _states(db, workspace_id)
    if states is None:
        return _unread(result) if wanted == ANY else {"success": False, "error": MODEL_STATE_UNREAD_NOTE}
    kept = [one for one in (_told(agent, states) for agent in result["agents"]) if _in_state(one, wanted)]
    counted = {"count": len(kept), MODEL_STATE: wanted} if wanted != ANY else {}
    return {**result, "agents": kept, **counted, **await _limit_on(db, workspace_id)}


def says_if_its_model_runs(handler: Handler) -> Handler:
    """Wrap platform_list_agents or platform_get_agent: each agent says whether its model lets it run, why
    not and the fix, or the provider serving it by the fallback; a listing kept to its ``model_state``."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        from core.auth.scopes import AGENTS_READ
        from core.security.surface import visitor_view

        wanted = (params.get(MODEL_STATE) if isinstance(params, dict) else None) or ANY
        if wanted not in MODEL_STATES:
            return {"success": False, "error": BAD_MODEL_STATE}
        result = await handler(db, workspace_id, params)
        if not isinstance(result, dict) or result.get("success") is not True:
            return result
        # PRD-299 US-103: a server key holding agents:read is told it too: the workspace's own judgement.
        if visitor_view(AGENTS_READ):
            return result if wanted == ANY else {"success": False, "error": MODEL_STATE_UNREAD_NOTE}
        agents, agent = result.get("agents"), result.get("agent")
        if isinstance(agents, list) and agents:
            return await _listing(db, workspace_id, result, wanted)
        if isinstance(agent, dict) and "id" in agent:
            states = await _states(db, workspace_id)
            return _unread(result) if states is None else {**result, "agent": _told(agent, states)}
        return result
    return wrapped


__all__ = ["ANY", "BAD_MODEL_STATE", "BY_FALLBACK", "CANNOT_RUN", "MODEL_LIMIT_ON", "MODEL_STATE", "MODEL_STATES",
           "MODEL_STATE_UNREAD", "MODEL_STATE_UNREAD_NOTE", "NO_FIX", "OUTSIDE_LIMIT_FIX", "model_fields",
           "read_limit_on", "read_model_states", "says_if_its_model_runs"]
