"""
Model API Endpoints (PRD-15)
============================

The install's model settings a workspace's screens read: the default route a new agent starts on, the
install-wide model lock (PRD-284), and where each model call goes (PRD-285). Choosing a model reads the
catalogue (``GET /api/marketplace/llm/catalog``, PRD-287 §4.3).

Author: Automatos AI
Date: 2025-10-06
"""

from fastapi import APIRouter, Depends, HTTPException
from typing import Dict, Any
import logging
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.auth.dependencies import RequestContext

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/models", tags=["models"])


@router.get(
    "/platform-default",
    response_model=Dict[str, str],
    dependencies=[Depends(require_workspace_permission("agents:read"))],  # F451: every workspace role
)
def get_platform_default_route(ctx: RequestContext = Depends(get_request_context_hybrid)) -> Dict[str, str]:
    """The model a new agent, and an Auto that follows the platform default, runs on:
    ``{"provider", "model_id"}`` from ``core/llm/new_agent_model.default_route``
    (system_settings orchestrator_llm, set by a platform admin). A member of the
    workspace who may read its agents (``agents:read``, which every workspace role
    holds) may read it: the UI pre-fills new agents and Settings > Orchestrator's Reset
    with it, so no model id is kept in the frontend. A plain ``def``: the settings read is
    a synchronous query, run in the threadpool."""
    from core.llm.new_agent_model import default_route

    provider, model_id = default_route()
    return {"provider": provider, "model_id": model_id}


@router.get(
    "/policy",
    response_model=Dict[str, Any],
    dependencies=[Depends(require_workspace_permission("agents:read"))],
)
def get_install_model_policy(ctx: RequestContext = Depends(get_request_context_hybrid)) -> Dict[str, Any]:
    """PRD-284 US-302: install-wide model lock status for Settings and agent pickers.

    Returns ``{locked, provider, allowed_models, default_model, system_model,
    embedding_model}`` with no secrets. Protected with ``agents:read`` (same as
    ``/platform-default``).

    PRD-285 §5.9: a lock on the install's own model server answers the same shape with the provider
    ``own_server``, plus ``provider_label`` and ``host`` (the server's scheme, host and port), the
    host only for a caller who may read the install's settings (``may_see_install_host``: the local
    edition, or a system admin), else null. A Bedrock lock's answer is unchanged.

    PRD-293 US-216: locked or not, the answer also carries ``workspace_keys_allowed`` (whether a
    workspace may hold model keys of its own here) and ``controls``: for each control the policy can
    lock, ``{locked, reason}``, the reason a sentence naming "the operator" and the rule
    (``core/llm/model_policy_locks.py``). They say what the server already refuses; nothing changes
    what it refuses.
    """
    from core.llm.model_policy_install import current_install_policy, unlocked_policy_dict
    from core.llm.model_policy_locks import lock_facts
    from core.llm.own_server_lock import policy_extras

    policy = current_install_policy()
    facts = lock_facts(policy)
    if policy is None:
        return {**unlocked_policy_dict(), **facts}
    return {**policy.to_public_dict(), **policy_extras(policy, lambda: may_see_install_host(ctx)), **facts}


WHERE_CALLS_GO_UNREADABLE = "Where model calls go could not be read just now. Try again."
WHERE_CALLS_GO_REFUSED = "Where model calls go shows this install's own settings, so only a system admin can see it."


def may_see_install_host(ctx: RequestContext) -> bool:
    """Whether the caller may read the install's own model settings (providers, models, which keys
    are set, the model-server host). They are the operator's: on an edition where the person using
    the app runs the server (``operator_is_user``, the local edition) they are theirs; elsewhere
    only a system admin reads them (``caller_is_admin``, the check ``require_system_admin`` makes)."""
    from core import editions
    from core.auth.roles import caller_is_admin

    if editions.current().operator_is_user:
        return True
    user = getattr(ctx, "user", None)
    return user is not None and caller_is_admin(user)


@router.get(
    "/where-calls-go",
    response_model=Dict[str, Any],
    dependencies=[Depends(require_workspace_permission("agents:read"))],  # as /policy
)
def get_where_calls_go(ctx: RequestContext = Depends(get_request_context_hybrid)) -> Dict[str, Any]:
    """PRD-285 US-203 (§5.11, D-11): each model call that chooses its own provider (the
    orchestrator and system tiers, memory distilling, the decision engine, the spoken model, the
    blog cover image, embeddings, rerank), where it goes now, and whether that is this install's
    own model server (``core/llm/call_map.py``). Names providers and models only: no key, no
    address path, nothing from a workspace's own keys. A plain ``def``: it reads settings and the
    database in the threadpool.
    It lists the install's own settings, so it answers only a caller who may read them
    (``may_see_install_host``: the local edition, or a system admin); anyone else gets a 403."""
    from core.llm.call_map import where_calls_go

    if not may_see_install_host(ctx):
        raise HTTPException(status_code=403, detail=WHERE_CALLS_GO_REFUSED)
    try:
        return where_calls_go()
    except Exception as exc:
        logger.exception("Reading where model calls go failed")
        raise HTTPException(status_code=500, detail=WHERE_CALLS_GO_UNREADABLE) from exc
