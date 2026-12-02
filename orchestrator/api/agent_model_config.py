"""The checks PUT /api/agents/{id}/model-config runs before it stores a model_config.

Moved out of api/agent_endpoints.py (19 Oct 2026, over the 800-line file limit) when
the save began refusing a body that names no model: the save replaces the agent's
whole model_config, so a blank model_id would wipe the agent's model past the
catalog and policy checks below. ``checked_model_config`` is the one entry point.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from core.models import Agent


def _refuse_a_deprecated_route(model: Any, model_id: str) -> None:
    """PRD-239 S5: a route the provider no longer offers is refused with the reason;
    saving it would only fail at the first chat turn."""
    if getattr(model, "status", "active") != "deprecated":
        return
    from core.llm import providers as _registry

    _spec = _registry.get_spec(model.serving_provider)
    _route = _spec.label if _spec else (model.serving_provider or "the provider")
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail=f"{getattr(model, 'display_name', None) or model_id} is no longer offered by {_route}. Pick another model.",
    )


def _refuse_a_model_the_policy_bars(db: Session, workspace_id: Any, agent: Agent, model: Any, model_id: str) -> None:
    """PRD-223 W1: policy gate. The Auto agent row is the orchestrator seat;
    quarantined/unapproved models are rejected at write time (the factory
    fail-closes at runtime as the last line)."""
    from core.llm.model_policy import check_model_for_agent

    _is_auto_seat = getattr(agent, "name", "") == "Auto" and bool(getattr(agent, "is_system_agent", False))
    _allowed, _reason = check_model_for_agent(
        db, workspace_id, model_id, orchestrator_seat=_is_auto_seat, provider=model.serving_provider,
    )
    if not _allowed:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=f"Model rejected: {_reason}")


def _refuse_a_change_to_a_model_not_callable(db: Session, workspace_id: Any, agent: Agent, model: Any,
                                             requested_provider: Any) -> None:
    """PRD-287 US-301: a CHANGE to a model this workspace cannot call is refused with the no-key sentence
    (``services.model_choice.change_refusal``). A save that keeps the agent's model is never refused for
    want of a key, so its other settings can still be saved."""
    from services.model_choice import change_refusal, current_route

    sentence = change_refusal(db, workspace_id, model, current=current_route(getattr(agent, "model_config", None)),
                              requested_provider=requested_provider)
    if sentence:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=sentence)


def _unknown_model_sentence(db: Session, workspace_id: Any, model_id: str, provider: Any) -> str:
    """Why a model with no catalogue row is refused. PRD-285: on your own model server, that it has not
    been added to the server that serves this workspace, and where to add it. PRD-287 US-204: on Azure,
    that this workspace has not named the deployment."""
    from core.llm import own_server_models

    return (own_server_models.not_named_sentence(db, model_id, workspace_id, provider)
            or f"Invalid model_id: {model_id}")


def switch_target(db: Session, workspace_id: Any, model_id: str, provider: Any) -> Tuple[Any, Dict[str, Any]]:
    """The model POST /api/agents/{id}/switch-model gives the agent, and its details for the answer.

    With a provider: the route row the workspace may give an agent (``route_for_workspace``), so a
    model on your own model server is the row for the server that serves this workspace (PRD-285
    §5.4), and a model it has not added is refused with where to add it. With a name only: the
    registry's model by name, as before (HTTP 400 when it holds none).
    """
    from core.llm.model_registry import ModelRegistry

    registry = ModelRegistry(db)
    if not provider:
        info = registry.get_model(model_id)
        if not info:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid model_id: {model_id}")
        return info, info.to_dict()
    from api.llm_marketplace import route_for_workspace

    row = route_for_workspace(db, model_id, provider, workspace_id)
    if row is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail=_unknown_model_sentence(db, workspace_id, model_id, provider))
    return row, registry._model_to_info(row).to_dict()


def checked_model_config(db: Session, workspace_id: Any, agent: Agent, model_config: Dict[str, Any]) -> Dict[str, Any]:
    """``model_config`` as the model-config save stores it: a NEW dict on the route
    that serves its model, without a provider-refusal stamp (F141: the catalog just
    vouched for the model, and the form echoes back what it loaded).

    The save replaces the agent's whole model_config, so a body naming no model_id
    is refused (422): it would blank the agent's model, past every check below
    (19 Oct 2026). Any marketplace model, including one only in the OpenRouter
    cache, can be assigned (``_get_or_create_from_cache``); a model on your own model
    server only through its row for the server that serves this workspace (PRD-285,
    ``route_for_workspace``). A change to a model this workspace cannot call is refused
    (PRD-287 US-301); keeping the agent's model never is."""
    model_id = model_config.get("model_id")
    if not model_id:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail="Pick a model for this agent before saving.")
    from api.llm_marketplace import route_for_workspace
    from core.llm.model_refusals import without_refusal

    model = route_for_workspace(db, model_id, model_config.get("provider"), workspace_id)
    if not model:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail=_unknown_model_sentence(db, workspace_id, model_id, model_config.get("provider")))
    _refuse_a_deprecated_route(model, model_id)
    _refuse_a_model_the_policy_bars(db, workspace_id, agent, model, model_id)
    _refuse_a_change_to_a_model_not_callable(db, workspace_id, agent, model, model_config.get("provider"))
    # PRD-236 W1: the stored provider is the ROUTE that serves the row (openrouter /
    # nvidia / openai …), never the vendor: the factory routes to it as tagged.
    return without_refusal({**model_config, "provider": model.serving_provider})
