"""The checks PUT /api/workspaces/current/orchestrator runs on Auto's model before it is stored.

Moved out of api/workspaces.py (over the 800-line file limit) when the save began refusing a change to
a model the workspace cannot call (PRD-287 US-301). ``validate_orchestrator_model`` is the one check;
``validate_saved_models`` runs it on each model a save names: Auto's, and the model for dashboards (PRD-300).
"""
from __future__ import annotations

from typing import Any

from fastapi import HTTPException
from sqlalchemy.orm import Session

BAD_REQUEST = 400
UNPROCESSABLE = 422


def validate_saved_models(db: Session, workspace_id: Any, payload: Any) -> None:
    """The checks on each model a save of Auto's settings names. Auto's model (``llm``), then the model for
    dashboards (PRD-300, ``services.dashboards_model_setting``), which is held to the same checks as Auto's: it
    answers in Auto's seat, so the same refusals with the same sentences. A model for dashboards that is not a
    provider and a model is a 400; null ("Same as Auto") is never refused."""
    from services.dashboards_model_setting import DASHBOARDS_MODEL, DashboardsModelInvalid, checked_dashboards_model

    payload = payload if isinstance(payload, dict) else {}
    validate_orchestrator_model(db, workspace_id, payload.get("llm"))
    if DASHBOARDS_MODEL not in payload:
        return
    try:
        pair = checked_dashboards_model(payload[DASHBOARDS_MODEL])
    except DashboardsModelInvalid as exc:
        raise HTTPException(BAD_REQUEST, str(exc)) from None
    validate_orchestrator_model(db, workspace_id, pair)


def validate_orchestrator_model(db: Session, workspace_id: Any, llm_payload: Any) -> None:
    """PRD-223 S0.1: validate the orchestrator model. This route was the
    platform's only model-write path with no validation at all — the door
    the 2026-07-31 quarantine incident walked through. Unknown model → 422;
    model quarantined for the orchestrator seat → 422 with the policy reason;
    a CHANGE to a model outside the owner's limit → 422 with the limit's sentence (PRD-287 US-401);
    a CHANGE to a model this workspace cannot call → 422 with the no-key sentence
    (PRD-287 US-301). A save that keeps Auto's model (the workspace's default, D23) is never refused for
    either."""
    if not (llm_payload and isinstance(llm_payload, dict) and llm_payload.get("model_id")):
        return
    requested_model = str(llm_payload["model_id"]).strip()
    from api.llm_marketplace import route_for_workspace
    from core.llm.model_policy import check_model_for_agent
    from services.model_choice import change_refusal
    from services.workspace_default_model import workspace_default_route

    requested_provider = llm_payload.get("provider")
    # PRD-285: a model on your own model server only through the row for the server serving this workspace
    route = route_for_workspace(db, requested_model, requested_provider, workspace_id) if requested_model else None
    if route is None:
        raise HTTPException(
            UNPROCESSABLE,
            f"Unknown model '{requested_model}' — not found in the model catalog. "
            "Sync the OpenRouter catalog or pick a listed model.",
        )
    allowed, reason = check_model_for_agent(
        db, workspace_id, requested_model, orchestrator_seat=True,
        provider=requested_provider,
    )
    if not allowed:
        raise HTTPException(
            UNPROCESSABLE,
            f"Model rejected for the orchestrator (Auto) role: {reason}. "
            "See Settings → Models.",
        )
    sentence = change_refusal(db, workspace_id, route, current=workspace_default_route(db, workspace_id),
                              requested_provider=requested_provider)
    if sentence:
        raise HTTPException(UNPROCESSABLE, sentence)
