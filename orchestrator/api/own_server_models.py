"""The models on a workspace's own model server (PRD-285 §5.4, US-103).

Four routes under ``/api/marketplace/llm/own-server``, acting on the calling workspace's own server
only (the install's models come from ``OWN_MODEL_MODELS`` and nowhere else):

- ``GET  /models/available`` asks the workspace's server for its model list;
- ``POST /models`` adds a model: a catalogue row for this workspace, which is the model added: the
  model picker lists it and its calls run on it (no ``workspace_models`` row, PRD-287 US-306);
- ``PATCH /models/{model_row_id}`` changes its size or abilities, never its name;
- ``DELETE /models/{model_row_id}`` removes it, unless an agent of this workspace uses it.

All four need ``workspace:manage``: the list makes the server call out with the workspace's key.
Every refusal carries one plain sentence in ``detail``; the screens show it as sent. The rows and
the rules live in ``core/llm/own_server_models.py``.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from api.llm_marketplace import (
    LLMModelOut,
    _enforce_marketplace_model_policy,
    _model_to_out,
)
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from core.llm import endpoint_check, key_resolver, own_server_lock
from core.llm import own_server_models as own
from core.llm.byok_endpoint import endpoint_client
from core.llm.own_server_limits import MAX_LISTED_MODELS, check_limits
from core.llm.providers import NO_KEY_PLACEHOLDER
from services.credits.routing import CreditsExhaustedError
from services.model_rows_audit import ADDED, CHANGED, REMOVED, record_model
from services.provider_access import callable_providers

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/marketplace/llm/own-server", tags=["LLM Marketplace"])

MANAGE = "workspace:manage"
LIST_TIMEOUT_SECONDS = 15.0
MAX_NAME_LENGTH = 255
WORKSPACE_REQUIRED = "Workspace context required"
NAME_REQUIRED = "Give the model's name as your server lists it."


class OwnServerModelCreate(BaseModel):
    """``POST /models``. ``max_output_tokens`` left out takes the default (a quarter of the window, at most 4,096)."""

    model_id: str = Field(..., min_length=1, max_length=MAX_NAME_LENGTH)
    context_window: int
    max_output_tokens: Optional[int] = None
    supports_functions: bool = True
    supports_vision: bool = False
    supports_reasoning: bool = False  # it thinks before it answers: a thinking level can reach it
    display_name: Optional[str] = Field(None, max_length=MAX_NAME_LENGTH)


class OwnServerModelChanges(BaseModel):
    """``PATCH /models/{id}``: any of these. ``max_output_tokens: null`` resets it to the default.
    ``model_id`` is accepted only to refuse a new name with a sentence: the name cannot change."""

    model_id: Optional[str] = None
    context_window: Optional[int] = None
    max_output_tokens: Optional[int] = None
    supports_functions: Optional[bool] = None
    supports_vision: Optional[bool] = None
    supports_reasoning: Optional[bool] = None
    display_name: Optional[str] = Field(None, max_length=MAX_NAME_LENGTH)


def _workspace(ctx: RequestContext) -> Any:
    """The calling workspace; 400 without one. Under an install lock on its own model server (PRD-285
    §5.9) every route answers 422 first: the install's list (``OWN_MODEL_MODELS``) is the only list."""
    refused = own_server_lock.models_routes_refusal()
    if refused:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, refused)
    if not ctx.workspace_id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, WORKSPACE_REQUIRED)
    return ctx.workspace_id


def _require_own_server(db: Session, workspace_id: Any) -> None:
    """409 unless this workspace's calls go to its own server, on any edition (PRD-285 §5.12). Under an
    install lock ``serving_workspace`` answers None, so the 409 holds there too."""
    try:
        serving = own.serving_workspace(db, workspace_id)
    except own.ServingServerUnknown as unknown:
        raise HTTPException(status.HTTP_409_CONFLICT, str(unknown)) from unknown
    if serving is None:
        raise HTTPException(status.HTTP_409_CONFLICT, own.NO_SERVER)


def _workspace_server(db: Session, workspace_id: Any) -> Tuple[str, str]:
    """The address and key of this workspace's own server; 409 when it has none, or when its key was refused
    where the edition bills (PRD-287 D26), with the sentence that names the key."""
    _require_own_server(db, workspace_id)
    try:
        resolved = key_resolver.resolve_provider_key(db, own.OWN_SERVER, workspace_id=workspace_id, own_keys_only=True)
    except CreditsExhaustedError as stopped:
        raise HTTPException(status.HTTP_409_CONFLICT, str(stopped)) from stopped
    if resolved is None or not resolved.base_url:
        raise HTTPException(status.HTTP_409_CONFLICT, own.NO_SERVER)
    return resolved.base_url, resolved.api_key or NO_KEY_PLACEHOLDER


def _listed(listed: List[Any], added: set) -> List[Dict[str, Any]]:
    """The server's models as the screen reads them: name, reported window or null, already added. A
    name longer than a model name may be (``MAX_NAME_LENGTH``) is left out: it could never be added."""
    models = []
    for item in listed:
        model_id = getattr(item, "id", None)
        if isinstance(model_id, str) and model_id and len(model_id) <= MAX_NAME_LENGTH:
            models.append({"model_id": model_id, "context_window": own.reported_context_window(item),
                           "added": model_id in added})
    return models


def _row_out(db: Session, row: Any, workspace_id: Any) -> LLMModelOut:
    """The row as the catalogue sends it (``LLMModelOut``)."""
    return _model_to_out(row, callable_providers(db, workspace_id))


def _refuse_a_size(context_window: Any, max_output_tokens: Any) -> None:
    refusal = own.size_refusal(context_window, max_output_tokens)
    if refusal:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, refusal)


def _own_row_or_404(db: Session, model_row_id: int, workspace_id: Any) -> Any:
    row = own.workspace_row(db, model_row_id, workspace_id)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, own.NOT_YOURS)
    return row


@router.get("/models/available", dependencies=[Depends(require_workspace_permission(MANAGE))])
def available_models(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """What the workspace's own server lists, each with the window it reports (else null) and whether
    this workspace has added it. A blocking call to the server: a plain ``def``. It makes the server
    call out with the workspace's key, as the key's Test does, so it needs ``workspace:manage`` too, and
    goes through the pinned client where the edition guards a workspace's endpoint (PRD-285 §5.12), held
    to the check's own limits (counted against this workspace's calls in flight) and closed when the call
    ends. At most ``MAX_LISTED_MODELS`` are listed."""
    workspace_id = _workspace(ctx)
    address, key = _workspace_server(db, workspace_id)
    try:
        with endpoint_client(LIST_TIMEOUT_SECONDS, limits=check_limits(str(workspace_id))) as http_client:
            listed = endpoint_check.list_models_at(address, key, LIST_TIMEOUT_SECONDS, http_client)
    except endpoint_check.KeyCheckFailed as refused:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(refused)) from refused
    return {"host": endpoint_check.address_label(address),
            "models": _listed(listed[:MAX_LISTED_MODELS], own.added_names(db, workspace_id))}


@router.post("/models", response_model=LLMModelOut, status_code=status.HTTP_201_CREATED,
             dependencies=[Depends(require_workspace_permission(MANAGE))])
def add_model(
    body: OwnServerModelCreate,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> LLMModelOut:
    """Add a model on the workspace's own server: free, active, this workspace's: the row is the model
    added (PRD-287 US-306). A row of the name a lock set inactive comes back with these sizes (``own.add_row``)."""
    workspace_id = _workspace(ctx)
    model_id = body.model_id.strip()
    if not model_id:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, NAME_REQUIRED)
    name_refused = own.name_refusal(model_id)
    if name_refused:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, name_refused)
    _enforce_marketplace_model_policy(own.OWN_SERVER, model_id)  # PRD-284's install lock
    _require_own_server(db, workspace_id)
    max_output = body.max_output_tokens
    if max_output is None:
        max_output = own.default_max_output_tokens(body.context_window)
    _refuse_a_size(body.context_window, max_output)
    taken = own.name_taken_sentence(db, model_id, workspace_id)
    if taken:
        raise HTTPException(status.HTTP_409_CONFLICT, taken)
    fields = own.row_fields(model_id, body.context_window, max_output, supports_functions=body.supports_functions,
                            supports_vision=body.supports_vision, supports_reasoning=body.supports_reasoning,
                            display_name=body.display_name,
                            workspace_id=own.as_uuid(workspace_id))
    try:
        row = own.add_row(db, workspace_id, fields)
        record_model(db, workspace_id, ADDED, row)
        db.commit()
    except IntegrityError as clash:  # another add of this name to this workspace landed first
        db.rollback()
        taken = own.name_taken_sentence(db, model_id, workspace_id) or own.ALREADY_ADDED.format(model_id=model_id)
        raise HTTPException(status.HTTP_409_CONFLICT, taken) from clash
    own.forget(workspace_id, model_id)  # a row brought back: nothing remembered from before it
    logger.info("Model added to the own model server of workspace %s (row %s)", workspace_id, row.id)
    return _row_out(db, row, workspace_id)


def _new_sizes(row: Any, body: OwnServerModelChanges) -> Tuple[Any, Any]:
    """The window and the most-it-may-write after ``body``; a ``null`` most-it-may-write is the default."""
    context_window = body.context_window if body.context_window is not None else row.context_window
    if "max_output_tokens" not in body.model_fields_set:
        return context_window, row.max_output_tokens
    if body.max_output_tokens is None:
        return context_window, own.default_max_output_tokens(context_window)
    return context_window, body.max_output_tokens


@router.patch("/models/{model_row_id}", response_model=LLMModelOut,
              dependencies=[Depends(require_workspace_permission(MANAGE))])
def change_model(
    model_row_id: int,
    body: OwnServerModelChanges,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> LLMModelOut:
    """Change a model this workspace added: its size, its abilities, its shown name. Never its name."""
    workspace_id = _workspace(ctx)
    row = _own_row_or_404(db, model_row_id, workspace_id)
    if body.model_id is not None and body.model_id.strip() != row.model_id:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, own.NAME_FIXED)
    context_window, max_output = _new_sizes(row, body)
    _refuse_a_size(context_window, max_output)
    row.context_window, row.max_output_tokens = context_window, max_output
    if body.supports_functions is not None:
        row.supports_functions = body.supports_functions
    if body.supports_vision is not None:
        row.supports_vision = body.supports_vision
    if body.supports_reasoning is not None:
        row.supports_reasoning = body.supports_reasoning
    if "display_name" in body.model_fields_set:
        row.display_name = (body.display_name or "").strip() or row.model_id
    record_model(db, workspace_id, CHANGED, row)
    db.commit()
    own.forget(workspace_id, row.model_id)
    return _row_out(db, row, workspace_id)


@router.delete("/models/{model_row_id}", status_code=status.HTTP_204_NO_CONTENT, response_class=Response,
               dependencies=[Depends(require_workspace_permission(MANAGE))])
def remove_model(
    model_row_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Response:
    """Remove a model this workspace added, unless one of its agents uses it (the answer names them)."""
    workspace_id = _workspace(ctx)
    row = _own_row_or_404(db, model_row_id, workspace_id)
    model_id = row.model_id
    users = own.agents_using(db, workspace_id, model_id)
    if users:
        raise HTTPException(status.HTTP_409_CONFLICT, own.in_use_sentence(model_id, users))
    record_model(db, workspace_id, REMOVED, row)
    db.delete(row)
    db.commit()
    own.forget(workspace_id, model_id)
    logger.info("Model removed from the own model server of workspace %s (row %s)", workspace_id, model_row_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


__all__ = ["OwnServerModelChanges", "OwnServerModelCreate", "router"]
