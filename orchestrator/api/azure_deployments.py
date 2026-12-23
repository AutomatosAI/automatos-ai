"""A workspace's named Azure OpenAI deployments (PRD-287 US-204, D13).

On Azure a model is called by the name of the customer's own deployment, so the person names each
deployment and says which model it runs. Four routes under ``/api/marketplace/llm/azure``, beside your
own model server's (``api/own_server_models.py``), acting on the calling workspace's deployments only:

- ``GET    /deployments`` lists the deployments this workspace named;
- ``POST   /deployments`` names one: a catalogue row on the ``azure`` route for this workspace, which is the
  deployment named (the model picker lists it; no ``workspace_models`` row, PRD-287 US-306), its facts borrowed from the catalogue's entry for the model
  it runs (``core/llm/azure_deployments.py``);
- ``PATCH  /deployments/{model_row_id}`` changes which model it runs, its size or its shown name, never
  its name;
- ``DELETE /deployments/{model_row_id}`` removes it, unless an agent of this workspace uses it.

All four need ``workspace:manage``. A deployment is named, changed or removed only while the workspace
calls Azure on its own key, with its "use my key" switch on (``services.provider_access.own_key_slugs``,
the own-key lane of PRD-287 R1): the deployment's name and the model it runs are the resource owner's, and
the install's Azure is never named here. Under an install lock the lock decides, as for your own model
server's routes. The rules of the rows (one name per workspace, another workspace's row never reached,
the agents that use one) are your own model server's, in ``core/llm/own_server_models.py``. Every
refusal carries one plain sentence in ``detail``. Azure's own list of deployments is never read. A
workspace names at most ``MAX_DEPLOYMENTS_PER_WORKSPACE`` deployments, and a shown name, like the name and
the model, may hold no control character.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from uuid import UUID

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
from core.llm import azure_deployments as azure
from core.llm import own_server_models as own
from core.models.core import LLMModel
from services.model_rows_audit import ADDED, CHANGED, REMOVED, record_model
from services.provider_access import callable_providers, own_key_slugs

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/marketplace/llm/azure", tags=["LLM Marketplace"])

MANAGE = "workspace:manage"
MAX_NAME_LENGTH = 255  # ``llm_models.model_id`` and ``display_name``
WORKSPACE_REQUIRED = "Workspace context required"
ACCESS_UNKNOWN = "Whether this workspace has its own Azure OpenAI key could not be checked just now. Try again."


class AzureDeploymentCreate(BaseModel):
    """``POST /deployments``. ``model_id`` is the deployment's name as Azure shows it; ``base_model`` the
    model it runs. A size is taken only when the catalogue has no entry for that model."""

    model_id: str = Field(..., min_length=1, max_length=MAX_NAME_LENGTH)
    base_model: str = Field(..., min_length=1, max_length=azure.MAX_BASE_MODEL_LENGTH)
    context_window: Optional[int] = None
    max_output_tokens: Optional[int] = None
    display_name: Optional[str] = Field(None, max_length=MAX_NAME_LENGTH)


class AzureDeploymentChanges(BaseModel):
    """``PATCH /deployments/{id}``: any of these. ``max_output_tokens: null`` resets it to the default.
    ``model_id`` is accepted only to refuse a new name with a sentence: the name cannot change."""

    model_id: Optional[str] = None
    base_model: Optional[str] = Field(None, min_length=1, max_length=azure.MAX_BASE_MODEL_LENGTH)
    context_window: Optional[int] = None
    max_output_tokens: Optional[int] = None
    display_name: Optional[str] = Field(None, max_length=MAX_NAME_LENGTH)


def _workspace(ctx: RequestContext) -> UUID:
    """The calling workspace; 400 without one."""
    workspace = own.as_uuid(ctx.workspace_id)
    if workspace is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, WORKSPACE_REQUIRED)
    return workspace


def cleaned_or_422(value: Optional[str], required: str) -> str:
    """``value`` stripped; 422 when empty, or when it holds a control character (``name_refusal``)."""
    cleaned = (value or "").strip()
    if not cleaned:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, required)
    refused = own.name_refusal(cleaned)
    if refused:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, refused)
    return cleaned


def _require_own_key(db: Session, workspace: UUID) -> None:
    """409 unless this workspace calls Azure on its own key, switched on and readable on this install
    (``own_key_slugs``: never the install's key, never under a lock or with workspace keys off)."""
    try:
        own_keys = own_key_slugs(db, workspace)
    except Exception as exc:
        logger.exception("Could not tell whether workspace %s has its own Azure OpenAI key", workspace)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, ACCESS_UNKNOWN) from exc
    if azure.AZURE not in own_keys:
        raise HTTPException(status.HTTP_409_CONFLICT, azure.no_own_key_sentence())


def _require_room(db: Session, workspace: UUID) -> None:
    """409 once this workspace has named ``MAX_DEPLOYMENTS_PER_WORKSPACE`` deployments."""
    named = (db.query(LLMModel)
             .filter(LLMModel.serving_provider == azure.AZURE, LLMModel.workspace_id == workspace).count())
    if named >= azure.MAX_DEPLOYMENTS_PER_WORKSPACE:
        raise HTTPException(status.HTTP_409_CONFLICT, azure.TOO_MANY)


def shown_or_422(display_name: Optional[str], model_id: str) -> str:
    """The name a deployment is shown by (``shown_name``); 422 when it holds a control character."""
    refused = own.name_refusal(display_name or "")
    if refused:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, refused)
    return azure.shown_name(display_name, model_id)


def _row_out(db: Session, row: Any, workspace: UUID) -> LLMModelOut:
    """The row as the catalogue sends it (``LLMModelOut``)."""
    return _model_to_out(row, callable_providers(db, workspace))


def _named_row_or_404(db: Session, model_row_id: int, workspace: UUID) -> Any:
    row = own.workspace_row(db, model_row_id, workspace, azure.AZURE)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, azure.NOT_NAMED_HERE)
    return row


def sized_or_422(entry: Any, context_window: Optional[int], max_output_tokens: Optional[int]) -> dict:
    """The size of a deployment (``azure.deployment_size``); 422 when a typed size is refused."""
    size, refused = azure.deployment_size(entry, context_window, max_output_tokens)
    if refused:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, refused)
    return size


def added_values(db: Session, body: AzureDeploymentCreate, model_id: str, base_model: str) -> Dict[str, Any]:
    """The columns a new deployment takes from ``body`` (a workspace's, or the install's, PRD-287 US-307): its
    shown name, and the size and facts borrowed from the model it runs. 422 for a shown name or size refused."""
    shown = shown_or_422(body.display_name, model_id)
    entry = azure.catalogue_entry(db, base_model)
    size = sized_or_422(entry, body.context_window, body.max_output_tokens)
    return azure.deployment_values(base_model, entry, size, shown)


def apply_changes(db: Session, row: Any, body: AzureDeploymentChanges) -> None:
    """Write ``body``'s changes to a deployment's ``row`` (a workspace's, or the install's): which model it
    runs (its facts borrowed again), its size where the catalogue states none, its shown name. Never its
    name (422). Not committed."""
    if body.model_id is not None and body.model_id.strip() != row.model_id:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, own.NAME_FIXED)
    base_model = cleaned_or_422(body.base_model if body.base_model is not None else row.model_family,
                                azure.BASE_MODEL_REQUIRED)
    given = {name: getattr(body, name) for name in ("context_window", "max_output_tokens")
             if name in body.model_fields_set}
    entry = azure.catalogue_entry(db, base_model)
    size = sized_or_422(entry, *azure.size_inputs_for_change(row, base_model, given))
    shown = row.display_name
    if "display_name" in body.model_fields_set:
        shown = shown_or_422(body.display_name, row.model_id)
    for column, value in azure.deployment_values(base_model, entry, size, shown).items():
        setattr(row, column, value)


@router.get("/deployments", response_model=List[LLMModelOut],
            dependencies=[Depends(require_workspace_permission(MANAGE))])
def list_deployments(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> List[LLMModelOut]:
    """The deployments this workspace named, by name; never another workspace's."""
    workspace = _workspace(ctx)
    rows = (db.query(LLMModel)
            .filter(LLMModel.serving_provider == azure.AZURE, LLMModel.workspace_id == workspace)
            .order_by(LLMModel.model_id).all())
    available = callable_providers(db, workspace)
    return [_model_to_out(row, available) for row in rows]


@router.post("/deployments", response_model=LLMModelOut, status_code=status.HTTP_201_CREATED,
             dependencies=[Depends(require_workspace_permission(MANAGE))])
def add_deployment(
    body: AzureDeploymentCreate,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> LLMModelOut:
    """Name a deployment: active, this workspace's (the row is the deployment named), its facts borrowed. A name this
    workspace already named is a 409; another workspace's deployment of the same name is no clash."""
    workspace = _workspace(ctx)
    model_id = cleaned_or_422(body.model_id, azure.NAME_REQUIRED)
    base_model = cleaned_or_422(body.base_model, azure.BASE_MODEL_REQUIRED)
    _enforce_marketplace_model_policy(azure.AZURE, model_id)  # PRD-284's install lock
    _require_own_key(db, workspace)
    taken = own.name_taken_sentence(db, model_id, workspace, azure.AZURE)
    if taken:
        raise HTTPException(status.HTTP_409_CONFLICT, taken)
    _require_room(db, workspace)
    values = added_values(db, body, model_id, base_model)
    try:
        row = own.add_row(db, workspace, azure.new_deployment_fields(model_id, values, workspace))
        record_model(db, workspace, ADDED, row)
        db.commit()
        own.forget_deployment(workspace, azure.AZURE, model_id)  # named now: no "not named" kept
    except IntegrityError as clash:  # another add of this name to this workspace landed first
        db.rollback()
        taken = own.name_taken_sentence(db, model_id, workspace, azure.AZURE)
        raise HTTPException(status.HTTP_409_CONFLICT, taken or own.ALREADY_ADDED.format(model_id=model_id)) from clash
    logger.info("Azure deployment named in workspace %s (row %s)", workspace, row.id)
    return _row_out(db, row, workspace)


@router.patch("/deployments/{model_row_id}", response_model=LLMModelOut,
              dependencies=[Depends(require_workspace_permission(MANAGE))])
def change_deployment(
    model_row_id: int,
    body: AzureDeploymentChanges,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> LLMModelOut:
    """Change a deployment this workspace named: which model it runs (its facts borrowed again), its size
    where the catalogue states none, its shown name. Never its name."""
    workspace = _workspace(ctx)
    _require_own_key(db, workspace)
    row = _named_row_or_404(db, model_row_id, workspace)
    apply_changes(db, row, body)
    record_model(db, workspace, CHANGED, row)
    db.commit()
    own.forget_deployment(workspace, azure.AZURE, row.model_id)  # its window may have changed
    return _row_out(db, row, workspace)


@router.delete("/deployments/{model_row_id}", status_code=status.HTTP_204_NO_CONTENT, response_class=Response,
               dependencies=[Depends(require_workspace_permission(MANAGE))])
def remove_deployment(
    model_row_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Response:
    """Remove a deployment this workspace named, unless one of its agents uses it (the answer names them)."""
    workspace = _workspace(ctx)
    _require_own_key(db, workspace)
    row = _named_row_or_404(db, model_row_id, workspace)
    model_id = row.model_id
    users = own.agents_using(db, workspace, model_id, azure.AZURE)
    if users:
        raise HTTPException(status.HTTP_409_CONFLICT, own.in_use_sentence(model_id, users))
    record_model(db, workspace, REMOVED, row)
    db.delete(row)
    db.commit()
    own.forget_deployment(workspace, azure.AZURE, model_id)
    logger.info("Azure deployment removed from workspace %s (row %s)", workspace, model_row_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


__all__ = ["AzureDeploymentChanges", "AzureDeploymentCreate", "added_values", "apply_changes", "cleaned_or_422",
           "router", "shown_or_422", "sized_or_422"]
