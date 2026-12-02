"""A workspace's named Azure OpenAI deployments (PRD-287 US-204, D13).

On Azure a model is called by the name of the customer's own deployment, so the person names each
deployment and says which model it runs. Four routes under ``/api/marketplace/llm/azure``, beside your
own model server's (``api/own_server_models.py``), acting on the calling workspace's deployments only:

- ``GET    /deployments`` lists the deployments this workspace named;
- ``POST   /deployments`` names one: a catalogue row on the ``azure`` route for this workspace, installed
  for it so the agent model picker lists it, its facts borrowed from the catalogue's entry for the model
  it runs (``core/llm/azure_deployments.py``);
- ``PATCH  /deployments/{model_row_id}`` changes which model it runs, its size or its shown name, never
  its name;
- ``DELETE /deployments/{model_row_id}`` removes it, unless an agent of this workspace uses it.

All four need ``workspace:manage``. A deployment is named only for an Azure the workspace can call
(``services.provider_access``), and under an install lock the lock decides, as for your own model
server's routes. The rules of the rows (one name per workspace, another workspace's row never reached,
the agents that use one) are your own model server's, in ``core/llm/own_server_models.py``. Every
refusal carries one plain sentence in ``detail``. Azure's own list of deployments is never read.
"""
from __future__ import annotations

import logging
from typing import Any, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from api.llm_marketplace import (
    LLMModelOut,
    _enforce_marketplace_model_policy,
    _get_installed_ids,
    _model_to_out,
)
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from core.llm import azure_deployments as azure
from core.llm import own_server_models as own
from core.models.core import LLMModel
from services.provider_access import callable_providers, workspace_provider_access

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/marketplace/llm/azure", tags=["LLM Marketplace"])

MANAGE = "workspace:manage"
MAX_NAME_LENGTH = 255  # ``llm_models.model_id`` and ``display_name``
WORKSPACE_REQUIRED = "Workspace context required"
NOT_CALLABLE = "Add your Azure OpenAI key and its endpoint in Settings → Model keys first."
ACCESS_UNKNOWN = "Whether this workspace can call Azure OpenAI could not be checked just now. Try again."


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


def _cleaned(value: Optional[str], required: str) -> str:
    """``value`` stripped; 422 when empty, or when it holds a control character (``name_refusal``)."""
    cleaned = (value or "").strip()
    if not cleaned:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, required)
    refused = own.name_refusal(cleaned)
    if refused:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, refused)
    return cleaned


def _require_callable(db: Session, workspace: UUID) -> None:
    """409 unless this workspace can call Azure now (PRD-287 R1), with the reason's sentence."""
    try:
        access = workspace_provider_access(db, workspace).get(azure.AZURE)
    except Exception as exc:
        logger.exception("Could not tell whether workspace %s can call Azure OpenAI", workspace)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, ACCESS_UNKNOWN) from exc
    if access is None or not access.is_callable:
        raise HTTPException(status.HTTP_409_CONFLICT, (access.message if access else None) or NOT_CALLABLE)


def _row_out(db: Session, row: Any, workspace: UUID) -> LLMModelOut:
    """The row as ``GET /api/marketplace/llm/installed`` sends it."""
    return _model_to_out(row, _get_installed_ids(db, workspace), callable_providers(db, workspace))


def _named_row_or_404(db: Session, model_row_id: int, workspace: UUID) -> Any:
    row = own.workspace_row(db, model_row_id, workspace, azure.AZURE)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, azure.NOT_NAMED_HERE)
    return row


def _sized_or_422(entry: Any, context_window: Optional[int], max_output_tokens: Optional[int]) -> dict:
    size, refused = azure.deployment_size(entry, context_window, max_output_tokens)
    if refused:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, refused)
    return size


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
    installed, available = _get_installed_ids(db, workspace), callable_providers(db, workspace)
    return [_model_to_out(row, installed, available) for row in rows]


@router.post("/deployments", response_model=LLMModelOut, status_code=status.HTTP_201_CREATED,
             dependencies=[Depends(require_workspace_permission(MANAGE))])
def add_deployment(
    body: AzureDeploymentCreate,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> LLMModelOut:
    """Name a deployment: active, this workspace's, installed for it, its facts borrowed. A name this
    workspace already named is a 409; another workspace's deployment of the same name is no clash."""
    workspace = _workspace(ctx)
    model_id = _cleaned(body.model_id, azure.NAME_REQUIRED)
    base_model = _cleaned(body.base_model, azure.BASE_MODEL_REQUIRED)
    _enforce_marketplace_model_policy(azure.AZURE, model_id)  # PRD-284's install lock
    _require_callable(db, workspace)
    taken = own.name_taken_sentence(db, model_id, workspace, azure.AZURE)
    if taken:
        raise HTTPException(status.HTTP_409_CONFLICT, taken)
    entry = azure.catalogue_entry(db, base_model)
    size = _sized_or_422(entry, body.context_window, body.max_output_tokens)
    values = azure.deployment_values(base_model, entry, size, azure.shown_name(body.display_name, model_id))
    try:
        row = own.add_row(db, workspace, azure.new_deployment_fields(model_id, values, workspace))
        db.commit()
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
    row = _named_row_or_404(db, model_row_id, workspace)
    if body.model_id is not None and body.model_id.strip() != row.model_id:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, own.NAME_FIXED)
    base_model = _cleaned(body.base_model if body.base_model is not None else row.model_family,
                          azure.BASE_MODEL_REQUIRED)
    given = {name: getattr(body, name) for name in ("context_window", "max_output_tokens")
             if name in body.model_fields_set}
    entry = azure.catalogue_entry(db, base_model)
    size = _sized_or_422(entry, *azure.size_inputs_for_change(row, base_model, given))
    shown = row.display_name
    if "display_name" in body.model_fields_set:
        shown = azure.shown_name(body.display_name, row.model_id)
    for column, value in azure.deployment_values(base_model, entry, size, shown).items():
        setattr(row, column, value)
    db.commit()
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
    row = _named_row_or_404(db, model_row_id, workspace)
    users = own.agents_using(db, workspace, row.model_id, azure.AZURE)
    if users:
        raise HTTPException(status.HTTP_409_CONFLICT, own.in_use_sentence(row.model_id, users))
    db.delete(row)
    db.commit()
    logger.info("Azure deployment removed from workspace %s (row %s)", workspace, model_row_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


__all__ = ["AzureDeploymentChanges", "AzureDeploymentCreate", "router"]
