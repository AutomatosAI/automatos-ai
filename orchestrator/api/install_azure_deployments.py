"""Deployments on the install's own Azure OpenAI, named by a system admin (PRD-287 US-307, D29).

Four routes under ``/api/models/azure``, beside the install's other model settings (``/api/models/suggested``,
``/api/models/platform-default``, ``/api/models/policy``), which stay when the Marketplace's LLM routes go:

- ``GET    /deployments`` lists the deployments named on the install's Azure;
- ``POST   /deployments`` names one: an ``llm_models`` row on the ``azure`` route with no workspace, every
  workspace's to choose, its size, price and facts borrowed from the model the admin says it runs;
- ``PATCH  /deployments/{model_row_id}`` changes which model it runs, its size or its shown name, never its
  name;
- ``DELETE /deployments/{model_row_id}`` removes it, unless an agent it serves uses it (the answer counts
  them, and their workspaces, and names none).

All four are for a system admin only (``require_system_admin``, beside ``workspace:manage`` as every model
setting of the install). A deployment is named, changed and removed only while the install can call Azure
itself, on its own key and its own endpoint (otherwise 409), and never under an install lock (422, the lock's
words). The request rules (the name, the shown name, the size, which model it runs, the name that never
changes) are the workspace routes' own (``api/azure_deployments.py``); the rules of the install's rows are in
``core/llm/install_azure_deployments.py``. A workspace's own deployment of the same name is never reached here.
"""
from __future__ import annotations

import logging
from typing import Any, FrozenSet, List

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from api.azure_deployments import (
    AzureDeploymentChanges,
    AzureDeploymentCreate,
    added_values,
    apply_changes,
    cleaned_or_422,
)
from api.llm_marketplace import LLMModelOut, _model_to_out
from api.suggested_models import INSTALL_WIDE
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.llm import azure_deployments as azure
from core.llm import install_azure_deployments as install
from core.llm.model_policy_install import check_install_provider
from services.model_rows_audit import ADDED, CHANGED, REMOVED, record_model

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/models/azure", tags=["models"])


def _who(ctx: RequestContext) -> str:
    user = getattr(ctx, "user", None)
    return str(getattr(user, "id", None) or "unknown")


def _can_call(db: Session) -> bool:
    """Can the install call Azure itself (``install_can_call``); 503 when that cannot be read."""
    try:
        return install.install_can_call(db)
    except Exception as exc:
        logger.exception("Could not tell whether this install can call Azure OpenAI")
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, install.ACCESS_UNKNOWN) from exc


def _require_writable(db: Session) -> None:
    """422 under an install lock (the lock decides: it never allows Azure); 409 while the install cannot
    call Azure itself."""
    allowed, reason = check_install_provider(azure.AZURE)
    if not allowed:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, reason)
    if not _can_call(db):
        raise HTTPException(status.HTTP_409_CONFLICT, install.INSTALL_CANNOT_CALL)


def _callable(db: Session) -> FrozenSet[str]:
    """The providers each row shows callable: Azure while the install can call it, else none."""
    return frozenset({azure.AZURE}) if _can_call(db) else frozenset()


def _row_out(row: Any, available: FrozenSet[str]) -> LLMModelOut:
    """The row as the workspace's deployments are sent (``LLMModelOut``)."""
    return _model_to_out(row, available)


def _install_row_or_404(db: Session, model_row_id: int) -> Any:
    row = install.install_row(db, model_row_id)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, install.NOT_THE_INSTALLS)
    return row


@router.get("/deployments", response_model=List[LLMModelOut], dependencies=INSTALL_WIDE)
def list_install_deployments(db: Session = Depends(get_db)) -> List[LLMModelOut]:
    """The deployments named on the install's Azure, by name; never a workspace's own."""
    available = _callable(db)
    return [_row_out(row, available) for row in install.install_rows(db)]


@router.post("/deployments", response_model=LLMModelOut, status_code=status.HTTP_201_CREATED,
             dependencies=INSTALL_WIDE)
def add_install_deployment(
    body: AzureDeploymentCreate,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> LLMModelOut:
    """Name a deployment on the install's Azure: active, no workspace's, its facts borrowed. A name the
    install already named is a 409; a workspace's deployment of the same name is no clash."""
    model_id = cleaned_or_422(body.model_id, azure.NAME_REQUIRED)
    base_model = cleaned_or_422(body.base_model, azure.BASE_MODEL_REQUIRED)
    _require_writable(db)
    taken = install.name_taken_sentence(db, model_id) or install.room_refusal(db)
    if taken:
        raise HTTPException(status.HTTP_409_CONFLICT, taken)
    values = added_values(db, body, model_id, base_model)
    try:
        row = install.add_install_deployment(db, model_id, values)
        record_model(db, ctx.workspace_id, ADDED, row)
        db.commit()
    except IntegrityError as clash:  # another add of this name landed first
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, install.ALREADY_NAMED.format(model_id=model_id)) from clash
    install.forget_install_deployment(row.model_id)
    logger.info("Azure deployment named on the install (row %s) by user %s", row.id, _who(ctx))
    return _row_out(row, frozenset({azure.AZURE}))


@router.patch("/deployments/{model_row_id}", response_model=LLMModelOut, dependencies=INSTALL_WIDE)
def change_install_deployment(
    model_row_id: int,
    body: AzureDeploymentChanges,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> LLMModelOut:
    """Change a deployment named on the install's Azure: which model it runs (its facts borrowed again),
    its size where the catalogue states none, its shown name. Never its name."""
    _require_writable(db)
    row = _install_row_or_404(db, model_row_id)
    apply_changes(db, row, body)
    record_model(db, ctx.workspace_id, CHANGED, row)
    db.commit()
    install.forget_install_deployment(row.model_id)  # its window may have changed, for every workspace
    logger.info("Azure deployment on the install changed (row %s) by user %s", row.id, _who(ctx))
    return _row_out(row, frozenset({azure.AZURE}))


@router.delete("/deployments/{model_row_id}", status_code=status.HTTP_204_NO_CONTENT, response_class=Response,
               dependencies=INSTALL_WIDE)
def remove_install_deployment(
    model_row_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Response:
    """Remove a deployment named on the install's Azure, unless an agent it serves uses it (409 with how
    many agents, in how many workspaces)."""
    _require_writable(db)
    row = _install_row_or_404(db, model_row_id)
    model_id = row.model_id
    agents, workspaces = install.agents_served(db, model_id)
    if agents:
        raise HTTPException(status.HTTP_409_CONFLICT, install.in_use_sentence(model_id, agents, workspaces))
    record_model(db, ctx.workspace_id, REMOVED, row)
    db.delete(row)
    db.commit()
    install.forget_install_deployment(model_id)
    logger.info("Azure deployment removed from the install (row %s) by user %s", model_row_id, _who(ctx))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


__all__ = ["router"]
