"""The owner's limit: "Limit this workspace to chosen models" (PRD-287 §4.5 item 5, US-401, D2, D21).

One optional switch per workspace, off by default, kept in ``workspaces.settings`` under ``LIMIT_SETTING``
(as ``byok_overrides`` is kept there): no column, no migration, no install setting.

- **Off**, ``workspace_models`` is not read to decide whether a model may be chosen. The reads that were
  there before stay: a row's quarantine still blocks (PRD-223), and the install lock still applies first.
- **On**, a model may be chosen only when the workspace has an ACTIVE ``workspace_models`` row for it:
  that is the list. The first time the switch goes on, the list is the models the workspace had added;
  switching writes no row.

This module holds the switch and the list, and the one rule both are judged by. The catalogue read
(``services.model_catalog_read``) and the two model saves (``services.model_choice``) ask it; Auto's tools
reach it through ``model_choice``; a call reaches it through ``services.model_limit_call``. Every read and
write here is scoped to one workspace.
"""
from __future__ import annotations

from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.orm import Session

from core.llm import providers as registry
from core.llm.no_key import provider_label
from core.llm.own_server_models import as_uuid
from core.models.core import LLMModel, WorkspaceModel
from core.models.workspaces import Workspace

# Where the switch is kept: ``workspaces.settings[LIMIT_SETTING]``, True when on; absent means off.
LIMIT_SETTING = "models_limited"
# ``workspace_models.source`` of a row an owner or admin put on the list.
LIST_SOURCE = "admin"
# Why a model cannot be chosen, or a call cannot run, while the limit is on.
REASON_OUTSIDE_LIMIT = "outside_limit"
OUTSIDE_LIMIT = ("This workspace is limited to chosen models, and {model} on {provider} is not on its list. "
                 "An owner or admin can add it in Settings → Models.")
# The provider an agent's call falls back to when its own provider has no key (PRD-287 R6).
FALLBACK_PROVIDER = "openrouter"

Route = Tuple[str, str]  # (serving provider, model id)


def limited_in(settings: Any) -> bool:
    """Do these ``workspaces.settings`` say the limit is on? Anything but a stored True is off."""
    return isinstance(settings, Mapping) and settings.get(LIMIT_SETTING) is True


def with_limit(settings: Optional[Mapping[str, Any]], limited: bool) -> Dict[str, Any]:
    """A NEW settings dict with the switch set; every other key kept."""
    return {**(settings or {}), LIMIT_SETTING: bool(limited)}


def is_limited(db: Session, workspace_id: Any) -> bool:
    """Is ``workspace_id`` limited to chosen models? One read of its settings; off for no workspace."""
    workspace = as_uuid(workspace_id)
    if workspace is None:
        return False
    row = db.query(Workspace.settings).filter(Workspace.id == workspace).first()
    return limited_in(getattr(row, "settings", None))


def route_of(provider: Optional[str], model_id: Optional[str]) -> Route:
    """(provider, model id) with the provider as the registry names it."""
    return registry.normalize_slug(provider) or (provider or ""), model_id or ""


def listed_clause(workspace_id: Any) -> Any:
    """SQL: the catalogue rows on ``workspace_id``'s list (its active ``workspace_models`` rows), as a
    subquery of the read it narrows, so it adds no statement of its own."""
    listed = select(WorkspaceModel.model_id).where(
        WorkspaceModel.workspace_id == as_uuid(workspace_id), WorkspaceModel.is_active.is_(True))
    return LLMModel.id.in_(listed)


def listed_rows(db: Session, workspace_id: Any) -> List[Tuple[WorkspaceModel, LLMModel]]:
    """The list: ``workspace_id``'s active rows with their catalogue rows, in one query, by provider and name."""
    workspace = as_uuid(workspace_id)
    if workspace is None:
        return []
    return (
        db.query(WorkspaceModel, LLMModel)
        .join(LLMModel, WorkspaceModel.model_id == LLMModel.id)
        .filter(WorkspaceModel.workspace_id == workspace, WorkspaceModel.is_active.is_(True))
        .order_by(LLMModel.serving_provider, LLMModel.display_name, LLMModel.id)
        .all()
    )


def listed_routes(db: Session, workspace_id: Any) -> FrozenSet[Route]:
    """The (provider, model id) of every model on ``workspace_id``'s list, in one query."""
    workspace = as_uuid(workspace_id)
    if workspace is None:
        return frozenset()
    rows = (
        db.query(LLMModel.serving_provider, LLMModel.model_id)
        .join(WorkspaceModel, WorkspaceModel.model_id == LLMModel.id)
        .filter(WorkspaceModel.workspace_id == workspace, WorkspaceModel.is_active.is_(True))
        .all()
    )
    return frozenset((row.serving_provider, row.model_id) for row in rows)


def allowed_routes(listed: FrozenSet[Route]) -> FrozenSet[Route]:
    """The routes a call may take for the models on the list: each listed route, and the route an agent on it
    falls back to through OpenRouter when its own provider has no key (R6; ``providers.openrouter_model_id``,
    the factory's own rule). A model without an OpenRouter name adds nothing."""
    fallbacks = {(FALLBACK_PROVIDER, registry.openrouter_model_id(provider, model_id))
                 for provider, model_id in listed if provider != FALLBACK_PROVIDER}
    return frozenset(listed) | frozenset(route for route in fallbacks if "/" in route[1])


def allows(allowed: FrozenSet[Route], provider: Optional[str], model_id: Optional[str]) -> bool:
    """Is a model on (provider, model id) inside the limit whose routes are ``allowed``?"""
    return route_of(provider, model_id) in allowed


def outside_limit_sentence(provider: Optional[str], model_id: Optional[str]) -> str:
    """Why a model outside the limit cannot be chosen, or run: the limit, the model, and the way out."""
    return OUTSIDE_LIMIT.format(model=model_id or "this model", provider=provider_label(provider))


def on_the_list(db: Session, workspace_id: Any, provider: Optional[str], model_id: Optional[str]) -> bool:
    """Does ``workspace_id`` have an active row for the model on (provider, model id)? One query."""
    slug, name = route_of(provider, model_id)
    found = (
        db.query(WorkspaceModel.id)
        .join(LLMModel, WorkspaceModel.model_id == LLMModel.id)
        .filter(WorkspaceModel.workspace_id == as_uuid(workspace_id), WorkspaceModel.is_active.is_(True),
                LLMModel.serving_provider == slug, LLMModel.model_id == name)
        .first()
    )
    return found is not None


def refusal(db: Session, workspace_id: Any, provider: Optional[str], model_id: Optional[str]) -> Optional[str]:
    """The sentence a model on (provider, model id) is refused with because the limit is on and it is not
    on the list, or None. With the limit off it reads the switch only: never ``workspace_models``."""
    if not is_limited(db, workspace_id):
        return None
    if on_the_list(db, workspace_id, provider, model_id):
        return None
    return outside_limit_sentence(provider, model_id)


__all__ = [
    "FALLBACK_PROVIDER", "LIMIT_SETTING", "LIST_SOURCE", "OUTSIDE_LIMIT", "REASON_OUTSIDE_LIMIT", "Route",
    "allowed_routes", "allows", "is_limited", "limited_in", "listed_clause", "listed_routes", "listed_rows",
    "on_the_list", "outside_limit_sentence", "refusal", "route_of", "with_limit",
]
