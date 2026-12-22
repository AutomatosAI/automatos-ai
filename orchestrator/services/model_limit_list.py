"""The owner's list of chosen models: adding to it and taking off it (PRD-287 §4.5 item 5, US-401).

The list is the workspace's ACTIVE ``workspace_models`` rows; these are the only writers of that table that
remain for choosing (PRD-287 §8). A model is named by its route, (provider, model id), and every name in a
request is checked before anything is written: one the catalogue does not hold, one the install lock
bars, one no longer offered, or (to take off) one not on the list, refuses the whole request with a plain
sentence. A model taken off is made inactive, never deleted, so its approval state (PRD-223) is kept.
Every query is scoped to the one workspace.
"""
from __future__ import annotations

from typing import Any, Dict, FrozenSet, Iterable, List, Tuple

from sqlalchemy.orm import Session

from core.llm.model_policy_install import check_install_chat_model
from core.llm.no_key import provider_label
from core.llm.own_server_models import as_uuid
from core.models.core import LLMModel, WorkspaceModel
from services import model_limit

ACTIVE = "active"
NOT_IN_CATALOGUE = "{model} on {provider} is not in the model catalogue, so it cannot be added to the list."
NO_LONGER_OFFERED = "{model} is no longer offered by {provider}, so it cannot be added to the list."
NOT_ON_LIST = "{model} on {provider} is not on this workspace's list."


class ListRequestRefused(ValueError):
    """A name in the request cannot be added or taken off; nothing was written. For the person."""


def _named(provider: str, model_id: str) -> Dict[str, str]:
    return {"model": model_id, "provider": provider_label(provider)}


def _catalogue_row(db: Session, workspace_id: Any, provider: str, model_id: str) -> LLMModel:
    """The catalogue row the workspace may choose for (provider, model id), as the model saves find it
    (``route_for_workspace``: on your own model server or Azure, this workspace's row only)."""
    from api.llm_marketplace import route_for_workspace

    row = route_for_workspace(db, model_id, provider, workspace_id)
    if row is None:
        raise ListRequestRefused(NOT_IN_CATALOGUE.format(**_named(provider, model_id)))
    allowed, sentence = check_install_chat_model(row.serving_provider, row.model_id)
    if not allowed:
        raise ListRequestRefused(sentence)
    if (row.status or ACTIVE) != ACTIVE:
        raise ListRequestRefused(NO_LONGER_OFFERED.format(**_named(row.serving_provider, row.model_id)))
    return row


def rows_to_add(db: Session, workspace_id: Any, routes: Iterable[Tuple[str, str]]) -> List[LLMModel]:
    """The catalogue rows the request names, each once, in its order; the first that cannot be added refuses."""
    rows: Dict[int, LLMModel] = {}
    for provider, model_id in routes:
        row = _catalogue_row(db, workspace_id, provider, model_id)
        rows.setdefault(row.id, row)
    return list(rows.values())


def put_on(db: Session, workspace_id: Any, rows: List[LLMModel]) -> None:
    """Put ``rows`` on the workspace's list, in the session: an inactive row made active, else a new one.
    Nothing is committed."""
    workspace = as_uuid(workspace_id)
    existing = {
        row.model_id: row for row in db.query(WorkspaceModel).filter(
            WorkspaceModel.workspace_id == workspace, WorkspaceModel.model_id.in_([model.id for model in rows]))
    }
    for model in rows:
        if model.id in existing:
            existing[model.id].is_active = True
        else:
            db.add(WorkspaceModel(workspace_id=workspace, model_id=model.id, is_active=True,
                                  source=model_limit.LIST_SOURCE))


def rows_to_take_off(db: Session, workspace_id: Any,
                     routes: Iterable[Tuple[str, str]]) -> Tuple[FrozenSet[int], FrozenSet[model_limit.Route]]:
    """The ``workspace_models`` ids and the routes of the listed models the request names, the list read
    once; a name that is not on the list refuses."""
    listed = {(model.serving_provider, model.model_id): row
              for row, model in model_limit.listed_rows(db, workspace_id)}
    ids, removed = set(), set()
    for provider, model_id in routes:
        route = model_limit.route_of(provider, model_id)
        if route not in listed:
            raise ListRequestRefused(NOT_ON_LIST.format(**_named(route[0], route[1])))
        ids.add(listed[route].id)
        removed.add(route)
    return frozenset(ids), frozenset(removed)


def take_off(db: Session, workspace_id: Any, row_ids: FrozenSet[int]) -> None:
    """Take the rows ``row_ids`` of this workspace off its list (inactive, kept), in the session."""
    if not row_ids:
        return
    (db.query(WorkspaceModel)
     .filter(WorkspaceModel.workspace_id == as_uuid(workspace_id), WorkspaceModel.id.in_(sorted(row_ids)))
     .update({WorkspaceModel.is_active: False}, synchronize_session="fetch"))


__all__ = [
    "ListRequestRefused", "NOT_IN_CATALOGUE", "NOT_ON_LIST", "NO_LONGER_OFFERED", "put_on", "rows_to_add",
    "rows_to_take_off", "take_off",
]
