"""A model's size, read from the row for the server that receives the call (PRD-285 §5.4, §5.5).

Several readers size a call: the context guard, the prompt builder's budget, an agent's output
ceiling, the board's cost estimate. Each used to read ``llm_models`` by name alone, and a name on
your own model server names one server's model: the same name can be another workspace's model, or
the install's, with another window. Here:

- :func:`sizing_row` is the row a reader sizes by: for ``own_server`` the row for the server that
  receives the call (``own_server_models.own_server_row``), for Azure the deployment the workspace
  named for a call on its own key, then the install's row of that name (``own_server_models.deployment_row``,
  PRD-287 US-204), for any other provider, or none, the row
  by name as before, never an ``own_server`` row and never a row a workspace named.
- :func:`route_of` reads what a built ``LLMManager`` already knows (model, provider, workspace, the
  server its key sends to, the output budget of its next call) without a lookup.
- :func:`fitted_threshold` is §5.5 rule 2: the context guard compacts before the request plus the
  answer it asks for plus the margin would pass the window.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional
from uuid import UUID

from core.llm.fit_settings import fit_margin
from core.llm.own_server_models import (
    OWN_SERVER, as_uuid, deployment_row, listed_clause, own_server_row, serving_for_call, workspace_rows_clause,
)
from core.llm.providers import model_is_deployment_name, normalize_slug


def _positive(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def provider_slug(provider: Any) -> Optional[str]:
    """The canonical slug of a provider given as an ``LLMProvider``, a string or None."""
    value = getattr(provider, "value", provider)
    return normalize_slug(value) if isinstance(value, str) else None


def is_own_server(provider: Any) -> bool:
    """Is ``provider`` (an ``LLMProvider``, a slug or an alias) your own model server?"""
    return provider_slug(provider) == OWN_SERVER


def not_own_server_clause():
    """What a read by name alone may return: rows not on your own model server, and no row a workspace
    named (an Azure deployment is one workspace's, PRD-287 US-204)."""
    from sqlalchemy import and_

    from core.models.core import LLMModel

    return and_(LLMModel.serving_provider != OWN_SERVER, LLMModel.workspace_id.is_(None))


def sizing_row(db: Any, model_id: str, provider: Any = None, workspace_id: Any = None,
               own_key: Optional[bool] = None) -> Any:
    """The ``llm_models`` row a reader sizes a call by, or None.

    On ``own_server`` the row for the server that receives a call from ``workspace_id`` (None when
    the model has no row there, or the workspace's key cannot be read). On Azure the deployment
    ``workspace_id`` named, for a call on its own key (``own_key``: the call's ``is_byok``, or when not
    known as the resolver would pick), then the install's row of that name on Azure, else a read by name
    as before (PRD-287 US-204). Otherwise the
    first row with this name that is not on ``own_server`` and that no workspace named: today's read by
    name, which never answers with one server's model or another workspace's deployment.
    """
    if is_own_server(provider):
        return own_server_row(db, model_id, workspace_id)
    named = deployment_row(db, model_id, workspace_id, provider_slug(provider), own_key)
    if named is not None:
        return named
    from core.models.core import LLMModel

    return db.query(LLMModel).filter(LLMModel.model_id == model_id, not_own_server_clause()).first()


def route_row(db: Any, model_id: str, provider: Any = None, workspace_id: Any = None,
              own_key: Optional[bool] = None) -> Any:
    """The row for ``model_id`` on ``provider``'s route, else a row by name that is not on
    ``own_server``. On ``own_server`` only the row for the server that serves ``workspace_id``; on Azure
    the deployment ``workspace_id`` named for a call on its own key, then the install's (``sizing_row``)."""
    slug = provider_slug(provider)
    if slug == OWN_SERVER:
        return own_server_row(db, model_id, workspace_id)
    from core.models.core import LLMModel

    row = None
    if model_is_deployment_name(slug):
        row = deployment_row(db, model_id, workspace_id, slug, own_key)
    elif slug:
        row = db.query(LLMModel).filter(LLMModel.model_id == model_id, LLMModel.serving_provider == slug).first()
    return row if row is not None else sizing_row(db, model_id)


def route_clause(db: Any, provider: Any, workspace_id: Any):
    """The rows a read for ``provider`` may match: that route's rows (on ``own_server`` only the
    rows of the server that serves ``workspace_id``, on Azure only the install's and ``workspace_id``'s
    own), or with no provider every row but ``own_server`` that no workspace named."""
    from sqlalchemy import and_

    from core.models.core import LLMModel

    slug = provider_slug(provider)
    if not slug:
        return not_own_server_clause()
    on_route = LLMModel.serving_provider == slug
    if slug == OWN_SERVER:
        return and_(on_route, listed_clause(db, workspace_id))
    return and_(on_route, workspace_rows_clause(workspace_id)) if model_is_deployment_name(slug) else on_route


# ── what a built manager already knows ──────────────────────────────────────


@dataclass(frozen=True)
class CallRoute:
    """The model a call goes to, and where: read from a built ``LLMManager``, no lookup.

    ``serving`` is the workspace whose own server receives an ``own_server`` call (None: the
    install's). ``output_budget`` is the most the call asks the model to write, or None.
    """

    model: str
    provider: Optional[str]
    workspace_id: Any
    serving: Optional[UUID]
    output_budget: Optional[int]
    own_key: bool = False  # the call runs on the workspace's own key (the manager's ``is_byok``)

    def window_args(self) -> Dict[str, Any]:
        """The keyword arguments ``core.context_guard.get_context_window`` sizes this call with."""
        if self.provider == OWN_SERVER:
            return {"provider": self.provider, "workspace_id": self.workspace_id, "serving": self.serving}
        return {"provider": self.provider, "workspace_id": self.workspace_id, "own_key": self.own_key}


def call_output_budget(llm_manager: Any) -> Optional[int]:
    """The most the manager's next call asks for: its own call budget (``_call_budget``, as
    ``request_max_tokens`` sends it), else its config's ``max_tokens``; capped by the model's own
    maximum (``output_ceiling``). None when the manager says nothing usable."""
    config = getattr(llm_manager, "config", None)
    budget_of_call = getattr(llm_manager, "_call_budget", None)
    budget = budget_of_call() if callable(budget_of_call) else None
    if not _positive(budget):
        budget = getattr(config, "max_tokens", None)
    if not _positive(budget):
        return None
    ceiling = getattr(config, "output_ceiling", None)
    return min(budget, ceiling) if _positive(ceiling) else budget


def route_of(llm_manager: Any) -> Optional[CallRoute]:
    """The route of ``llm_manager``'s next call, or None when it names no model (no manager, or a
    stand-in): the reader then sizes the call as before."""
    config = getattr(llm_manager, "config", None)
    model = getattr(config, "model", None)
    if not isinstance(model, str) or not model:
        return None
    provider = provider_slug(getattr(config, "provider", None))
    tracking = getattr(llm_manager, "_tracking_ctx", None)
    workspace = tracking.get("workspace_id") if isinstance(tracking, dict) else None
    serving = serving_for_call(config, workspace) if provider == OWN_SERVER else None
    own_key = bool(tracking.get("is_byok")) if isinstance(tracking, dict) else False
    return CallRoute(model, provider, as_uuid(workspace) or workspace, serving, call_output_budget(llm_manager),
                     own_key)


def fitted_threshold(context_window: int, tier_threshold: int, route: Optional[CallRoute]) -> int:
    """The context guard's threshold (§5.5 rule 2): the tier's, lowered when the request at the tier
    plus the call's output budget plus the margin would pass the window. With no route or no output
    budget, the tier's, as before."""
    if route is None or not _positive(route.output_budget) or not _positive(context_window):
        return tier_threshold
    room = max(0, context_window - route.output_budget - fit_margin(context_window))
    return min(tier_threshold, room)


__all__ = [
    "CallRoute", "call_output_budget", "fitted_threshold", "is_own_server", "not_own_server_clause",
    "provider_slug", "route_clause", "route_of", "route_row", "sizing_row",
]
