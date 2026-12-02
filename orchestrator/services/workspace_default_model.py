"""The workspace's default model (PRD-287 D23): the model Auto runs on in that workspace.

There is no setting of its own. It is the route on the workspace's Auto row, as Settings → Orchestrator
shows it (``orchestrator_auto_agent.auto_llm_view``); an Auto row that still follows the install's default
holds that default, since the restamp moves it there (``core.llm.auto_model_sync``). For a workspace whose
Auto row is not seeded yet, it is the model seeding would give Auto: the install's default
(``core.llm.new_agent_model.default_route``).

Read by the Auto save (``api.orchestrator_model_check``: the model Auto holds now), by the owner's limit
(``services.model_limit_changes``: where the agents a limit would stop can be moved), and meant for a new
agent's model (US-404).
"""
from __future__ import annotations

from typing import Any, Tuple

from sqlalchemy.orm import Session

from core.llm import new_agent_model
from services.orchestrator_auto_agent import auto_llm_view, auto_row

# The model_config keys that name Auto's route.
PROVIDER_KEY = "provider"
MODEL_ID_KEY = "model_id"


def workspace_default_route(db: Session, workspace_id: Any) -> Tuple[str, str]:
    """(provider, model id) of the workspace's default: the model Auto runs on in ``workspace_id``, or for a
    workspace whose Auto row is not seeded yet, the install's default. One read (the Auto row)."""
    row = auto_row(db, workspace_id)
    if row is None:
        return new_agent_model.default_route()
    view = auto_llm_view(row.model_config or {})
    return view[PROVIDER_KEY], view[MODEL_ID_KEY]


__all__ = ["workspace_default_route"]
