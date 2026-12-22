"""The workspace's default model (PRD-287 D23): the model Auto runs on in that workspace.

There is no setting of its own. It is the route on the workspace's Auto row, as Settings → Orchestrator
shows it (``orchestrator_auto_agent.auto_llm_view``); an Auto row that still follows the install's default
holds that default, since the restamp moves it there (``core.llm.auto_model_sync``). For a workspace whose
Auto row is not seeded yet, it is the model seeding would give Auto: the install's default
(``core.llm.new_agent_model.default_route``).

Read by the Auto save (``api.orchestrator_model_check``: the model Auto holds now), by the owner's limit
(``services.model_limit_changes``: where the agents a limit would stop can be moved), and for a new agent's
model (US-404: ``workspace_new_agent_model_config``, which every create path reads, and an installed agent
whose template's model the workspace cannot call, ``services.agent_install_model``).
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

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


def runs_on_own_model(model_config: Optional[Mapping[str, Any]]) -> bool:
    """Does an agent with this ``model_config`` run on a model of its own? Only when it names BOTH a model id
    and a provider, as the agent factory reads it (``_tier_llm_config``); else it runs on the default."""
    config = model_config if isinstance(model_config, Mapping) else {}
    return bool(config.get(MODEL_ID_KEY) and config.get(PROVIDER_KEY))


def agent_runs_on(model_config: Optional[Mapping[str, Any]], default: Optional[Tuple[str, str]]) -> Tuple[str, str]:
    """The (provider, model id) an agent runs on: its own model when it names both, else ``default`` (the
    install's default route, read once by the caller; ``("", "")`` when the caller has none)."""
    if runs_on_own_model(model_config):
        return str(model_config[PROVIDER_KEY]), str(model_config[MODEL_ID_KEY])
    return default if default is not None else ("", "")


def workspace_new_agent_model_config(db: Session, workspace_id: Any) -> Dict[str, Any]:
    """A fresh ``model_config`` for a new agent of ``workspace_id``: the defaults' sampling settings on the
    workspace's default (``workspace_default_route``). The one source every create path reads (US-404)."""
    return new_agent_model.new_agent_model_config(workspace_default_route(db, workspace_id))


__all__ = ["agent_runs_on", "runs_on_own_model", "workspace_default_route", "workspace_new_agent_model_config"]
