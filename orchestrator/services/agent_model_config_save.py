"""Store an agent's whole model configuration: what ``PUT /api/agents/{id}/model-config`` and
``platform_set_agent_model_config`` both run once the model config passed its checks
(``api.agent_model_config.checked_model_config``).

``save_model_config`` replaces the agent's ``model_config`` with the checked one, commits, and asks the
Knowledge Graph to refresh the workspace's roster (PRD-126). A graph that is not available is skipped: the
save stands.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

ROSTER = "roster"


def _roster_changed(workspace_id: Any, agent: Any) -> None:
    """PRD-126: the Knowledge Graph's roster refreshed for the agent; skipped when the graph is not there."""
    try:
        from modules.knowledge.graph_service import get_graph_service

        get_graph_service().schedule_incremental_update(
            str(workspace_id), [{"type": ROSTER, "path": agent.name, "id": agent.id}],
        )
    except Exception:  # noqa: BLE001 — the save stands without the graph's refresh
        logger.debug("Graph update skipped — service not available")


def save_model_config(db: Session, workspace_id: Any, agent: Any, model_config: Dict[str, Any]) -> Dict[str, Any]:
    """Replace ``agent``'s model_config with ``model_config`` (already checked), commit, and refresh the
    roster; the model_config as stored."""
    from sqlalchemy.orm import attributes

    agent.model_config = model_config
    attributes.flag_modified(agent, "model_config")
    db.commit()
    logger.info("Updated model config for agent %s: %s", agent.id, model_config.get("model_id"))
    _roster_changed(workspace_id, agent)
    return agent.model_config


__all__ = ["save_model_config"]
