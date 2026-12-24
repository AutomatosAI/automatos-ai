"""Store an agent's whole model configuration: what ``PUT /api/agents/{id}/model-config`` and
``platform_set_agent_model_config`` both run once the model config passed its checks
(``api.agent_model_config.checked_model_config``).

``save_model_config`` replaces the agent's ``model_config`` with the checked one and commits.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)


def save_model_config(db: Session, workspace_id: Any, agent: Any, model_config: Dict[str, Any]) -> Dict[str, Any]:
    """Replace ``agent``'s model_config with ``model_config`` (already checked) and commit; the
    model_config as stored."""
    from sqlalchemy.orm import attributes

    agent.model_config = model_config
    attributes.flag_modified(agent, "model_config")
    db.commit()
    logger.info("Updated model config for agent %s of workspace %s: %s", agent.id, workspace_id,
                model_config.get("model_id"))
    return agent.model_config


__all__ = ["save_model_config"]
