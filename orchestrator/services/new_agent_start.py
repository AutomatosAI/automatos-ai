"""The model a new agent starts on, under the owner's limit (PRD-287 US-401, US-404).

A new agent made through ``POST /api/agents`` or ``POST /api/agents/bulk`` starts on the workspace's default
model (``workspace_default_model``). When the owner's limit is on and that default is off the list, the
agent would be made and could not run: the create is refused with the limit's sentence (422), the check
Auto's create tool makes through the same function (``model_limit.refusal``). With the limit off nothing
is read beyond its switch.
"""
from __future__ import annotations

from typing import Any, Dict

from fastapi import HTTPException
from sqlalchemy.orm import Session

from services import model_limit
from services.model_choice import CONFIG_MODEL_ID, CONFIG_PROVIDER
from services.workspace_default_model import workspace_new_agent_model_config


def new_agent_model_within_limit(db: Session, workspace_id: Any) -> Dict[str, Any]:
    """A fresh ``model_config`` on the workspace's default model; 422 with the limit's sentence when the
    limit is on and that default is off its list."""
    model_config = workspace_new_agent_model_config(db, workspace_id)
    route = (model_config.get(CONFIG_PROVIDER), model_config.get(CONFIG_MODEL_ID))
    outside = model_limit.refusal(db, workspace_id, *route)
    if outside:
        raise HTTPException(status_code=422, detail=outside)
    return model_config


__all__ = ["new_agent_model_within_limit"]
