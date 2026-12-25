"""The request bodies of an agent's action switches (``api/composio_agent_features.py``)."""

from typing import List

from pydantic import BaseModel


class FeatureToggleRequest(BaseModel):
    """Request to toggle a feature."""
    action_name: str
    enabled: bool


class BatchFeatureToggleRequest(BaseModel):
    """Request to toggle multiple features."""
    features: List[FeatureToggleRequest]
