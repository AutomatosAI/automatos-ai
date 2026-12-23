"""The owner's limit as it stands ("Limit this workspace to chosen models", PRD-287 US-401): whether the
workspace is limited, the models on its list (callable or not), and its default model with whether the list
holds it.

``GET /api/models/limit/models`` gives this with whether its caller may change it, and ``platform_list_llms``
gives it under ``model_limit`` when its call asks (``show_limit``). One function, ``limit_view``, reads it for
both.
"""
from __future__ import annotations

from typing import Any, Dict

from sqlalchemy.orm import Session


def limit_view(db: Session, workspace_id: Any) -> Dict[str, Any]:
    """``{"limited", "models": [{provider, provider_label, model_id, display_name}], "default": {provider,
    model_id, inside}}`` for the workspace, read now."""
    from core.llm.no_key import provider_label
    from services import model_limit
    from services.workspace_default_model import workspace_default_route

    rows = model_limit.listed_rows(db, workspace_id)
    provider, model_id = model_limit.route_of(*workspace_default_route(db, workspace_id))
    listed = {(model.serving_provider, model.model_id) for _row, model in rows}
    return {
        "limited": model_limit.is_limited(db, workspace_id),
        "models": [{"provider": model.serving_provider, "provider_label": provider_label(model.serving_provider),
                    "model_id": model.model_id, "display_name": model.display_name or model.model_id}
                   for _row, model in rows],
        "default": {"provider": provider, "model_id": model_id, "inside": (provider, model_id) in listed},
    }


__all__ = ["limit_view"]
