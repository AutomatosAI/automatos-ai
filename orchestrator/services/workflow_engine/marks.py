"""How the rest of the platform knows a workflow's Mission from any other. It imports nothing, because core reads it."""
from __future__ import annotations

from typing import Any

# The key in a Mission's config. Only the server writes it (``SERVER_OWNED_MISSION_CONFIG``).
KEY = "workflow"
# The key in the ``input_context`` of a Mission step that a workflow's agent step made.
STEP_KEY = "workflow_step"
# Who the engine is in a Mission's history.
ACTOR = "workflow_engine"


def is_workflow_run(mission: Any) -> bool:
    config = getattr(mission, "config", None)
    return isinstance(config, dict) and KEY in config
