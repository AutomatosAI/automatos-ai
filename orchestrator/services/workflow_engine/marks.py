"""How the rest of the platform knows a workflow's Mission from any other. It imports nothing, because core reads it."""
from __future__ import annotations

from typing import Any, Dict, Optional

# The key in a Mission's config, and in the ``planning_data`` of its own card. Only the server writes it (``SERVER_OWNED_MISSION_CONFIG``).
KEY = "workflow"
# The key in the ``input_context`` of a Mission step that a workflow's agent step made.
STEP_KEY = "workflow_step"
# Who the engine is in a Mission's history.
ACTOR = "workflow_engine"
# The ``source_type`` of a ticket that a workflow filed, and of the card that any Mission's step has on the board.
FILED_BY, STEP_CARD = "workflow", "orchestration_task"


def resource(run: Any) -> Dict[str, Any]:
    """The run, as every audit row about it names it."""
    return {"resource_type": "workflow_run", "resource_id": run.id, "resource_name": f"{run.title}: {run.about}"}


def is_workflow_run(mission: Any) -> bool:
    config = getattr(mission, "config", None)
    return isinstance(config, dict) and KEY in config


def run_on(ticket: Any) -> Optional[str]:
    """The id of the workflow's run that this ticket stands for on the board."""
    told = getattr(ticket, "planning_data", None)
    return told.get(KEY) if isinstance(told, dict) else None
