"""PRD-320 US-109: platform_list_workflows."""
from __future__ import annotations

from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session

from services.workflow_engine import views

# Where the frontend draws them (frontend/lib/workflow-links.ts).
WORKFLOWS_LINK = "/assignments?tab=workflows"
HOW = ("A person makes a workflow on the Workflows tab of Assignments, from an example or a file, and starts it and approves its "
       "steps there. No tool does any of these.")
MOST_RUNS = 50


async def list_workflows(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    runs = views.runs(db, workspace_id, definition_id=None, is_open=True, limit=MOST_RUNS, offset=0)
    return {
        "success": True, "link": WORKFLOWS_LINK, "how": HOW,
        "workflows": [{"title": one["title"], "version": one["version"], "open_runs": one["open_runs"],
                       "link": f"{WORKFLOWS_LINK}&workflow={one['id']}"} for one in views.workflows(db, workspace_id, archived=False)],
        "open_runs": [{"title": run["title"], "about": run["about"], "state": run["state"], "link": f"{WORKFLOWS_LINK}&run={run['id']}",
                       "waits": [{name: wait[name] for name in ("title", "why", "since")} for wait in run["waits"]]} for run in runs],
    }
