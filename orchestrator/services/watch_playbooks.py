"""PRD-315 2.25: which Playbook each watched run is of.

A run's page is read under its Playbook, and a watch names only the run, so the Watchlist could not open one.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List

from core.models.core import RecipeExecution
from core.models.watch_enums import WatchTargetType

RUN = WatchTargetType.PLAYBOOK_EXECUTION.value


def with_playbook_ids(db: Any, workspace_id: Any, watches: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``watches`` (``watch_to_dict``'s shape), each one on a Playbook's run with that Playbook's ``playbook_id``:
    None when the run is gone, or is not this workspace's. Other watches come back as they are."""
    listed = list(watches)
    runs = {watch["target_id"] for watch in listed if watch["target_type"] == RUN}
    if not runs:
        return listed
    found = db.query(RecipeExecution.execution_id, RecipeExecution.recipe_id).filter(
        RecipeExecution.workspace_id == workspace_id, RecipeExecution.execution_id.in_(runs)).all()
    playbooks = {row.execution_id: row.recipe_id for row in found}
    return [{**watch, "playbook_id": playbooks.get(watch["target_id"])} if watch["target_type"] == RUN else watch
            for watch in listed]


__all__ = ["with_playbook_ids"]
