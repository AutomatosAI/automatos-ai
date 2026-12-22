"""PRD-313 US-106: the audit row of a model that somebody names, changes or takes off by hand.

``llm_models`` is not watched as other tables are: a refresh of a provider's catalogue rewrites thousands of
its rows. So the routes that change one of them say so, in the transaction of the change."""
from __future__ import annotations

from typing import Any

from sqlalchemy import inspect
from sqlalchemy.orm import Session

from core.workspaces.audit import AuditService
from core.workspaces.audit_capture import log_is_here

ADDED, CHANGED, REMOVED = "model:added", "model:changed", "model:removed"


def record_model(db: Session, workspace_id: Any, action: str, row: Any) -> None:
    """Call it before the commit. ``workspace_id`` is where the person was: the install's own models are
    nobody's. What changed is named, never a value."""
    if not log_is_here(db):
        return
    state = inspect(row)
    changed = sorted(attr.key for attr in state.attrs if attr.history.has_changes()) if action == CHANGED else []
    db.flush()
    AuditService(db).add(
        workspace_id, None, action, resource_type="model", resource_id=row.id, resource_name=row.model_id,
        details={"provider": row.serving_provider, **({"changed": changed} if changed else {})})


__all__ = ["ADDED", "CHANGED", "REMOVED", "record_model"]
