"""PRD-325 Wave 3: Read-only Auto handlers for Compound Learning tools."""
from __future__ import annotations

from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.pdlc_compound import PdlcCompoundLearning

Params = Dict[str, Any]
Answer = Dict[str, Any]


async def list_compound_learnings(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """List workspace-scoped Compound Learning proposals (strictly read-only)."""
    query = db.query(PdlcCompoundLearning).filter(PdlcCompoundLearning.workspace_id == workspace_id)
    status_filter = str(params.get("status") or "").strip()
    if status_filter:
        query = query.filter(PdlcCompoundLearning.status == status_filter)
    decision_filter = str(params.get("decision") or "").strip()
    if decision_filter:
        query = query.filter(PdlcCompoundLearning.decision == decision_filter)
    raw_limit = params.get("limit")
    if isinstance(raw_limit, bool) or raw_limit is None:
        limit = 50
    else:
        try:
            limit = max(1, min(int(raw_limit), 200))
        except (TypeError, ValueError):
            limit = 50
    rows = query.order_by(PdlcCompoundLearning.created_at.desc()).limit(limit).all()
    items = [r.to_dict() for r in rows]
    return {"success": True, "items": items, "count": len(items)}


async def get_compound_learning(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """Fetch a single workspace-scoped Compound Learning proposal (strictly read-only)."""
    raw_id = str(params.get("learning_id") or "").strip()
    try:
        learning_uuid = UUID(raw_id)
    except (ValueError, TypeError):
        return {"success": False, "error": "Provide a valid UUID for 'learning_id'."}
    row = (
        db.query(PdlcCompoundLearning)
        .filter(
            PdlcCompoundLearning.id == learning_uuid,
            PdlcCompoundLearning.workspace_id == workspace_id,
        )
        .first()
    )
    if row is None:
        return {"success": False, "error": "Compound learning not found in this workspace."}
    return {"success": True, "learning": row.to_dict()}


PDLC_COMPOUND_HANDLERS = {
    "platform_list_compound_learnings": list_compound_learnings,
    "platform_get_compound_learning": get_compound_learning,
}

__all__ = [
    "PDLC_COMPOUND_HANDLERS",
    "get_compound_learning",
    "list_compound_learnings",
]
