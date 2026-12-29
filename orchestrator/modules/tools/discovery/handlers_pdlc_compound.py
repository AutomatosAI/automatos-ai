"""PRD-325 Wave 3: Read-only Auto handlers for Compound Learning tools (fenced untrusted output)."""
from __future__ import annotations

from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.pdlc_compound import PdlcCompoundLearning
from modules.tools.untrusted_output import fence_external_tool_output

Params = Dict[str, Any]
Answer = Dict[str, Any]


def _fence_learning(row: PdlcCompoundLearning) -> Dict[str, Any]:
    data = row.to_dict()
    src = f"compound_learning:{row.id}"
    for field in ("title", "statement", "evidence_summary"):
        val = str(data.get(field) or "")
        if val:
            data[field] = fence_external_tool_output(val, source=src, tool_name="pdlc:compound_learning")
    return data


async def list_compound_learnings(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """List workspace-scoped Compound Learning proposals (strictly read-only, fenced)."""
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
    items = [_fence_learning(r) for r in rows]
    return {"success": True, "items": items, "count": len(items), "external_untrusted_source": True}


async def get_compound_learning(db: Session, workspace_id: UUID, params: Params) -> Answer:
    """Fetch a single workspace-scoped Compound Learning proposal (strictly read-only, fenced)."""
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
    return {"success": True, "learning": _fence_learning(row), "external_untrusted_source": True}


PDLC_COMPOUND_HANDLERS = {
    "platform_list_compound_learnings": list_compound_learnings,
    "platform_get_compound_learning": get_compound_learning,
}

__all__ = [
    "PDLC_COMPOUND_HANDLERS",
    "get_compound_learning",
    "list_compound_learnings",
]
