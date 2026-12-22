"""The parts of ``GET /api/workspaces/current/memory-stats`` read from the workspace's short-term memories.

Moved out of api/workspaces.py unchanged, which is over the 800-line file limit. Every query is scoped to
the workspace the route was asked for.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import desc, func
from sqlalchemy.orm import Session

RECENT_LIMIT = 5
PREVIEW_CHARS = 120


def memory_stats_breakdown(db: Session, MemoryShortTerm, workspace_id, total: int):
    """Returns (by_type, by_level, agents_with_memories) for the workspace's short-term memories."""
    by_type = dict(
        db.query(MemoryShortTerm.content_type, func.count(MemoryShortTerm.id))
        .filter(MemoryShortTerm.workspace_id == workspace_id)
        .group_by(MemoryShortTerm.content_type)
        .all()
    )

    promoted = (
        db.query(func.count(MemoryShortTerm.id))
        .filter(
            MemoryShortTerm.workspace_id == workspace_id,
            MemoryShortTerm.promoted_to_l3.is_(True),
        )
        .scalar() or 0
    )
    by_level = {"short_term": total - promoted, "promoted_to_durable": promoted}

    agents_with_memories = (
        db.query(func.count(func.distinct(MemoryShortTerm.agent_id)))
        .filter(
            MemoryShortTerm.workspace_id == workspace_id,
            MemoryShortTerm.agent_id.isnot(None),
        )
        .scalar() or 0
    )
    return by_type, by_level, agents_with_memories


def recent_memories(MemoryShortTerm, base: Any) -> list:
    """The most recent memories (content preview only)."""
    recent_rows = (
        base.order_by(desc(MemoryShortTerm.created_at))
        .limit(RECENT_LIMIT)
        .all()
    )
    recent = []
    for m in recent_rows:
        content_preview = str(m.content)[:PREVIEW_CHARS] if m.content else ""
        recent.append({
            "id": str(m.id),
            "type": m.content_type,
            "level": "promoted_to_durable" if m.promoted_to_l3 else "short_term",
            "preview": content_preview,
            "created_at": m.created_at.isoformat() if m.created_at else None,
        })
    return recent
