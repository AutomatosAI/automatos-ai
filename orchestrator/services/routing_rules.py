"""The workspace's active routing rules, as ``GET /api/routing/rules`` and ``platform_list_routing_rules`` read
them: one query, highest priority first, held to the workspace."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session


def rule_entry(rule: Any) -> Dict[str, Any]:
    """One rule as the route gives it."""
    return {
        "id": rule.id,
        "workspace_id": str(rule.workspace_id),
        "source_pattern": rule.source_pattern,
        "intent_keywords": rule.intent_keywords,
        "target_agent_id": rule.target_agent_id,
        "target_workflow_id": rule.target_workflow_id,
        "priority": rule.priority,
        "is_active": rule.is_active,
        "created_at": str(rule.created_at),
    }


def active_rules(db: Session, workspace_id: Any, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """The workspace's active rules, highest priority first (at most ``limit`` when one is given)."""
    from core.models.routing import RoutingRule

    query = (
        db.query(RoutingRule)
        .filter(RoutingRule.workspace_id == workspace_id, RoutingRule.is_active.is_(True))
        .order_by(RoutingRule.priority.desc(), RoutingRule.id)
    )
    rows = query.limit(limit).all() if limit is not None else query.all()
    return [rule_entry(rule) for rule in rows]


__all__ = ["active_rules", "rule_entry"]
