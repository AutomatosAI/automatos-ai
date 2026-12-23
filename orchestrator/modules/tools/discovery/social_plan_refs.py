"""PRD-299 Wave 4: the Socials plan, and the topic of its bank, a plan action's call names.

One lookup for the plan actions' handlers (``handlers_social_plans``, ``handlers_social_topics``), their rules for
a server key (``social_plan_key_writes``, ``social_topic_key_writes``) and the cards a person decides on, so each
answers a plan or a topic that is not there in the same words. Every lookup is scoped to the workspace: another
workspace's plan or topic is one that is not found (``plan_store.get_plan``, ``topics.get_topic``).
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
from uuid import UUID

PLAN_NOT_AN_ID = "plan_id {said!r} is not a plan's id: platform_list_social_plans gives each plan's id."
PLAN_NOT_FOUND = "Plan not found in this workspace."
TOPIC_NOT_AN_ID = "topic_id {said!r} is not a topic's id: platform_get_social_plan gives each bank topic's id."
TOPIC_NOT_FOUND = "Topic not found in this plan's content bank."


def failed(error: str, **extra: Any) -> Dict[str, Any]:
    """A refused call's answer."""
    return {"success": False, "error": error, **extra}


def _uuid(said: Any) -> Optional[UUID]:
    try:
        return UUID(str(said).strip())
    except (TypeError, ValueError, AttributeError):
        return None


def opened(db: Any, workspace_id: Any) -> Tuple[Any, Optional[Dict[str, Any]]]:
    """The workspace, or the refusal when Socials is off for it (D1), in the Socials tools' own words."""
    from core.models.workspaces import Workspace
    from modules.socials.settings import socials_off_reason

    workspace = db.get(Workspace, workspace_id)
    reason = socials_off_reason(workspace)
    return (workspace, None) if reason is None else (None, failed(reason, socials_off=True))


def plan_named(db: Any, workspace_id: Any, said: Any) -> Tuple[Any, Optional[str]]:
    """``(plan, None)`` for the workspace's plan ``said`` names, else ``(None, why)``."""
    from modules.socials import plan_store

    key = _uuid(said)
    if key is None:
        return None, PLAN_NOT_AN_ID.format(said=said)
    plan = plan_store.get_plan(db, workspace_id, key)
    return (plan, None) if plan is not None else (None, PLAN_NOT_FOUND)


def topic_named(db: Any, plan: Any, said: Any) -> Tuple[Any, Optional[str]]:
    """``(topic, None)`` for the topic of ``plan``'s bank ``said`` names, else ``(None, why)``."""
    from modules.socials import topics

    key = _uuid(said)
    if key is None:
        return None, TOPIC_NOT_AN_ID.format(said=said)
    try:
        return topics.get_topic(db, plan, key), None
    except topics.TopicNotFound:
        return None, TOPIC_NOT_FOUND


def plan_and_topic(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Tuple[Any, Any, Optional[str]]:
    """``(plan, topic, None)`` for the call's ``plan_id`` and ``topic_id``, else ``(plan or None, None, why)``."""
    plan, problem = plan_named(db, workspace_id, params.get("plan_id"))
    if problem:
        return None, None, problem
    topic, problem = topic_named(db, plan, params.get("topic_id"))
    return plan, topic, problem


__all__ = ["PLAN_NOT_AN_ID", "PLAN_NOT_FOUND", "TOPIC_NOT_AN_ID", "TOPIC_NOT_FOUND", "failed", "opened",
           "plan_and_topic", "plan_named", "topic_named"]
