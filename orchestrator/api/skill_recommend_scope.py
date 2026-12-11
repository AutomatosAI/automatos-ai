"""Which skills the skill recommender (POST /api/v1/skills/recommend) may score.

The shared skills (``workspace_id IS NULL``) and the caller's own workspace's
skills. Another workspace's skills are never scored, so their names and ids
never appear in a recommendation.
"""
from typing import Optional
from uuid import UUID

from sqlalchemy import or_
from sqlalchemy.orm import Query, Session

from core.models import Skill


def recommendable_skills_query(db: Session, workspace_id: Optional[UUID]) -> Query:
    """Return a query for the active skills open to *workspace_id*.

    That is the shared skills plus the workspace's own; with no workspace, the
    shared skills only.
    """
    shared = Skill.workspace_id.is_(None)
    scope = shared if workspace_id is None else or_(shared, Skill.workspace_id == workspace_id)
    return db.query(Skill).filter(Skill.is_active.is_(True), scope)
