"""Handlers of ``platform_get_skill`` and ``platform_recommend_skills`` (PRD-299 wave 4).

Each reads through ``services/skill_records.py``, the functions ``GET /api/v1/skills/{skill_id}`` and ``POST
/api/v1/skills/recommend`` call. On every turn they read the Marketplace's skills and the workspace's own only: a
skill of another workspace answers as not found, and is never scored. Each parameter is checked against its bounds
before anything is read (``read_bounds``). On a server key's turn a skill's record is the one ``skill_key_view``
gives; every other turn reads the record as built.
"""
from __future__ import annotations

import logging
from typing import Any, Dict
from uuid import UUID

from fastapi.encoders import jsonable_encoder
from sqlalchemy.orm import Session

from modules.tools.discovery import read_bounds as bounds
from modules.tools.discovery.skill_key_view import SKILLS_UNREAD, reads_the_text, record_as_a_key_reads
from services import skill_records

logger = logging.getLogger(__name__)

SKILL_NOT_FOUND = "No skill of the Marketplace or of this workspace has that id."
MAX_SKILL_ID = 2_147_483_647  # skills.id is a Postgres integer
MAX_TASK_CHARS, MAX_TASK_TYPE_CHARS = 4000, 100
MAX_RECOMMENDED, DEFAULT_RECOMMENDED = 20, 5


def _on_a_keys_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _refused(sentence: str) -> Dict[str, Any]:
    return {"success": False, "error": sentence}


def _record(db: Session, workspace_id: UUID, skill: Any, on_a_keys_turn: bool) -> Dict[str, Any]:
    record = jsonable_encoder(skill_records.skill_record(skill))
    tokens = sum(each.get("estimated_tokens") or 0 for each in record.get("files") or [])
    record = {**record, "estimated_tokens": tokens}
    return record_as_a_key_reads(record, reads_the_text(db, workspace_id, skill)) if on_a_keys_turn else record


async def get_skill_record(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """One skill's record and files, when it is a Marketplace skill or one of this workspace's own."""
    on_a_keys_turn = _on_a_keys_turn()
    try:
        skill_id = bounds.whole(params, "skill_id", default=None, low=1, high=MAX_SKILL_ID, strict=on_a_keys_turn)
    except bounds.OutOfBounds as refused:
        return _refused(str(refused))
    if skill_id is None:
        return _refused(bounds.REQUIRED.format(name="skill_id"))
    try:
        skill = skill_records.visible_skill(db, workspace_id, skill_id)
        if skill is None:
            return _refused(SKILL_NOT_FOUND)
        return {"success": True, "skill": _record(db, workspace_id, skill, on_a_keys_turn)}
    except Exception:
        logger.exception("[skills] reading skill %s for workspace %s failed", skill_id, workspace_id)
        return _refused(SKILLS_UNREAD)


async def recommend_skills_for_task(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The Marketplace's active skills and this workspace's own, scored for the task, best first."""
    try:
        task = bounds.words(params, "task_description", max_chars=MAX_TASK_CHARS, required=True)
        task_type = bounds.words(params, "task_type", max_chars=MAX_TASK_TYPE_CHARS)
        limit = bounds.whole(params, "limit", default=DEFAULT_RECOMMENDED, low=1, high=MAX_RECOMMENDED,
                             strict=_on_a_keys_turn())
    except bounds.OutOfBounds as refused:
        return _refused(str(refused))
    try:
        rows = skill_records.recommend_skills(db, workspace_id, task, task_type=task_type, limit=limit)
    except Exception:
        logger.exception("[skills] recommending skills for workspace %s failed", workspace_id)
        return _refused(SKILLS_UNREAD)
    return {"success": True, "recommendations": rows, "count": len(rows)}


__all__ = ["SKILL_NOT_FOUND", "get_skill_record", "recommend_skills_for_task"]
