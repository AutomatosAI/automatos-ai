"""A skill's record and the skill recommendation, shared by ``api/skills.py`` and the platform actions (PRD-299 wave 4).

- ``skill_files(skill)``: a skill's files as the Skills page lists them: its file rows, or, for a skill kept in its
  prompt with no file rows (F204), its ``SKILL.md`` with its size and estimated tokens;
- ``skill_record(skill)``: the record ``GET /api/v1/skills`` and ``GET /api/v1/skills/{id}`` give, as a plain dict
  (dates as ``datetime``);
- ``skill_visible_in(skill, workspace_id)`` and ``visible_skill(db, workspace_id, skill_id)``: a skill a workspace
  may read is a Marketplace skill (``workspace_id`` null) or one of its own; the route adds a super admin's reach;
- ``recommend_skills(db, workspace_id, ...)``: the active skills scored for a task by how the words of their name,
  description and tags match it, best first. Its query reads the Marketplace's skills and the workspace's own only.

Every function here only reads.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy import or_
from sqlalchemy.orm import Session

from core.models import Skill

# F204 (night 6): a skill made with platform_create_workspace_skill keeps its SKILL.md in prompt_template and has
# no file rows; its content is its SKILL.md, listed with its size and tokens.
PROMPT_SKILL_FILE = "SKILL.md"
PROMPT_SKILL_LOAD_LEVEL = 2  # the core-content level of GET /skills/{id}/content
CONTENT_SUMMARY_CHARS = 200
# The recommendation's scores: a word of the name, of the description, a tag, and the category asked for.
NAME_SCORE, DESCRIPTION_SCORE, TAG_SCORE, CATEGORY_SCORE = 0.5, 0.35, 0.25, 0.2
MAX_CONFIDENCE = 0.99

Row = Dict[str, Any]


def skill_files(skill: Any) -> List[Row]:
    """The skill's files, each ``{file_path, file_type, content_summary, file_size_bytes, estimated_tokens,
    load_level}``."""
    files = [
        {"file_path": f.file_path, "file_type": f.file_type, "content_summary": f.content_summary,
         "file_size_bytes": f.file_size_bytes, "estimated_tokens": f.estimated_tokens, "load_level": f.load_level}
        for f in (getattr(skill, "files", None) or [])
    ]
    body = getattr(skill, "prompt_template", None) or ""
    if files or not body.strip():
        return files
    from modules.agents.services.skill_loader import estimate_tokens

    first_line = body.strip().splitlines()[0]
    return [{"file_path": PROMPT_SKILL_FILE, "file_type": "markdown",
             "content_summary": (skill.description or first_line)[:CONTENT_SUMMARY_CHARS],
             "file_size_bytes": len(body.encode("utf-8")), "estimated_tokens": estimate_tokens(body),
             "load_level": PROMPT_SKILL_LOAD_LEVEL}]


def skill_record(skill: Any) -> Row:
    """The skill's record, the fields of the route's ``EnhancedSkillResponse`` (its token estimate left to the
    caller)."""
    from modules.agents.services.skill_portability import tag_list

    return {
        "id": skill.id, "name": skill.name, "description": skill.description, "skill_type": skill.skill_type,
        "category": getattr(skill, "category", None) or skill.skill_type,  # skill_type when no category is set
        "skill_version": skill.skill_version, "skill_source": skill.skill_source,
        "git_repo_url": skill.git_repo_url, "git_commit_sha": skill.git_commit_sha,
        "filesystem_path": skill.filesystem_path, "tags": tag_list(skill.tags) or [], "is_active": skill.is_active,
        "created_at": skill.created_at, "updated_at": skill.updated_at, "last_sync_at": skill.last_sync_at,
        "files": skill_files(skill),
    }


def skill_visible_in(skill: Any, workspace_id: Any) -> bool:
    """A Marketplace skill (``workspace_id`` null), or one ``workspace_id`` owns."""
    return skill.workspace_id is None or skill.workspace_id == workspace_id


def visible_skill(db: Session, workspace_id: Any, skill_id: int) -> Optional[Skill]:
    """The skill with ``skill_id`` when ``workspace_id`` may read it (``skill_visible_in``), active or not; else
    None."""
    return (db.query(Skill)
            .filter(Skill.id == skill_id, or_(Skill.workspace_id.is_(None), Skill.workspace_id == workspace_id))
            .first())


def _score(skill: Any, words: str, task_type: Optional[str]) -> float:
    from modules.agents.services.skill_portability import tag_list

    name = (skill.name or "").lower()
    description = (skill.description or "").lower()
    tags = [tag.lower() for tag in tag_list(skill.tags) or []]
    score = 0.0
    if name and any(token in words for token in name.split()):
        score += NAME_SCORE
    if description and any(token in words for token in description.split()):
        score += DESCRIPTION_SCORE
    if tags and any(tag in words for tag in tags):
        score += TAG_SCORE
    if task_type and skill.category and skill.category.lower() == task_type.lower():
        score += CATEGORY_SCORE
    return score


def recommend_skills(db: Session, workspace_id: Any, task_description: str, task_type: Optional[str] = None,
                     limit: int = 5) -> List[Row]:
    """The active Marketplace skills and ``workspace_id``'s own, scored for the task (best first, at most
    ``limit``), each ``{skill_id, skill_name, confidence, reasoning}``; a skill that matches nothing is left out."""
    words = (task_description or "").lower()
    query = db.query(Skill).filter(Skill.is_active.is_(True),
                                   or_(Skill.workspace_id.is_(None), Skill.workspace_id == workspace_id))
    if task_type:
        query = query.filter(Skill.category == task_type)
    reasoning = "Matched by name/description/tags{}".format(" and category" if task_type else "")
    results = [{"skill_id": skill.id, "skill_name": skill.name, "confidence": min(MAX_CONFIDENCE, round(score, 2)),
                "reasoning": reasoning}
               for skill in query.all() for score in (_score(skill, words, task_type),) if score > 0]
    results.sort(key=lambda row: row["confidence"], reverse=True)
    return results[: max(1, limit)]


__all__ = ["CONTENT_SUMMARY_CHARS", "PROMPT_SKILL_FILE", "PROMPT_SKILL_LOAD_LEVEL", "recommend_skills",
           "skill_files", "skill_record", "skill_visible_in", "visible_skill"]
