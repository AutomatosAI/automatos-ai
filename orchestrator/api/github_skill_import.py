"""
Skills found in a GitHub repository
===================================

The second half of ``POST /api/admin/plugins/import-github``: every ``SKILL.md`` in
the cloned repository becomes a marketplace skill (``workspace_id`` NULL). Each skill
is saved on its own, so one that cannot be saved never costs the others theirs, and
an answer says "uploaded" or "updated" only for a skill that was committed.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel
from sqlalchemy.orm import Session

from core.models.core import Skill
from modules.agents.services.skill_loader import parse_yaml_frontmatter, scan_for_dangerous_patterns
from modules.agents.services.skill_portability import tag_list

logger = logging.getLogger(__name__)

SKILL_FILE = "SKILL.md"
SAVED = ("uploaded", "updated")
IMPORT_FAILED = "Skill import failed"
SOURCE_MAX_CHARS = Skill.__table__.c.skill_source.type.length
_DIGEST_CHARS = 10


class GitHubImportResult(BaseModel):
    slug: str
    plugin_id: Optional[str] = None
    security_status: Optional[str] = None
    approval_status: Optional[str] = None
    status: str  # "uploaded", "updated", "already_exists", "error"
    error: Optional[str] = None


def source_tag(repo_name: str) -> str:
    """The ``skill_source`` of a repository's skills: ``github:owner/repo``.

    A name too long for the column is cut and ends in a digest of the whole name, so
    two long names that start alike stay two sources.
    """
    tag = f"github:{repo_name}"
    if len(tag) <= SOURCE_MAX_CHARS:
        return tag
    digest = hashlib.sha256(repo_name.encode("utf-8")).hexdigest()[:_DIGEST_CHARS]
    return f"{tag[:SOURCE_MAX_CHARS - _DIGEST_CHARS - 1]}~{digest}"


def import_standalone_skills(repo_dir: Path, repo_name: str, db: Session) -> List[GitHubImportResult]:
    """Import every ``SKILL.md`` under ``repo_dir`` and say what became of each."""
    source = source_tag(repo_name)
    outcomes = [_import_one(path, source, db) for path in repo_dir.rglob(SKILL_FILE)]
    results = _committed([outcome for outcome in outcomes if outcome is not None], db)
    logger.info("Imported %d standalone skills from %s", sum(r.status in SAVED for r in results), repo_name)
    return results


def _import_one(skill_file: Path, source: str, db: Session) -> Optional[GitHubImportResult]:
    """One skill's outcome, or None for a file that does not describe a skill."""
    slug = skill_file.stem
    try:
        content = skill_file.read_text(encoding="utf-8")
        described, body = parse_yaml_frontmatter(content)
        if not described or not described.get("name"):
            logger.warning("Skipping %s: no frontmatter with a 'name'", skill_file)
            return None
        slug = str(described["name"])
        is_safe, dangerous_matches = scan_for_dangerous_patterns(content)
        if not is_safe:
            logger.warning("Skill %s blocked, dangerous patterns: %s", slug, dangerous_matches)
            return GitHubImportResult(slug=slug, status="error", error=f"Security scan failed: {dangerous_matches}")
        # Its own savepoint: a refused row is undone alone, and the next skill still saves.
        with db.begin_nested():
            return _save(described, body, source, db)
    except Exception:  # one skill's failure is its own result; the others go on
        logger.exception("Failed to import skill from %s", skill_file)
        return GitHubImportResult(slug=slug, status="error", error=IMPORT_FAILED)


def _save(described: Dict[str, Any], body: str, source: str, db: Session) -> GitHubImportResult:
    """Update the skill this repository gave before, or add it."""
    name = described["name"]
    skill = db.query(Skill).filter(Skill.name == name, Skill.skill_source == source).first()
    status = "updated" if skill else "uploaded"
    if skill is None:
        skill = Skill(
            name=name,
            skill_type=described.get("skill_type", "custom"),
            category=described.get("category", "general"),
            skill_source=source,
            is_active=True,
        )
        db.add(skill)
    skill.description = described.get("description", "")
    skill.skill_version = described.get("version", "1.0.0")
    skill.prompt_template = body
    skill.tags = tag_list(described.get("tags")) or []
    skill.skill_metadata = described
    skill.workspace_id = None  # marketplace/global
    db.flush()
    return GitHubImportResult(
        slug=name, plugin_id=str(skill.id), security_status="safe", approval_status="approved", status=status,
    )


def _committed(results: List[GitHubImportResult], db: Session) -> List[GitHubImportResult]:
    """``results`` once the skills are committed; the saved ones as errors if they could not be."""
    if not results:
        return results
    try:
        db.commit()
        return results
    except Exception:
        logger.exception("Failed to commit skill imports")
        db.rollback()
        return [
            GitHubImportResult(slug=r.slug, status="error", error=IMPORT_FAILED) if r.status in SAVED else r
            for r in results
        ]
