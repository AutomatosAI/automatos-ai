"""What a skill holds, as the Skills page and the Marketplace's skill browse list it: one function for
``GET /api/v1/skills`` and ``GET /api/v1/skills/{skill_id}`` (``api/skills.py``) and for
``platform_browse_marketplace_skills`` (``modules/tools/discovery/handlers_marketplace.py``).

F204 (night 6): a skill made with ``platform_create_workspace_skill`` keeps its SKILL.md in ``prompt_template``
and has no file rows, so the Skills page showed every such skill as "no files, 0 tokens". Its content is its
SKILL.md, listed with its size and tokens.
"""
from __future__ import annotations

from typing import Any, Dict, List

PROMPT_SKILL_FILE = "SKILL.md"
PROMPT_SKILL_LOAD_LEVEL = 2  # the core-content level of GET /skills/{id}/content
CONTENT_SUMMARY_CHARS = 200


def skill_files(skill: Any) -> List[Dict[str, Any]]:
    """The skill's files (path, type, summary, size, tokens, load level): its file rows, else its SKILL.md when
    its prompt holds one; none when it holds neither."""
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


__all__ = ["CONTENT_SUMMARY_CHARS", "PROMPT_SKILL_FILE", "PROMPT_SKILL_LOAD_LEVEL", "skill_files"]
