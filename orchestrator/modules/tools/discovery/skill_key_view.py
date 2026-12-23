"""PRD-299 wave 4 (skills): what a server key holding ``skills:read`` reads of a skill's record.

``platform_get_skill`` reads a Marketplace skill or one of the workspace's own, on every turn (the route's super
admin reach across workspaces is not in the action). On a server key's turn the record:

- leaves out where the skill sits on the install's server and where it was fetched from (``KEY_NEVER``:
  ``filesystem_path``, ``git_repo_url``, ``git_commit_sha``);
- gives a file's ``content_summary`` (a line of the skill's text) only where ``platform_get_skill_content`` would
  give the key the skill's text: an active skill its workspace owns, or an active Marketplace skill its workspace
  switched on (``reads_the_text``). Elsewhere each file's summary is null.

A read that fails reads ``SKILLS_UNREAD``, never the failure's own text. ``platform_recommend_skills`` needs no view
of its own: its answer is ids, names and scores of the Marketplace's skills and the workspace's own, held to them in
the query on every turn (``services/skill_records.recommend_skills``).

Every other turn reads the record as the handler built it. Pure but for ``reads_the_text``, which reads.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping

KEY_NEVER = ("filesystem_path", "git_repo_url", "git_commit_sha")
SKILLS_UNREAD = "The skills could not be read just now. Try again later."


def record_as_a_key_reads(record: Mapping[str, Any], reads_text: bool) -> Dict[str, Any]:
    """A skill's record as a server key reads it (see the module), in a new dict."""
    files = record.get("files") if isinstance(record.get("files"), list) else []
    seen = [{**dict(each), "content_summary": each.get("content_summary") if reads_text else None}
            for each in files if isinstance(each, Mapping)]
    return {**{name: value for name, value in record.items() if name not in KEY_NEVER}, "files": seen}


def reads_the_text(db: Any, workspace_id: Any, skill: Any) -> bool:
    """Whether ``platform_get_skill_content`` gives this workspace the skill's text: it is active, and the
    workspace owns it or switched the Marketplace skill on."""
    if not skill.is_active:
        return False
    if skill.workspace_id is not None:
        return skill.workspace_id == workspace_id
    from core.models.marketplace_plugins import WorkspaceEnabledSkill

    enabled = (db.query(WorkspaceEnabledSkill.skill_id)
               .filter(WorkspaceEnabledSkill.workspace_id == workspace_id, WorkspaceEnabledSkill.skill_id == skill.id)
               .first())
    return enabled is not None


__all__ = ["KEY_NEVER", "SKILLS_UNREAD", "reads_the_text", "record_as_a_key_reads"]
