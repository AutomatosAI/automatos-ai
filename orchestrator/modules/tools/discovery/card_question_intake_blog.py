"""PRD-299 Wave 4: what the approval card says for the onboarding build and for a blog post's status change.

Both wait for the person's click on a person's chat turn (``owner_only.OWNER_ONLY_ACTIONS``):

- ``platform_plan_intake_build``: the business profile the build is drawn from (its company and site), what the
  Mission's goal is drawn from, and that its plan waits for approval like any new Mission;
- ``platform_set_blog_post_status``: the post by its stored title, and its status from and to.

A profile or post the call does not name in this workspace gives no lines (the card is refused before it is
raised, ``subject_targets``).
"""
from __future__ import annotations

from typing import Any, Dict, List

from modules.tools.discovery.card_question_text import change_line, said_line, value_line

PROFILE_LINE = "business profile: {company} ({domain})"
GOAL_LINE = "goal: drawn from the profile: company, sectors, brands, standards, voice notes and goals"
PLAN_LINE = "plan: waits for approval like any new Mission"


def plan_build_lines(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> List[str]:
    """The profile the build is drawn from, its goal's source, and the plan's wait."""
    from modules.intake.wizard_steps import find_profile

    profile = find_profile(db, params.get("profile_id"), workspace_id)
    if profile is None:
        return []
    company = profile.company_name or profile.domain
    return [value_line(PROFILE_LINE.format(company=company, domain=profile.domain)), value_line(GOAL_LINE),
            value_line(PLAN_LINE)]


def post_status_lines(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> List[str]:
    """The post by its stored title, and its status from and to."""
    from modules.tools.discovery.blog_status_key_writes import the_post

    post = the_post(db, workspace_id, params.get("post_id"))
    if post is None:
        return []
    return [said_line("post", post.title), change_line("status", post.status, params.get("status"))]


__all__ = ["plan_build_lines", "post_status_lines"]
