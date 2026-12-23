"""PRD-299 Wave 4 (socials): the Socials campaign tools, over what the /api/socials/campaigns routes run.

A campaign is a named set of posts (``modules/socials/campaigns.py``). Five tools:

* ``list_social_campaigns``: the workspace's campaigns, newest first, each with how many posts it holds
  (``GET /api/socials/campaigns``);
* ``get_social_campaign``: one campaign with its posts, oldest first, each as a list row
  (``GET /api/socials/campaigns/{campaign_id}``, ``campaigns.with_posts``);
* ``create_social_campaign`` and ``update_social_campaign``: make one, rename it or change its approval mode
  (``POST`` and ``PATCH``), through ``campaigns.create_campaign`` and ``campaigns.update_campaign``;
* ``set_social_post_campaign``: put a post into a campaign (moving it from another), or with ``campaign_id`` null
  take it out of its campaign (``POST`` and ``DELETE /api/socials/campaigns/{campaign_id}/posts/{post_id}``). Its
  approval is untouched: a series approval given before it joined does not cover it.

On every turn they act only on rows of kind campaign: a plan's id is refused with ``NOT_A_CAMPAIGN``, and a post
a plan made is not moved into or out of a campaign (``IN_A_PLAN``). A server key's turn reads and sets what
``social_campaign_key_rules`` says. With Socials off for the workspace every tool refuses and reads or writes
nothing. None of them approves, schedules or publishes.
"""
from __future__ import annotations

from typing import Any, Dict, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.social_tool_common import actor, closed, refused

CAMPAIGN_ID, POST_ID, NAME, APPROVAL_MODE = "campaign_id", "post_id", "name", "approval_mode"
CHANGES = (NAME, APPROVAL_MODE)
NOT_AN_ID = "campaign_id {ref!r} is not a campaign's id: platform_list_social_campaigns lists them."
NOT_FOUND = "Campaign not found in this workspace: platform_list_social_campaigns lists them."
NOT_A_CAMPAIGN = ("That id names a Socials plan, not a campaign: a plan's posts are made and placed by the plan "
                  "(platform_get_social_plan reads it). Nothing was changed.")
IN_A_PLAN = ("This post was made for a Socials plan, so it stays in its plan: a campaign tool does not move it. "
             "Nothing was changed.")
IN_NO_CAMPAIGN = "This post is in no campaign, so there is nothing to take it out of. Nothing was changed."
NOTHING_TO_CHANGE = "Nothing to change: send name, approval_mode or both."
CREATED = "Created the campaign. Put posts in it with platform_set_social_post_campaign."
CHANGED = "Saved the change to the campaign."
JOINED = ("The post is in the campaign now. Its approval is as it was: a series approval given before it joined "
          "does not cover it.")
LEFT = "The post is in no campaign now. Its approval is as it was."


class _Refused(Exception):
    """A call refused before anything is saved; its message is the answer."""


def _campaign_row(db: Session, workspace_id: UUID, ref: Any) -> Any:
    """The workspace's campaign or plan row ``ref`` names (any kind), or ``_Refused``."""
    from modules.socials import campaigns

    try:
        key = UUID(str(ref))
    except (TypeError, ValueError, AttributeError):
        raise _Refused(NOT_AN_ID.format(ref=ref)) from None
    row = campaigns.get_campaign(db, workspace_id, key)
    if row is None:
        raise _Refused(NOT_FOUND)
    return row


def _campaign(db: Session, workspace_id: UUID, ref: Any) -> Any:
    """The workspace's campaign ``ref`` names, of kind campaign: a plan's id is ``NOT_A_CAMPAIGN``."""
    from modules.socials.campaigns import CAMPAIGN

    row = _campaign_row(db, workspace_id, ref)
    if (row.kind or CAMPAIGN) != CAMPAIGN:
        raise _Refused(NOT_A_CAMPAIGN)
    return row


def _read(db: Session, campaign: Any) -> Dict[str, Any]:
    """The campaign with its posts, as this turn reads them (``social_campaign_key_rules``)."""
    from modules.socials import campaigns
    from modules.tools.discovery.social_campaign_key_rules import campaign_for_this_turn, posts_for_this_turn

    whole = campaigns.with_posts(db, campaign)
    posts = posts_for_this_turn(whole["posts"])
    return {**campaign_for_this_turn(whole), "post_count": len(posts), "posts": posts}


async def list_social_campaigns(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's campaigns (kind campaign), newest first, each with ``post_count``."""
    from modules.socials import campaigns
    from modules.tools.discovery.social_campaign_key_rules import campaign_for_this_turn

    refusal = closed(db, workspace_id)
    if refusal:
        return refusal
    counts = campaigns.post_counts(db, workspace_id)
    rows = [{**campaign_for_this_turn(row.to_dict()), "post_count": counts.get(row.id, 0)}
            for row in campaigns.list_campaigns(db, workspace_id, kind=campaigns.CAMPAIGN)]
    return {"success": True, "campaigns": rows, "total": len(rows)}


async def get_social_campaign(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """One campaign of the workspace with its posts, oldest first, each as a list row."""
    refusal = closed(db, workspace_id)
    if refusal:
        return refusal
    try:
        campaign = _campaign(db, workspace_id, params.get(CAMPAIGN_ID))
    except _Refused as exc:
        return refused(str(exc))
    return {"success": True, "campaign": _read(db, campaign)}


def _saved(db: Session, campaign: Any, message: str) -> Dict[str, Any]:
    db.commit()
    db.refresh(campaign)
    return {"success": True, "campaign": _read(db, campaign), "message": message}


async def create_social_campaign(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """A new campaign with no posts, ``per_post`` unless ``approval_mode`` says series, recorded as made by the
    caller (``social_tool_common.actor``)."""
    from modules.socials import campaigns, service
    from modules.tools.discovery.social_campaign_key_rules import approval_mode_refused

    refusal = closed(db, workspace_id)
    if refusal:
        return refusal
    said = approval_mode_refused(params)
    if said:
        return refused(said)
    try:
        campaign = campaigns.create_campaign(
            db, workspace_id=workspace_id, created_by=actor(params), name=params.get(NAME),
            approval_mode=params.get(APPROVAL_MODE) or campaigns.PER_POST,
        )
    except service.InvalidPost as exc:
        db.rollback()
        return refused(str(exc))
    return _saved(db, campaign, CREATED)


async def update_social_campaign(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Rename a campaign or change its approval mode. The approved set stays: it records what a series approval
    approved, and approves nothing by itself."""
    from modules.socials import campaigns, service
    from modules.tools.discovery.social_campaign_key_rules import approval_mode_refused

    refusal = closed(db, workspace_id)
    if refusal:
        return refusal
    said = approval_mode_refused(params)
    if said:
        return refused(said)
    changes = {name: params[name] for name in CHANGES if params.get(name) is not None}
    try:
        campaign = _campaign(db, workspace_id, params.get(CAMPAIGN_ID))
        if not changes:
            raise _Refused(NOTHING_TO_CHANGE)
        campaigns.update_campaign(campaign, changes)
    except _Refused as exc:
        return refused(str(exc))
    except service.InvalidPost as exc:
        db.rollback()
        return refused(str(exc))
    return _saved(db, campaign, CHANGED)


def _post(db: Session, workspace_id: UUID, ref: Any) -> Any:
    """The post ``ref`` names (its id or a unique prefix), refused when a plan made it, and on a server key's turn
    when it is in a status a key does not change."""
    from modules.socials.campaigns import CAMPAIGN
    from modules.tools.discovery.social_campaign_key_rules import post_refused_to_a_key
    from modules.tools.discovery.social_post_ref import post_named

    post, problem = post_named(db, workspace_id, ref)
    if problem:
        raise _Refused(problem)
    current = _current(db, workspace_id, post)
    if current is not None and (current.kind or CAMPAIGN) != CAMPAIGN:
        raise _Refused(IN_A_PLAN)
    said = post_refused_to_a_key(post)
    if said:
        raise _Refused(said)
    return post


def _current(db: Session, workspace_id: UUID, post: Any) -> Optional[Any]:
    """The campaign or plan the post is in now, or None."""
    from modules.socials import campaigns

    return None if post.campaign_id is None else campaigns.get_campaign(db, workspace_id, post.campaign_id)


def _moved(db: Session, workspace_id: UUID, post: Any, ref: Any) -> str:
    """Put ``post`` into the campaign ``ref`` names, or take it out of its own when ``ref`` is None; the message."""
    from modules.socials import campaigns

    if ref is None:
        current = _current(db, workspace_id, post)
        if current is None:
            raise _Refused(IN_NO_CAMPAIGN)
        campaigns.remove_post(current, post)
        return LEFT
    campaigns.add_post(_campaign(db, workspace_id, ref), post)
    return JOINED


def _template_name(db: Session, post: Any) -> Optional[str]:
    from core.models.core import DocumentTemplate

    if post.template_id is None:
        return None
    row = (db.query(DocumentTemplate.name)
           .filter(DocumentTemplate.id == post.template_id, DocumentTemplate.workspace_id == post.workspace_id)
           .first())
    return row.name if row is not None else None


async def set_social_post_campaign(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """A post into a campaign, or with ``campaign_id`` null out of its campaign; its hash and approval stay."""
    from modules.socials import service
    from modules.tools.discovery.social_post_results import post_view

    refusal = closed(db, workspace_id)
    if refusal:
        return refusal
    try:
        post = _post(db, workspace_id, params.get(POST_ID))
        message = _moved(db, workspace_id, post, params.get(CAMPAIGN_ID))
    except _Refused as exc:
        return refused(str(exc))
    except service.SocialsError as exc:
        db.rollback()
        return refused(str(exc))
    db.commit()
    db.refresh(post)
    campaign_id = str(post.campaign_id) if post.campaign_id else None
    return {"success": True, "post": post_view(post.to_dict(), _template_name(db, post)), "campaign_id": campaign_id,
            "message": message}


__all__ = ["IN_A_PLAN", "IN_NO_CAMPAIGN", "NOTHING_TO_CHANGE", "NOT_AN_ID", "NOT_A_CAMPAIGN", "NOT_FOUND",
           "create_social_campaign", "get_social_campaign", "list_social_campaigns", "set_social_post_campaign",
           "update_social_campaign"]
