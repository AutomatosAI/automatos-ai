"""PRD-299 Wave 4 (socials): the Socials campaign ActionDefinitions.

A campaign is a named set of posts that a person approves post by post or, in series mode, as one series. Five
tools, over the /api/socials/campaigns routes (``handlers_social_campaigns``): list, read, create, change, and put a
post in or out. They act only on campaigns, never on a plan, and none approves, schedules or publishes.
"""
from __future__ import annotations

from .action_registry import ActionDefinition, ActionRegistry

# modules/socials/campaigns.py CAMPAIGN_NAME_MAX_CHARS and APPROVAL_MODES; a campaign's or a post's id is a UUID.
NAME_MAX_CHARS = 200
APPROVAL_MODES = ["per_post", "series"]
ID_MAX_CHARS = 36
TAGS = ["socials", "social media", "campaign", "series", "posts"]


def _campaign_id(description: str) -> dict:
    return {"type": "string", "maxLength": ID_MAX_CHARS, "description": description}


def _name() -> dict:
    return {"type": "string", "minLength": 1, "maxLength": NAME_MAX_CHARS, "description": "The campaign's name."}


def _approval_mode() -> dict:
    return {"type": "string", "enum": APPROVAL_MODES,
            "description": "per_post: a person approves each post; series: a person may approve its posts at once."}


def register_social_campaign_actions(registry: ActionRegistry) -> None:
    """Register the five Socials campaign tools (PRD-299 Wave 4)."""
    _register_reads(registry)
    _register_create_and_update(registry)
    _register_membership(registry)


def _register_reads(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_list_social_campaigns",
        description=(
            "List the workspace's Socials campaigns (named sets of posts), newest first, each with its approval "
            "mode (per_post: post by post, or series: as one series) and how many posts it holds."
        ),
        category="socials",
        parameters={"type": "object", "properties": {}, "required": []},
        permission_level="read",
        tags=TAGS,
        examples=["list our social campaigns", "which Socials campaigns do we have?"],
    ))
    registry.register(ActionDefinition(
        name="platform_get_social_campaign",
        description=(
            "Read one Socials campaign with its posts, oldest first, each with its status and what it still needs."
        ),
        category="socials",
        parameters={"type": "object", "properties": {
            "campaign_id": _campaign_id("The campaign's id (platform_list_social_campaigns lists them)."),
        }, "required": ["campaign_id"]},
        permission_level="read",
        tags=TAGS,
        examples=["show the launch campaign and its posts", "what is in that Socials campaign?"],
    ))


def _register_create_and_update(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_create_social_campaign",
        description=(
            "Create a Socials campaign: a named set of posts, approved post by post unless approval_mode is series. "
            "It starts with no posts; put posts in it with platform_set_social_post_campaign."
        ),
        category="socials",
        parameters={"type": "object", "properties": {"name": _name(), "approval_mode": _approval_mode()},
                    "required": ["name"]},
        permission_level="write",
        requires_confirmation=False,
        tags=TAGS,
        examples=["make a Socials campaign for the spring launch", "start a campaign called Opening week"],
    ))
    registry.register(ActionDefinition(
        name="platform_update_social_campaign",
        description=(
            "Rename a Socials campaign or change its approval mode (per_post or series). What a series approval "
            "already approved stays recorded and approves nothing by itself."
        ),
        category="socials",
        parameters={"type": "object", "properties": {
            "campaign_id": _campaign_id("The campaign's id."), "name": _name(), "approval_mode": _approval_mode(),
        }, "required": ["campaign_id"]},
        permission_level="write",
        requires_confirmation=False,
        tags=TAGS,
        examples=["rename the campaign to Summer launch", "let the launch campaign be approved as a series"],
    ))


def _register_membership(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_set_social_post_campaign",
        description=(
            "Put a Socials post into a campaign (moving it from another), or take it out of its campaign with "
            "campaign_id null. Its approval is untouched: a series approval given before it joined does not "
            "cover it. A post a plan made stays in its plan."
        ),
        category="socials",
        parameters={"type": "object", "properties": {
            "post_id": {"type": "string", "maxLength": ID_MAX_CHARS,
                        "description": "The post's id or a unique prefix of it."},
            "campaign_id": {"type": ["string", "null"], "maxLength": ID_MAX_CHARS,
                            "description": "The campaign to put the post in, or null to take it out of its campaign."},
        }, "required": ["post_id", "campaign_id"]},
        permission_level="write",
        requires_confirmation=False,
        tags=TAGS,
        examples=["add that post to the launch campaign", "take the post out of its campaign"],
    ))


__all__ = ["register_social_campaign_actions"]
