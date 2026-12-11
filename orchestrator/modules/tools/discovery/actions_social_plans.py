"""Socials plan ActionDefinitions (PRD-299 Wave 4): every Socials plan route, as an action.

Ten actions over a Socials plan and its content bank, beside the research tools of ``actions_socials.py``: list the
plans; read a plan's health and proposals; create, change, pause, resume or end, delete and research a plan; move
one of its planned slots; change or delete one topic of its bank. Their handlers (``handlers_social_plans.py``,
``handlers_social_topics.py``) run what the ``/api/socials/plans`` routes run. None of them approves, schedules or
publishes a post (D6, D14): a plan makes drafts, and a person approves each one. The parameters come from
``core/social_plan_fields_schema.py``, which holds the routes' limits and is stdlib-only.
"""
from core.social_plan_fields_schema import (
    CREATE_REQUIRED,
    create_plan_properties,
    plan_id_properties,
    plan_status_properties,
    slot_move_properties,
    topic_ref_properties,
    topic_update_properties,
    update_plan_properties,
)

from .action_registry import ActionDefinition, ActionRegistry

TAGS = ["socials", "plan", "social media", "content bank"]


def register_social_plan_actions(registry: ActionRegistry) -> None:
    """Register the Socials plan actions (PRD-299 Wave 4)."""
    _register_reads(registry)
    _register_plan_writes(registry)
    _register_status_and_delete(registry)
    _register_research_and_slot(registry)
    _register_topic_writes(registry)


def _register_reads(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_list_social_plans",
        description=(
            "List the workspace's Socials plans, newest first: each plan's id, name, status (active, paused or "
            "ended), goal, audience, dates, timezone, cadence, approval mode and its content bank's counts (topics, "
            "unused). Use it to find a plan's id before reading or changing one."
        ),
        category="socials",
        parameters={"type": "object", "properties": {}, "required": []},
        permission_level="read",
        tags=TAGS,
        examples=["list our Socials plans", "which social media plans do we have?"],
    ))
    registry.register(ActionDefinition(
        name="platform_get_social_plan_insights",
        description=(
            "Read what a Socials plan needs now and what its results suggest: its health items, most pressing "
            "first (the bank running low, a cadence channel not connected, no video this week, a cap close), each "
            "with the one action that fixes it; and the proposals drawn from its posts of the last four weeks (a "
            "better time, a better format, more like the best topic), each with why and the plan change it would "
            "make. Nothing is applied: platform_update_social_plan applies a proposal's changes."
        ),
        category="socials",
        parameters={"type": "object", "properties": plan_id_properties(), "required": ["plan_id"]},
        permission_level="read",
        tags=[*TAGS, "health", "proposals"],
        examples=["how is the Socials plan doing?", "what does the social plan need?"],
    ))


def _register_plan_writes(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_create_social_plan",
        description=(
            "Create an active Socials plan: name, start and end dates, timezone and cadence (each row: channels, "
            "format, days, time, and optionally a template and length) are required; goal, audience, what research "
            "reads (sources: notes, never-say list), when posts are made (make) and when research runs (research) "
            "are optional. The plan then makes draft posts from its content bank on its days, and each post still "
            "waits for a person's approval."
        ),
        category="socials",
        parameters={"type": "object", "properties": create_plan_properties(), "required": list(CREATE_REQUIRED)},
        permission_level="write",
        requires_confirmation=False,
        tags=[*TAGS, "create", "cadence"],
        examples=["save this Socials plan", "create a social media plan for the launch month"],
    ))
    registry.register(ActionDefinition(
        name="platform_update_social_plan",
        description=(
            "Change a Socials plan: send its plan_id and only the fields that change (name, goal, audience, dates, "
            "timezone, cadence, sources, make, research, late_policy, approval_mode), each checked as the Plan page "
            "checks it. An ended plan cannot change. Applies a proposal from platform_get_social_plan_insights by "
            "sending its changes."
        ),
        category="socials",
        parameters={"type": "object", "properties": update_plan_properties(), "required": ["plan_id"]},
        permission_level="write",
        requires_confirmation=False,
        tags=[*TAGS, "update", "cadence"],
        examples=["post on Fridays at nine instead", "apply that proposal to the Socials plan"],
    ))


def _register_status_and_delete(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_set_social_plan_status",
        description=(
            "Pause a Socials plan (status paused: no posts made and no research until resumed; posts already made "
            "stay), resume a paused one (active), or end one for good (ended: it stays readable and makes nothing "
            "more). An ended plan cannot be resumed."
        ),
        category="socials",
        parameters={"type": "object", "properties": plan_status_properties(), "required": ["plan_id", "status"]},
        permission_level="write",
        requires_confirmation=False,
        tags=[*TAGS, "pause", "resume", "end"],
        examples=["pause the Socials plan", "resume the social media plan", "end the launch plan"],
    ))
    registry.register(ActionDefinition(
        name="platform_delete_social_plan",
        description=(
            "Delete a Socials plan and its content bank. The posts it made stay as ordinary posts, unlinked from "
            "it. This cannot be undone; a person confirms it first."
        ),
        category="socials",
        parameters={"type": "object", "properties": plan_id_properties(), "required": ["plan_id"]},
        permission_level="destructive",
        requires_confirmation=True,
        tags=[*TAGS, "delete", "destructive"],
        examples=["delete the old Socials plan"],
    ))


def _register_research_and_slot(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_run_social_plan_research",
        description=(
            "Research a Socials plan now: the workspace's Content bank research Playbook runs for it and adds "
            "topics to its bank. Answers the run's execution id (platform_get_playbook_execution reads it). An "
            "ended plan is not researched."
        ),
        category="socials",
        parameters={"type": "object", "properties": plan_id_properties(), "required": ["plan_id"]},
        permission_level="write",
        requires_confirmation=False,
        tags=[*TAGS, "research"],
        examples=["research the Socials plan again", "find new topics for the content bank"],
    ))
    registry.register(ActionDefinition(
        name="platform_move_social_plan_slot",
        description=(
            "Move one planned slot of a Socials plan to another time (to: at most 14 days from its own), put it "
            "back (to null), or skip it (skip true). The cadence is untouched. A slot whose post is already made "
            "moves with the post, not here. Slot keys come from platform_get_social_plan_slots."
        ),
        category="socials",
        parameters={"type": "object", "properties": slot_move_properties(), "required": ["plan_id", "slot_key"]},
        permission_level="write",
        requires_confirmation=False,
        tags=[*TAGS, "slot", "calendar"],
        examples=["move Friday's slot to Saturday morning", "skip next Monday's post"],
    ))


def _register_topic_writes(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_update_social_topic",
        description=(
            "Change one topic in a Socials plan's content bank: its title, angle, facts (each with its source), "
            "formats, or the day it is pinned to (pinned_on; null unpins). Send only what changes. The bank refuses "
            "a fact without a source, a title it already holds and anything on the plan's never-say list. Topic "
            "ids come from platform_get_social_plan."
        ),
        category="socials",
        parameters={"type": "object", "properties": topic_update_properties(), "required": ["plan_id", "topic_id"]},
        permission_level="write",
        requires_confirmation=False,
        tags=[*TAGS, "topic", "pin"],
        examples=["pin the countdown topic to the launch day", "fix that topic's angle"],
    ))
    registry.register(ActionDefinition(
        name="platform_delete_social_topic",
        description="Delete one topic from a Socials plan's content bank. A person confirms it first.",
        category="socials",
        parameters={"type": "object", "properties": topic_ref_properties(), "required": ["plan_id", "topic_id"]},
        permission_level="destructive",
        requires_confirmation=True,
        tags=[*TAGS, "topic", "delete", "destructive"],
        examples=["remove that topic from the content bank"],
    ))


__all__ = ["register_social_plan_actions"]
