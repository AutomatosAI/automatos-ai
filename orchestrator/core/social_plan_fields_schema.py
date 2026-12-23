"""The input schemas of the Socials plan actions that read and change a plan (PRD-299 Wave 4).

``modules/tools/discovery/actions_social_plans.py`` builds its parameters from here. The limits are the plan
routes' own (``api/socials_plans.py`` ``PlanFields``, ``api/socials_topics.py`` ``TopicFields``), and the routes'
models check every call again in the handler. Like ``core/social_plan_schema.py`` it is stdlib-only and imports
nothing under ``modules``, so the registry build stays light.
"""
from __future__ import annotations

from typing import Any, Dict, List

from core.social_post_schema import POST_FORMATS

# modules/socials/plans.py and modules/socials/campaigns.py: a plan's limits and words.
NAME_MAX_CHARS = 200
GOAL_MAX_CHARS = 1000
AUDIENCE_MAX_CHARS = 500
TIMEZONE_MAX_CHARS = 64
NOTES_MAX_CHARS = 2000
MAX_NEVER_SAY = 50
MAX_CADENCE_ROWS = 20
MAX_ROW_CHANNELS = 10
WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
RHYTHMS = ["daily", "weekly", "monthly"]
LATE_POLICIES = ["skip", "next_slot"]
APPROVAL_MODES = ["per_post", "series"]
PLAN_STATUSES = ["paused", "active", "ended"]
ROW_VISUAL_SOURCES = ["templates", "library", "ai_images", "ai_footage"]
# modules/socials/topics.py: a topic's limits.
TOPIC_TITLE_MAX_CHARS = 200
TOPIC_ANGLE_MAX_CHARS = 1000
TOPIC_MAX_FACTS = 12
UUID_CHARS = 36
SLOT_KEY_MAX_CHARS = 160
CLOCK = {"type": "string", "description": "A time of day, HH:MM, in the plan's timezone."}
DAY = {"type": "string", "enum": WEEKDAYS}

PLAN_ID = {"type": "string", "maxLength": UUID_CHARS,
           "description": "The Socials plan's id (platform_list_social_plans gives each plan's id)."}
TOPIC_ID = {"type": "string", "maxLength": UUID_CHARS,
            "description": "The topic's id (platform_get_social_plan gives each bank topic's id)."}


def _cadence_row() -> Dict[str, Any]:
    """One cadence row: where, what, on which days and at what time the plan posts."""
    return {
        "type": "object",
        "properties": {
            "id": {"type": "string", "maxLength": 32, "description": "The row's id, kept when a row is changed."},
            "channels": {"type": "array", "minItems": 1, "maxItems": MAX_ROW_CHANNELS, "items": {"type": "string"},
                         "description": "The channels the row's posts go to, such as linkedin or instagram."},
            "format": {"type": "string", "enum": POST_FORMATS},
            "length_seconds": {"type": "integer", "description": "A video's length, one the template declares."},
            "template_id": {"type": "string", "description": "The social template the row's posts use."},
            "days": {"type": "array", "minItems": 1, "maxItems": 7, "items": DAY},
            "time": CLOCK,
            "kind": {"type": "string", "enum": ["story"], "description": "story posts the row's image or video as a story."},
            "visual": {"type": "object", "properties": {"source": {"type": "string", "enum": ROW_VISUAL_SOURCES},
                                                        "toolkit": {"type": "string"}},
                       "description": "The row's own visual, over the plan's mix."},
        },
        "required": ["channels", "format", "days", "time"],
    }


def _sources() -> Dict[str, Any]:
    return {
        "type": "object",
        "description": "What research reads: four switches, notes and the never-say list.",
        "properties": {
            "knowledge": {"type": "boolean"}, "deliverables": {"type": "boolean"},
            "website": {"type": "boolean"}, "github": {"type": "boolean"},
            "notes": {"type": "string", "maxLength": NOTES_MAX_CHARS},
            "never_say": {"type": "array", "maxItems": MAX_NEVER_SAY, "items": {"type": "string"}},
        },
    }


def _make() -> Dict[str, Any]:
    return {
        "type": "object",
        "description": "When the plan makes its posts: daily, or a weekly or monthly batch.",
        "properties": {
            "time": CLOCK, "video_days_early": {"type": "integer", "minimum": 0, "maximum": 3},
            "image_days_early": {"type": "integer", "minimum": 0, "maximum": 3},
            "max_per_day": {"type": "integer", "minimum": 1, "maximum": 20},
            "visual_mix": {"type": "object", "description": "Shares of 100 among " + ", ".join(ROW_VISUAL_SOURCES)},
            "rhythm": {"type": "string", "enum": RHYTHMS}, "batch_day": DAY,
            "batch_date": {"type": "integer", "minimum": 1, "maximum": 28}, "remind_at": CLOCK,
        },
    }


def _research() -> Dict[str, Any]:
    return {
        "type": "object",
        "description": "When the plan's weekly research runs.",
        "properties": {
            "enabled": {"type": "boolean"}, "day": DAY, "time": CLOCK,
            "repeat_after_days": {"type": "integer", "minimum": 1, "maximum": 365},
        },
    }


def plan_field_properties() -> Dict[str, Any]:
    """The fields a plan's create and update take, as ``PlanFields`` holds them."""
    return {
        "name": {"type": "string", "minLength": 1, "maxLength": NAME_MAX_CHARS},
        "goal": {"type": "string", "maxLength": GOAL_MAX_CHARS},
        "audience": {"type": "string", "maxLength": AUDIENCE_MAX_CHARS},
        "starts_on": {"type": "string", "format": "date", "description": "The plan's first day (YYYY-MM-DD)."},
        "ends_on": {"type": "string", "format": "date", "description": "The plan's last day (YYYY-MM-DD)."},
        "timezone": {"type": "string", "maxLength": TIMEZONE_MAX_CHARS, "description": "Such as Europe/Lisbon."},
        "cadence": {"type": "array", "maxItems": MAX_CADENCE_ROWS, "items": _cadence_row()},
        "sources": _sources(),
        "make": _make(),
        "research": _research(),
        "late_policy": {"type": "string", "enum": LATE_POLICIES},
        "approval_mode": {"type": "string", "enum": APPROVAL_MODES},
    }


def create_plan_properties() -> Dict[str, Any]:
    return plan_field_properties()


def update_plan_properties() -> Dict[str, Any]:
    return {"plan_id": dict(PLAN_ID), **plan_field_properties()}


def plan_id_properties() -> Dict[str, Any]:
    return {"plan_id": dict(PLAN_ID)}


def plan_status_properties() -> Dict[str, Any]:
    return {"plan_id": dict(PLAN_ID), "status": {"type": "string", "enum": PLAN_STATUSES}}


def slot_move_properties() -> Dict[str, Any]:
    return {
        "plan_id": dict(PLAN_ID),
        "slot_key": {"type": "string", "minLength": 1, "maxLength": SLOT_KEY_MAX_CHARS,
                     "description": "The planned slot's key (platform_get_social_plan_slots)."},
        "to": {"type": ["string", "null"], "format": "date-time",
               "description": "The new time with its timezone, at most 14 days from the slot's own; null puts it back."},
        "skip": {"type": "boolean", "description": "true skips the slot."},
    }


def _fact() -> Dict[str, Any]:
    from core.social_plan_schema import topic_schema

    return topic_schema()["properties"]["facts"]["items"]


def topic_update_properties() -> Dict[str, Any]:
    return {
        "plan_id": dict(PLAN_ID), "topic_id": dict(TOPIC_ID),
        "title": {"type": "string", "maxLength": TOPIC_TITLE_MAX_CHARS},
        "angle": {"type": "string", "maxLength": TOPIC_ANGLE_MAX_CHARS},
        "facts": {"type": "array", "maxItems": TOPIC_MAX_FACTS, "items": _fact()},
        "formats": {"type": "array", "items": {"type": "string", "enum": POST_FORMATS}},
        "pinned_on": {"type": ["string", "null"], "format": "date",
                      "description": "The day the topic is pinned to (YYYY-MM-DD); null unpins it."},
    }


def topic_ref_properties() -> Dict[str, Any]:
    return {"plan_id": dict(PLAN_ID), "topic_id": dict(TOPIC_ID)}


CREATE_REQUIRED: List[str] = ["name", "starts_on", "ends_on", "timezone", "cadence"]


__all__ = ["CREATE_REQUIRED", "PLAN_STATUSES", "create_plan_properties", "plan_field_properties",
           "plan_id_properties", "plan_status_properties", "slot_move_properties", "topic_ref_properties",
           "topic_update_properties", "update_plan_properties"]
