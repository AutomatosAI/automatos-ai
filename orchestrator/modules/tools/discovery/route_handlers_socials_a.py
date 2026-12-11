"""PRD-299 Wave 4 (part socials-a): the handlers of the Socials plan actions, by action name.

Merged into the platform executor's handler table. Each handler is the one that runs for every caller; a server
key's call is held to its rule inside it (``social_plan_key_writes``, ``social_topic_key_writes``).
``platform_get_social_plan`` keeps its entry in the table (``handlers_socials.get_social_plan``, which reads the
plan through ``handlers_social_plans``).
"""
from __future__ import annotations

from typing import Callable, Dict

from modules.tools.discovery.handlers_social_plans import (
    create_social_plan,
    delete_social_plan,
    get_social_plan_insights,
    list_social_plans,
    move_social_plan_slot,
    run_social_plan_research,
    set_social_plan_status,
    update_social_plan,
)
from modules.tools.discovery.handlers_social_topics import delete_social_topic, update_social_topic

HANDLERS: Dict[str, Callable] = {
    "platform_list_social_plans": list_social_plans,
    "platform_get_social_plan_insights": get_social_plan_insights,
    "platform_create_social_plan": create_social_plan,
    "platform_update_social_plan": update_social_plan,
    "platform_set_social_plan_status": set_social_plan_status,
    "platform_delete_social_plan": delete_social_plan,
    "platform_run_social_plan_research": run_social_plan_research,
    "platform_move_social_plan_slot": move_social_plan_slot,
    "platform_update_social_topic": update_social_topic,
    "platform_delete_social_topic": delete_social_topic,
}


__all__ = ["HANDLERS"]
