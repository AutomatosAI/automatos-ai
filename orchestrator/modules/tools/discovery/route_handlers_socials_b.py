"""PRD-299 Wave 4, part socials-b: the handler of each new Socials action, as it runs.

Merged into ``platform_executor.PLATFORM_HANDLERS`` with the other parts' tables. Each handler holds its own rules
for a server key's turn (``social_campaign_key_rules``, ``social_source_key_view``, ``social_post_tool_key_rules``),
so none is wrapped here.
"""
from __future__ import annotations

from typing import Callable, Dict

from modules.tools.discovery.handlers_social_campaigns import (
    create_social_campaign,
    get_social_campaign,
    list_social_campaigns,
    set_social_post_campaign,
    update_social_campaign,
)
from modules.tools.discovery.handlers_social_post_tools import (
    delete_social_post,
    list_social_music,
    list_social_voice_examples,
    search_social_sources,
    set_social_post_photo,
)

HANDLERS: Dict[str, Callable] = {
    "platform_list_social_campaigns": list_social_campaigns,
    "platform_get_social_campaign": get_social_campaign,
    "platform_create_social_campaign": create_social_campaign,
    "platform_update_social_campaign": update_social_campaign,
    "platform_set_social_post_campaign": set_social_post_campaign,
    "platform_list_social_music": list_social_music,
    "platform_list_social_voice_examples": list_social_voice_examples,
    "platform_search_social_sources": search_social_sources,
    "platform_set_social_post_photo": set_social_post_photo,
    "platform_delete_social_post": delete_social_post,
}

__all__ = ["HANDLERS"]
