"""PRD-299 wave 4, part marketplace-a: each new action's handler, as it runs, for the executor's table.

Each handler applies its own rule and its view for a server key's turn, so it is listed as it is.
"""
from __future__ import annotations

from typing import Callable, Dict

from modules.tools.discovery.handlers_marketplace_catalogue import (
    get_marketplace_plugin, list_marketplace_categories, list_marketplace_updates,
)
from modules.tools.discovery.handlers_marketplace_items import (
    browse_marketplace_items, get_marketplace_item, submit_marketplace_agent,
)
from modules.tools.discovery.handlers_marketplace_packages_list import list_marketplace_packages

HANDLERS: Dict[str, Callable] = {
    "platform_browse_marketplace_items": browse_marketplace_items,
    "platform_get_marketplace_item": get_marketplace_item,
    "platform_submit_marketplace_agent": submit_marketplace_agent,
    "platform_list_marketplace_packages": list_marketplace_packages,
    "platform_get_marketplace_plugin": get_marketplace_plugin,
    "platform_list_marketplace_categories": list_marketplace_categories,
    "platform_list_marketplace_updates": list_marketplace_updates,
}

__all__ = ["HANDLERS"]
