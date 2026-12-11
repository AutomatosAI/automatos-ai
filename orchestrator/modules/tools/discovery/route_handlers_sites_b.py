"""PRD-299 Wave 4, part sites-b: the handler of each new platform action, by its name.

Merged into ``platform_executor.PLATFORM_HANDLERS``. Each handler is wrapped in its own module as it must run
(what a server key reads and the rules its writes meet).
"""
from __future__ import annotations

from typing import Callable, Dict

from modules.tools.discovery.handlers_readiness import get_readiness
from modules.tools.discovery.handlers_sites import (create_workspace_site, get_workspace_site, list_workspace_sites,
                                                    update_workspace_site)
from modules.tools.discovery.handlers_theme_settings import get_theme_settings

HANDLERS: Dict[str, Callable] = {
    "platform_list_sites": list_workspace_sites,
    "platform_get_site": get_workspace_site,
    "platform_create_site": create_workspace_site,
    "platform_update_site": update_workspace_site,
    "platform_get_readiness": get_readiness,
    "platform_get_theme_settings": get_theme_settings,
}

__all__ = ["HANDLERS"]
