"""PRD-299 Wave 4, part sites-c: each new action's handler, as it runs (its key rules are its own decorators).

Merged into ``PlatformActionExecutor``'s handler table with the other parts' tables.
"""
from __future__ import annotations

from typing import Callable, Dict

from modules.tools.discovery.handlers_blog_status import set_blog_post_status
from modules.tools.discovery.handlers_intake_profile import (
    plan_intake_build, scrape_intake_pages, update_intake_profile,
)

HANDLERS: Dict[str, Callable] = {
    "platform_update_intake_profile": update_intake_profile,
    "platform_plan_intake_build": plan_intake_build,
    "platform_scrape_intake_pages": scrape_intake_pages,
    "platform_set_blog_post_status": set_blog_post_status,
}

__all__ = ["HANDLERS"]
