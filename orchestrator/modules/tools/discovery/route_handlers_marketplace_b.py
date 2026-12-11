"""PRD-299 wave 4, part marketplace-b: each new action's handler, as the executor runs it.

Merged into ``platform_executor.PLATFORM_HANDLERS``. The handlers apply their own key views, so none needs a
wrapper here.
"""
from __future__ import annotations

from typing import Callable, Dict

from modules.tools.discovery.handlers_module_reads import get_module_row, list_module_rows
from modules.tools.discovery.handlers_skill_reads import get_skill_record, recommend_skills_for_task
from modules.tools.discovery.handlers_widget_marketplace import (browse_widget_marketplace, get_marketplace_widget,
                                                                 list_workspace_widgets)

HANDLERS: Dict[str, Callable] = {
    "platform_browse_widget_marketplace": browse_widget_marketplace,
    "platform_get_marketplace_widget": get_marketplace_widget,
    "platform_list_workspace_widgets": list_workspace_widgets,
    "platform_get_skill": get_skill_record,
    "platform_recommend_skills": recommend_skills_for_task,
    "platform_list_modules": list_module_rows,
    "platform_get_module": get_module_row,
}

__all__ = ["HANDLERS"]
