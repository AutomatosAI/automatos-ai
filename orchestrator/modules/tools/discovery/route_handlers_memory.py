"""PRD-299 wave 4 (memory): the handler of each new memory action, by name, for the platform executor's table.

The end-user actions (``handlers_end_users``) are each wrapped by who may call them
(``end_user_callers.for_its_callers``) where they are defined; the profiles read runs as it is.
"""
from __future__ import annotations

from typing import Callable, Dict

from modules.tools.discovery.handlers_end_users import (browse_end_user_memories, delete_end_user_memory,
                                                        erase_end_user, record_end_user_consent, resume_end_user,
                                                        store_end_user_memory)
from modules.tools.discovery.handlers_memory_profiles import list_memory_profiles

HANDLERS: Dict[str, Callable] = {
    "platform_browse_end_user_memories": browse_end_user_memories,
    "platform_resume_end_user": resume_end_user,
    "platform_store_end_user_memory": store_end_user_memory,
    "platform_record_end_user_consent": record_end_user_consent,
    "platform_delete_end_user_memory": delete_end_user_memory,
    "platform_erase_end_user": erase_end_user,
    "platform_list_memory_profiles": list_memory_profiles,
}

__all__ = ["HANDLERS"]
