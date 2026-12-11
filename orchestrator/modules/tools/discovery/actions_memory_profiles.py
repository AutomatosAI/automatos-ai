"""PRD-299 wave 4 (memory): ``platform_list_memory_profiles``, the memory profiles a workspace can pick.

The same list ``GET /api/v1/memory/profiles`` gives (``modules.memory.memory_profiles.profiles_for_workspace``):
the platform's seeded profiles and the workspace's own. Creating, changing and deleting a profile stay with the
workspace's managers in Studio.
"""
from __future__ import annotations

from .action_registry import ActionDefinition, ActionRegistry


def register_memory_profile_actions(registry: ActionRegistry) -> None:
    """Register platform_list_memory_profiles (a read)."""
    registry.register(ActionDefinition(
        name="platform_list_memory_profiles",
        description=("List the memory profiles this workspace can pick: the platform's seeded ones and the "
                     "workspace's own (which replace a seeded one with the same slug). Each says what counts as a "
                     "durable fact under it (focus, what to keep, what to skip, examples). An agent's "
                     "memory_profile from platform_get_agent is one of these slugs. enabled says whether profiles "
                     "apply on this install yet."),
        category="memory",
        parameters={"type": "object", "properties": {}, "required": []},
        permission_level="read",
        tags=["memory", "profiles", "read"],
        examples=["what memory profiles can we use", "what does the support memory profile keep"],
    ))
