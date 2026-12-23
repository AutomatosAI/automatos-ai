"""Persona ActionDefinitions (PRD-299 wave 4): list, read, make, change and delete the workspace's personas.

The persona routes (``api/personas.py``) and these actions call the same functions (``services.personas``);
the handlers are ``handlers_personas``. A persona is a voice and a system prompt an agent can be given
(``platform_set_agent_persona``, in ``actions_agent_config``).
"""
from __future__ import annotations

from typing import Any, Dict

from .action_registry import ActionDefinition, ActionRegistry

PERSONA_ID = {"type": "string", "description": "The persona's id, a UUID (from platform_list_personas)."}
FIELDS: Dict[str, Any] = {
    "name": {"type": "string", "description": "The persona's name (1 to 255 characters)."},
    "description": {"type": "string", "description": "What the persona is for (at most 2,000 characters)."},
    "system_prompt": {"type": "string",
                      "description": "The instructions agents given this persona speak with (at most 20,000 "
                                     "characters)."},
    "voice_description": {"type": "string", "description": "How the persona sounds (at most 500 characters)."},
    "category": {"type": "string", "description": "A category to group it by (at most 100 characters)."},
    "suggested_temperature": {"type": "number", "minimum": 0, "maximum": 2,
                              "description": "The sampling temperature suggested for agents given it (0 to 2)."},
}
LIST_PARAMS: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "description": "Only personas in this category (at most 100 characters)."},
        "scope": {"type": "string", "enum": ["all", "global", "workspace"],
                  "description": "Which personas: the platform's, the workspace's own, or both (default)."},
        "limit": {"type": "integer", "minimum": 1, "maximum": 200, "description": "At most this many (default 100)."},
        "offset": {"type": "integer", "minimum": 0, "maximum": 10000, "description": "Skip this many first."},
    },
    "required": [],
}
GET_PARAMS = {"type": "object", "properties": {"persona_id": PERSONA_ID}, "required": ["persona_id"]}
CREATE_PARAMS = {"type": "object", "properties": dict(FIELDS), "required": ["name"]}
UPDATE_PARAMS = {"type": "object", "properties": {"persona_id": PERSONA_ID, **FIELDS}, "required": ["persona_id"]}
DELETE_PARAMS = {"type": "object", "properties": {"persona_id": dict(PERSONA_ID)}, "required": ["persona_id"]}

LIST_DESCRIPTION = (
    "List the personas this workspace can give an agent: the platform's global personas and the workspace's own, "
    "each with its id, slug, name, description, voice, category, suggested temperature and scope. Filter by "
    "category or by scope ('global', 'workspace', or 'all' by default). Use before setting an agent's persona "
    "(platform_set_agent_persona) or when asked which personas exist. For one persona's whole prompt use "
    "platform_get_persona."
)
GET_DESCRIPTION = (
    "Get one persona whole by its id: its system prompt, voice, category, tags, suggested temperature and models, "
    "where it came from and its scope. Use before giving it to an agent or before changing a workspace persona. "
    "platform_list_personas gives the ids."
)
CREATE_DESCRIPTION = (
    "Make a persona for this workspace: a name, and optionally a description, the system prompt agents given it "
    "speak with, a voice description, a category and a suggested temperature. It is not given to any agent: "
    "platform_set_agent_persona does that."
)
UPDATE_DESCRIPTION = (
    "Change one of this workspace's own personas: its name, description, system prompt, voice, category or "
    "suggested temperature. Every agent given the persona speaks with the new words. A global persona cannot be "
    "changed."
)
DELETE_DESCRIPTION = (
    "Delete one of this workspace's own personas. Every agent that used it goes back to no persona. Asks for "
    "confirmation. A global persona cannot be deleted."
)


def _register_reads(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_list_personas", description=LIST_DESCRIPTION, category="agents", parameters=LIST_PARAMS,
        permission_level="read", tags=["agents", "personas", "list", "voice"],
        examples=["which personas can I give my agents?", "list the workspace's own personas"],
    ))
    registry.register(ActionDefinition(
        name="platform_get_persona", description=GET_DESCRIPTION, category="agents", parameters=GET_PARAMS,
        permission_level="read", tags=["agents", "personas", "details", "prompt"],
        examples=["show me the Editor persona's prompt"],
    ))


def _register_writes(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_create_persona", description=CREATE_DESCRIPTION, category="agents", parameters=CREATE_PARAMS,
        permission_level="write", tags=["agents", "personas", "create", "voice"],
        examples=["make a persona called Plain Speaker for support agents"],
    ))
    registry.register(ActionDefinition(
        name="platform_update_persona", description=UPDATE_DESCRIPTION, category="agents", parameters=UPDATE_PARAMS,
        permission_level="write", tags=["agents", "personas", "update", "prompt"],
        examples=["make our Plain Speaker persona warmer"],
    ))
    registry.register(ActionDefinition(
        name="platform_delete_persona", description=DELETE_DESCRIPTION, category="agents", parameters=DELETE_PARAMS,
        permission_level="destructive", requires_confirmation=True, tags=["agents", "personas", "delete"],
        examples=["delete the old Sales Voice persona"],
    ))


def register_personas_actions(registry: ActionRegistry) -> None:
    """Register the five persona actions."""
    _register_reads(registry)
    _register_writes(registry)


__all__ = ["register_personas_actions"]
