"""Agent-setting ActionDefinitions (PRD-299 wave 4): an agent's persona, model configuration and plugins.

Each does what its route does (``PUT /api/agents/{id}/persona``, ``/model-config``, ``/plugins``), by the same
functions; the handlers are ``handlers_agent_config`` and the bounds ``agent_config_fields``.
"""
from __future__ import annotations

from typing import Any, Dict

from .action_registry import ActionDefinition, ActionRegistry

AGENT_ID = {"type": "integer", "minimum": 1,
            "description": "The agent's id, a whole number (from platform_list_agents)."}
PERSONA_PARAMS: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "agent_id": AGENT_ID,
        "persona_id": {"type": ["string", "null"],
                       "description": "The persona to give it, a UUID from platform_list_personas. Leave out or "
                                      "null for no persona."},
        "custom_prompt": {"type": ["string", "null"],
                          "description": "The agent's own persona prompt (at most 20,000 characters). Leave out "
                                         "or null for none."},
        "use_custom": {"type": "boolean",
                       "description": "true: the agent speaks with custom_prompt instead of the persona's prompt. "
                                      "false when left out."},
    },
    "required": ["agent_id"],
}
MODEL_PARAMS: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "agent_id": dict(AGENT_ID),
        "provider": {"type": "string",
                     "description": "The provider that serves the model, as platform_list_llms gives it (1 to "
                                    "50 characters)."},
        "model_id": {"type": "string", "description": "The model's id (1 to 255 characters)."},
        "temperature": {"type": "number", "minimum": 0, "maximum": 2, "description": "0 to 2."},
        "max_tokens": {"type": "integer", "minimum": 1, "maximum": 200000,
                       "description": "The most tokens in one answer: 1 to 200,000, and no more than the model "
                                      "writes."},
        "top_p": {"type": "number", "minimum": 0, "maximum": 1, "description": "0 to 1."},
        "frequency_penalty": {"type": "number", "minimum": -2, "maximum": 2, "description": "-2 to 2."},
        "presence_penalty": {"type": "number", "minimum": -2, "maximum": 2, "description": "-2 to 2."},
    },
    "required": ["agent_id", "provider", "model_id"],
}
PLUGINS_PARAMS: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "agent_id": dict(AGENT_ID),
        "plugin_ids": {"type": "array", "items": {"type": "string"},
                       "description": "The plugins the agent holds after the call, in order: plugin ids (UUIDs) "
                                      "switched on for the workspace, at most 50, each once. An empty list takes "
                                      "every plugin away."},
    },
    "required": ["agent_id", "plugin_ids"],
}

PERSONA_DESCRIPTION = (
    "Set an agent's persona: a persona from platform_list_personas, the agent's own persona prompt, and whether "
    "it speaks with that prompt instead. The call sets all three: a persona_id left out leaves the agent with no "
    "persona. Use platform_get_agent with include ['persona'] to read the current one first."
)
MODEL_DESCRIPTION = (
    "Set the model an agent runs on and its sampling settings (temperature, max_tokens, top_p, penalties). The "
    "call replaces the agent's whole model configuration, so give every setting it should keep. The model must be "
    "one this workspace can use; max_tokens is held to what the model writes in one answer."
)
PLUGINS_DESCRIPTION = (
    "Replace an agent's marketplace plugins with a list, in order, and give it each plugin's skills. Each plugin "
    "must be switched on for the workspace. Use platform_get_agent with include ['plugins'] for what it holds now; "
    "to add one plugin only, platform_assign_plugin_to_agent."
)


def register_agent_config_actions(registry: ActionRegistry) -> None:
    """Register the three agent-setting actions."""
    registry.register(ActionDefinition(
        name="platform_set_agent_persona", description=PERSONA_DESCRIPTION, category="agents",
        parameters=PERSONA_PARAMS, permission_level="write", tags=["agents", "personas", "update", "voice"],
        examples=["give the Support agent the Plain Speaker persona", "clear agent 7's persona"],
    ))
    registry.register(ActionDefinition(
        name="platform_set_agent_model_config", description=MODEL_DESCRIPTION, category="agents",
        parameters=MODEL_PARAMS, permission_level="write", tags=["agents", "models", "update", "config"],
        examples=["run agent 4 on gpt-4.1-mini with temperature 0.3"],
    ))
    registry.register(ActionDefinition(
        name="platform_set_agent_plugins", description=PLUGINS_DESCRIPTION, category="agents",
        parameters=PLUGINS_PARAMS, permission_level="write", tags=["agents", "plugins", "marketplace", "update"],
        examples=["give agent 3 just the GitHub and Linear plugins", "take every plugin off agent 9"],
    ))


__all__ = ["register_agent_config_actions"]
