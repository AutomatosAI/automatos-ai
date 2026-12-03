"""platform_show_key_card's ActionDefinition (PRD-287 US-501): Auto offers the key card in the chat.

The card is where a person adds a model provider's key: the action carries no key and takes none.
"""

from .action_registry import ActionDefinition, ActionRegistry


def register_model_key_actions(registry: ActionRegistry) -> None:
    """Register platform_show_key_card."""
    registry.register(ActionDefinition(
        name="platform_show_key_card",
        description=(
            "Show the key card in your reply: a small form where the person adds a model provider's key, "
            "saved to Settings → Models and checked there. Use it when a model or an agent cannot run for "
            "want of a key, when platform_list_llms says a key would add models, or when the person asks to "
            "add a key. Name the provider and, when the key is for one agent, that agent's id: the card then says, in words the server writes, which agent the key lets run. Never ask for the key, never "
            "pass one, and never repeat any of it: the person types it into the card, not the chat. Only a "
            "workspace owner or admin can add a key."
        ),
        category="settings",
        parameters={
            "type": "object",
            "properties": {
                "provider": {
                    "type": "string",
                    "description": "The provider the key is for, as platform_list_llms names it "
                                   "(openai, anthropic, google, openrouter, azure…).",
                },
                "agent_id": {
                    "type": "integer",
                    "description": "The id of the agent this key is for, when it is for one of this workspace's "
                                   "agents; the card's reason line is written from that agent's row.",
                },
            },
            "required": ["provider"],
        },
        permission_level="read",
        admin_only=True,
        tags=["keys", "models", "settings", "byok"],
        examples=[
            "add my OpenAI key",
            "show me the key card for Google",
            "I have an Anthropic API key to add",
            "how do I add a model key?",
        ],
    ))
