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
            "add a key. Name the provider and, in one line, why the key helps. Never ask for the key, never "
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
                "reason": {
                    "type": "string",
                    "description": "One line on why the key helps, e.g. \"So <helper's name> can run on <model>.\" Name only helpers "
                                   "this workspace has.",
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
