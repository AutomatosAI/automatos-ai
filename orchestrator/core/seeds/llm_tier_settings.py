"""The settings every LLM tier carries (PRD-136): the per-tier blocks ``seed_system_settings``
seeds for ``orchestrator_llm`` and ``system_llm``.

Every tier exposes the same shape, so a field added here reaches both tiers. Each
builder takes the tier's ``category`` and its ``defaults`` (one value per key) and
returns NEW dicts. The description is the tooltip the Settings page shows.
"""
from __future__ import annotations


def tier_route_settings(category: str, defaults: dict) -> list[dict]:
    """Provider and model: which LLM serves the tier."""
    return [
        {
            "category": category,
            "key": "provider",
            "default_value": defaults["provider"],
            "value_type": "string",
            "description": (
                "Which LLM provider serves this tier. OpenRouter is recommended — "
                "one credential covers 400+ models across vendors. Direct keys for "
                "OpenAI, Anthropic, Google and others work too."
            ),
            "is_required": True,
            "validation_rules": {
                "options": [
                    "openrouter", "openai", "anthropic", "google", "azure", "bedrock", "own_server", "huggingface",
                ]
            },
        },
        {
            "category": category,
            "key": "model",
            "default_value": defaults["model"],
            "value_type": "string",
            "description": (
                "Which model handles requests for this tier. Use the OpenRouter "
                "format `provider/model` (e.g. `google/gemini-2.5-flash`). Auto = "
                "premium model for the brain. System = cheap-fast model for the "
                "dozens of internal calls per request."
            ),
            "is_required": True,
        },
    ]


def tier_sampling_settings(category: str, defaults: dict) -> list[dict]:
    """Temperature and reply length. A request carries no top P or penalty from a tier: each model
    uses its provider's own default for them (PRD-293 D18)."""
    return [
        {
            "category": category,
            "key": "temperature",
            "default_value": defaults["temperature"],
            "value_type": "number",
            "description": (
                "How creative the LLM is. 0 = deterministic and factual. 1 = "
                "playful and varied. 0.7 is the sweet spot for chat; lower for "
                "internal tools."
            ),
            "is_required": False,
            "validation_rules": {"min": 0.0, "max": 2.0, "step": 0.1},
        },
        {
            "category": category,
            "key": "max_tokens",
            "default_value": defaults["max_tokens"],
            "value_type": "number",
            "description": (
                "The longest reply this LLM is allowed to write. Higher = more "
                "detail but slower and more expensive. 8000 is comfortable for "
                "most tasks. The LLM stops earlier if it finishes naturally — "
                "this is a ceiling, not a target."
            ),
            "is_required": False,
            "validation_rules": {"min": 256, "max": 32000},
        },
    ]


__all__ = ["tier_route_settings", "tier_sampling_settings"]
