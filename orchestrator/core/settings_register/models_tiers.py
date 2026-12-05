"""PRD-293 §4.8: the two LLM tiers' settings (PRD-136), on Models' card for the whole install.

``orchestrator_llm`` is the platform default for Auto, ``system_llm`` the System model. Both carry
the same seven settings, built once by ``core/seeds/llm_tier_settings.py``; their provider and
model start from core/llm/defaults' pair (``on_the_default_route``). Auto's tier also carries one
credential name per provider, drawn in Models' Advanced card.
"""
from __future__ import annotations

from typing import Any, Mapping

from core.seeds.llm_tier_route import on_the_default_route
from core.seeds.llm_tier_settings import (
    tier_penalty_settings,
    tier_route_settings,
    tier_sampling_settings,
)
from core.settings_register.entry import OPERATOR, SettingEntry, seed_fields

SECTION = "models"
ORCHESTRATOR_LLM = "orchestrator_llm"
SYSTEM_LLM = "system_llm"

_CONFIG = "orchestrator/config.py"
_MANAGER = "orchestrator/core/llm/manager.py"
_FACTORY = "orchestrator/modules/agents/factory/agent_factory.py"

# The keys a block carries that are the entry's own fields, not its seed row's other fields.
_ENTRY_FIELDS = ("category", "key", "default_value")


@on_the_default_route  # provider and model: core/llm/defaults' pair
def tier_settings(category: str, defaults: dict) -> list[dict]:
    """The canonical per-tier setting blocks, in order, for ``orchestrator_llm`` or ``system_llm``."""
    return [
        *tier_route_settings(category, defaults),
        *tier_sampling_settings(category, defaults),
        *tier_penalty_settings(category, defaults),
    ]


_AUTO_DEFAULTS = {
    "temperature": "0.7",
    "max_tokens": "8000",
    "top_p": "1.0",
    "frequency_penalty": "0.0",
    "presence_penalty": "0.0",
}
_SYSTEM_DEFAULTS = {
    "temperature": "0.3",  # lower than Auto: internal tasks favour consistency
    "max_tokens": "8000",
    "top_p": "1.0",
    "frequency_penalty": "0.0",
    "presence_penalty": "0.0",
}

_LABELS = {
    "provider": "Provider",
    "model": "Model",
    "temperature": "Temperature",
    "max_tokens": "Longest reply",
    "top_p": "Top P",
    "frequency_penalty": "Repetition penalty",
    "presence_penalty": "New-topic penalty",
}
_TIER_NAMES = {ORCHESTRATOR_LLM: "Auto's default", SYSTEM_LLM: "System model"}

# The files that read each tier's key. Top P and the two penalties have none (PRD-293 D18).
_READERS = {
    ORCHESTRATOR_LLM: {
        "provider": (_CONFIG, _MANAGER, _FACTORY, "orchestrator/core/llm/auto_model_sync.py",
                     "orchestrator/core/llm/new_agent_model.py"),
        "model": (_CONFIG, _MANAGER, _FACTORY, "orchestrator/core/llm/auto_model_sync.py",
                  "orchestrator/core/llm/new_agent_model.py"),
        "temperature": (_MANAGER,),
        "max_tokens": (_MANAGER, _FACTORY),
    },
    SYSTEM_LLM: {
        "provider": (_MANAGER, _FACTORY, "orchestrator/core/llm/vendor_fit.py"),
        "model": (_CONFIG, _MANAGER, _FACTORY),
        "temperature": (_MANAGER,),
        "max_tokens": (_CONFIG, _MANAGER),
    },
}
# No tier key names an environment twin: LLM_PROVIDER and LLM_MODEL are read only when the row holds
# no value, and the seed always gives it one, so the environment never applies over the screen's row.
# Auto's tier names one credential per provider, in this order; the value is the provider's name.
_CREDENTIAL_PROVIDERS = {
    "openai": "OpenAI", "anthropic": "Anthropic", "google": "Google", "azure": "Azure",
    "huggingface": "Hugging Face",
}


def _from_block(block: Mapping[str, Any]) -> SettingEntry:
    """A tier block of ``llm_tier_settings`` as its register entry, its seed fields unchanged."""
    category, key = block["category"], block["key"]
    return SettingEntry(
        category=category,
        key=key,
        section=SECTION,
        label=f"{_TIER_NAMES[category]}: {_LABELS[key]}",
        changed_by=OPERATOR,
        readers=_READERS[category].get(key, ()),
        default=block["default_value"],
        seed=seed_fields(
            block["value_type"],
            block["description"],
            required=block["is_required"],
            rules=block.get("validation_rules"),
        ),
    )


def _credential_name(provider: str) -> SettingEntry:
    return SettingEntry(
        category=ORCHESTRATOR_LLM,
        key=f"credential_name_{provider}",
        section=SECTION,
        label=f"Credential name for {_CREDENTIAL_PROVIDERS[provider]}",
        changed_by=OPERATOR,
        readers=(_MANAGER,),
        default="",
        advanced=True,
        seed=seed_fields(
            "string",
            f"Explicit credential name for {provider.title()} (e.g. `development_{provider}`). "
            "Leave empty to auto-resolve.",
        ),
    )


TIER_ENTRIES: tuple[SettingEntry, ...] = (
    *(_from_block(block) for block in tier_settings(ORCHESTRATOR_LLM, _AUTO_DEFAULTS)),
    *(_credential_name(provider) for provider in _CREDENTIAL_PROVIDERS),
    *(_from_block(block) for block in tier_settings(SYSTEM_LLM, _SYSTEM_DEFAULTS)),
)

__all__ = ["TIER_ENTRIES", "tier_settings"]
