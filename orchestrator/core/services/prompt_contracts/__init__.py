"""The stored prompts' contracts (PRD-294 §4.2).

A call site names its prompt by slug: ``get_contract(slug).default`` is the code's own text, and
``fill_prompt(slug, text, **values)`` fills the contract's declared names into a text. The live text and
its version come from ``core.services.prompt_registry.live_prompt``.
"""
from core.services.prompt_contracts.contract import (
    PromptContract,
    PromptRoute,
    placeholder_names,
)
from core.services.prompt_contracts.registry import CONTRACTS, fill_prompt, get_contract

__all__ = [
    "CONTRACTS",
    "PromptContract",
    "PromptRoute",
    "fill_prompt",
    "get_contract",
    "placeholder_names",
]
