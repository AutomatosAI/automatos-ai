"""A model's facts the catalogue keeps from its source (PRD-287 US-104).

The OpenRouter cache (``openrouter_models_cache``) already knows, for every model it lists, what the
model takes in (``input_modalities``), whether it answers in JSON (``supports_json_mode``) and whether
it reasons (``supports_reasoning``). The catalogue (``llm_models``, ``LLMModelFactsColumns``) keeps them:

* an OpenRouter route copies them from its cache row (``ProviderCatalogSync._values_from_cache``);
* an NVIDIA or Anthropic route that borrows from an OpenRouter cache row brings them along;
* a route with no source keeps them empty (NULL): not known, which is not "no".

The marketplace answer shows them as they are (``facts_out``).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

FACT_COLUMNS = ("input_modalities", "supports_json_mode", "supports_reasoning")


def _modalities(value: Any) -> Optional[List[str]]:
    """A non-empty list of modality names, or None: an empty or malformed list says nothing."""
    if not isinstance(value, (list, tuple)) or not value:
        return None
    return [str(item) for item in value]


def _flag(value: Any) -> Optional[bool]:
    return None if value is None else bool(value)


def facts_from_cache(cached: Any) -> Dict[str, Any]:
    """The facts of an OpenRouter cache row, as catalogue columns; nothing at all when there is no row,
    so a route with no source keeps what it holds."""
    if cached is None:
        return {}
    return {
        "input_modalities": _modalities(getattr(cached, "input_modalities", None)),
        "supports_json_mode": _flag(getattr(cached, "supports_json_mode", None)),
        "supports_reasoning": _flag(getattr(cached, "supports_reasoning", None)),
    }


def facts_out(row: Any) -> Dict[str, Any]:
    """A catalogue row's facts for ``LLMModelOut``; None for any the row does not hold."""
    return {
        "input_modalities": _modalities(getattr(row, "input_modalities", None)),
        "supports_json_mode": _flag(getattr(row, "supports_json_mode", None)),
        "supports_reasoning": _flag(getattr(row, "supports_reasoning", None)),
    }


__all__ = ["FACT_COLUMNS", "facts_from_cache", "facts_out"]
