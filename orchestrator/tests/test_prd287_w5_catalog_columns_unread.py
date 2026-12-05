"""PRD-287 US-505: the four retired catalogue columns have no reader.

``llm_models.capabilities``, ``recommended_for``, ``install_count`` and ``is_featured`` are dropped one
release after nothing reads them: the migration runs while the previous release still serves. What is
pinned here, so a reader does not come back:

- the catalogue answer's model fields, exactly (a new field is added here on purpose, never by accident);
- the catalogue route takes no ``capability`` parameter (``can`` replaced it: tools, vision, json, reasoning);
- the model registry and the analytics comparison carry none of the four.
"""
from __future__ import annotations

import inspect

RETIRED = {"capabilities", "recommended_for", "install_count", "is_featured"}

CATALOGUE_MODEL_FIELDS = {
    "id", "provider", "vendor", "serving_provider", "serving_provider_label", "route_label", "model_id",
    "display_name", "model_family", "description", "context_window", "max_output_tokens",
    "input_cost_per_1k", "output_cost_per_1k", "is_free", "price_known", "price_tier",
    "supports_functions", "supports_vision", "supports_streaming", "status", "sourcing", "category", "tags",
    "is_default", "is_suggested", "requires_plan", "key_available", "terms_note", "rate_limit_note",
    "input_modalities", "supports_json_mode", "supports_reasoning", "takes_thinking_level",
    "callable", "who_pays", "choosable", "not_choosable_reason", "note", "served_by",
}


def test_the_catalogue_answer_names_exactly_its_fields():
    from api.llm_marketplace import LLMModelOut

    assert set(LLMModelOut.model_fields) == CATALOGUE_MODEL_FIELDS


def test_the_catalogue_route_takes_no_capability_parameter():
    from api.llm_marketplace import _apply_filters, browse_catalog

    assert "capability" not in inspect.signature(browse_catalog).parameters
    assert "capability" not in inspect.signature(_apply_filters).parameters
    assert "can" in inspect.signature(browse_catalog).parameters


def test_the_registry_and_the_comparison_carry_none_of_the_retired_columns():
    from dataclasses import fields

    from api.llm_analytics import ModelComparisonItem
    from core.llm.model_registry import ModelInfo

    assert not RETIRED & {field.name for field in fields(ModelInfo)}
    assert not RETIRED & set(ModelComparisonItem.model_fields)
