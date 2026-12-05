"""PRD-293 US-413: a register entry's type and allowed values, and the check a value written to it must pass.

A seeded entry's type and rules are its ``seed`` fields (``value_type``, ``validation_rules``); a row an
Alembic revision seeds takes them from ``install_rows.REVISION_ROW_FIELDS``. A workspace setting has none.

``shape_refusal`` is the sentence refusing a value that is not of the setting's type or not in its range,
or None. The resolver asks it before every save (``resolver.write_refusal``), so the routes and Auto's
settings tool refuse the same values (422):

* ``number``: a number, inside ``min`` and ``max`` when the rules give them; a whole number when the
  setting's default is one (its readers read an integer).
* ``boolean``: ``true`` or ``false``, in any case.
* ``json``: text that parses as JSON.
* any other type with ``options``: one of them, unless the options name only the usual choices
  (``OPEN_OPTIONS``).
* empty: allowed when the setting is not required and empty is its default, or it is free text.
"""
from __future__ import annotations

import json
import math
from typing import Any, Mapping, Optional

from core.settings_register.install_rows import REVISION_ROW_FIELDS

NUMBER = "number"
BOOLEAN = "boolean"
JSON = "json"
STRING = "string"
BOOLEAN_WORDS = frozenset({"true", "false"})

# Settings whose options list the usual choices, not every value their readers take: a chat tier's
# provider (any provider core/llm/clients/base.LLMProvider names), and any Cohere rerank model.
OPEN_OPTIONS = frozenset({
    ("orchestrator_llm", "provider"),
    ("system_llm", "provider"),
    ("embeddings", "rerank_model"),
})

NEEDS_A_VALUE = "This setting needs a value."
NOT_A_NUMBER = "Give a number."
NOT_A_WHOLE_NUMBER = "Give a whole number."
NOT_TRUE_OR_FALSE = "Give true or false."
NOT_JSON = "Give valid JSON."
OUT_OF_RANGE = "Give a number from {low} to {high}."
UNDER_THE_MINIMUM = "Give a number of at least {low}."
OVER_THE_MAXIMUM = "Give a number of at most {high}."
NOT_AN_OPTION = "Give one of: {options}."


def _row_fields(entry: Any) -> Mapping[str, Any]:
    seed = getattr(entry, "seed", None)
    if seed is not None:
        return seed
    return REVISION_ROW_FIELDS.get((getattr(entry, "category", None), getattr(entry, "key", None)), {})


def value_type_of(entry: Any) -> Optional[str]:
    """The type of the setting's row (``number``, ``boolean``, ``string``, ``json``), or None when the
    register gives it none (a workspace setting, or no entry)."""
    return None if entry is None else _row_fields(entry).get("value_type")


def rules_of(entry: Any) -> Mapping[str, Any]:
    """The setting's validation rules (``options``, ``min``, ``max``, ``step``); empty when it has none."""
    return {} if entry is None else (_row_fields(entry).get("validation_rules") or {})


def _figure(number: float) -> str:
    return f"{number:g}"


def _range_refusal(number: float, rules: Mapping[str, Any]) -> Optional[str]:
    low, high = rules.get("min"), rules.get("max")
    if (low is None or number >= low) and (high is None or number <= high):
        return None
    if low is not None and high is not None:
        return OUT_OF_RANGE.format(low=_figure(low), high=_figure(high))
    if low is not None:
        return UNDER_THE_MINIMUM.format(low=_figure(low))
    return OVER_THE_MAXIMUM.format(high=_figure(high))


def _whole(default: Optional[str]) -> bool:
    text = (default or "").strip()
    return text.lstrip("-").isdigit()


def _number_refusal(text: str, rules: Mapping[str, Any], whole: bool) -> Optional[str]:
    try:
        number = float(text)
    except ValueError:
        return NOT_A_NUMBER
    if not math.isfinite(number):
        return NOT_A_NUMBER
    if whole and not number.is_integer():
        return NOT_A_WHOLE_NUMBER
    return _range_refusal(number, rules)


def _json_refusal(text: str) -> Optional[str]:
    try:
        json.loads(text)
    except ValueError:
        return NOT_JSON
    return None


def _options_refusal(entry: Any, text: str, rules: Mapping[str, Any]) -> Optional[str]:
    options = rules.get("options")
    if not options or (entry.category, entry.key) in OPEN_OPTIONS or text in options:
        return None
    return NOT_AN_OPTION.format(options=", ".join(str(option) for option in options))


def _may_be_empty(entry: Any, value_type: Optional[str], rules: Mapping[str, Any]) -> bool:
    if _row_fields(entry).get("is_required"):
        return False
    if not (getattr(entry, "default", None) or "").strip():
        return True
    return value_type in (None, STRING) and not rules.get("options")


def shape_refusal(entry: Any, value: Optional[str]) -> Optional[str]:
    """The one sentence refusing ``value`` for the setting ``entry`` names, or None when it may be saved.
    None for a setting the register has no type for."""
    value_type = value_type_of(entry)
    if value_type is None or value is None:
        return None
    rules, text = rules_of(entry), value.strip()
    if not text:
        return None if _may_be_empty(entry, value_type, rules) else NEEDS_A_VALUE
    if value_type == NUMBER:
        return _number_refusal(text, rules, _whole(getattr(entry, "default", None)))
    if value_type == BOOLEAN:
        return None if text.lower() in BOOLEAN_WORDS else NOT_TRUE_OR_FALSE
    if value_type == JSON:
        return _json_refusal(text)
    return _options_refusal(entry, text, rules)


__all__ = ["OPEN_OPTIONS", "rules_of", "shape_refusal", "value_type_of"]
