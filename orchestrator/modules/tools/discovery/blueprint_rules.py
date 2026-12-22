"""The shape a blueprint's ``rules`` must have before it is stored.

``services.blueprint_validator.validate_agent`` reads these keys from a stored rule set, so the
create and update handlers check a new rule set here first: an object holding only the known keys,
each with a value of the kind the validator reads. A key set to null turns that rule off.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

ENFORCE_MODES = ("advisory", "strict")


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_flag(value: Any) -> bool:
    return isinstance(value, bool)


def _is_amount(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0


def _is_text_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _is_enforce_mode(value: Any) -> bool:
    return value in ENFORCE_MODES


# Each known key: the check its value must pass, and the kind named in a refusal.
RULE_KINDS: Dict[str, Tuple[Callable[[Any], bool], str]] = {
    "min_tools": (_is_count, "a whole number of 0 or more"),
    "require_system_prompt": (_is_flag, "true or false"),
    "max_budget_per_run": (_is_amount, "a number of 0 or more"),
    "required_tags": (_is_text_list, "a list of text"),
    "allowed_models": (_is_text_list, "a list of text"),
    "enforce_mode": (_is_enforce_mode, f"one of: {', '.join(ENFORCE_MODES)}"),
}


def rules_problem(rules: Any) -> Optional[str]:
    """Say what is wrong with ``rules`` in one sentence, or None when the rule set can be stored."""
    if not isinstance(rules, dict):
        return "rules must be an object."
    unknown = sorted(str(key) for key in rules if key not in RULE_KINDS)
    if unknown:
        return f"rules has keys a blueprint does not know: {', '.join(unknown)}."
    for key, value in rules.items():
        check, kind = RULE_KINDS[key]
        if value is not None and not check(value):
            return f"rules.{key} must be {kind}."
    return None


def rules_refusal(params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The refusal for a ``rules`` param of the wrong shape, or None when there is none or it is right."""
    if "rules" not in params:
        return None
    problem = rules_problem(params["rules"])
    return {"success": False, "error": problem} if problem else None
