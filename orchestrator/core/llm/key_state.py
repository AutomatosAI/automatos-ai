"""A workspace's key has a state: ``works``, ``refused`` or ``not_checked`` (PRD-287 R4).

The state is written by the key check's four callers, each from the same check (``core.llm.key_check``):

* **Save** (``POST /api/keys``) and **Test** (``POST /api/keys/{id}/test``), which a person starts and
  reads at once (``state_after_a_persons_check``). A key the check proved is ``works``; a key saved without
  a check is ``not_checked``; any other failure is ``refused``, except a plain sentence that says the key
  may not be at fault (``FAILED_CHECK``: the address could not be reached, or did not answer with a model
  list), which leaves the state as it was. A new key with no state yet is ``not_checked``.
* **The daily check** and **a call refused for the key itself**, which nobody watches
  (``state_after_a_background_check``). Only a provider that refused the key itself (HTTP 401 or 403)
  writes ``refused``: a provider that cannot be reached, or one odd error, never marks a working key.

``check_message`` keeps the provider's own words for a key it refused, or why the key was not checked,
shortened to ``CHECK_MESSAGE_LENGTH`` and with the key cut out if the provider repeated it. A key that
works has no message.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional

from core.llm import key_cut
from core.llm.key_check import FAILED_CHECK, FAILED_KEY, ApiKeyValidation
from core.models.model_catalog_columns import CHECK_MESSAGE_LENGTH, KEY_NOT_CHECKED, KEY_REFUSED, KEY_WORKS

# What stands in for the key wherever a provider's words repeat it.
KEY_CUT = key_cut.KEY_CUT


def state_after_a_persons_check(validation: ApiKeyValidation) -> Optional[str]:
    """The state Save or Test writes, or None to leave the state as it was."""
    if validation.valid:
        return KEY_WORKS if validation.checked else KEY_NOT_CHECKED
    return None if validation.failure == FAILED_CHECK else KEY_REFUSED


def state_after_a_background_check(validation: ApiKeyValidation) -> Optional[str]:
    """The state the daily check or a refused call's second check writes, or None to leave it as it was."""
    if validation.valid:
        return KEY_WORKS if validation.checked else KEY_NOT_CHECKED
    return KEY_REFUSED if validation.failure == FAILED_KEY else None


def said(message: Optional[str], raw_key: Optional[str]) -> Optional[str]:
    """``message`` for ``check_message``: the key cut out (whole or in part) and the text shortened, in one
    step (``key_cut``). The same cut as the message the Save and Test answers carry (``key_check._failed``)."""
    if not message:
        return None
    return key_cut.cut_key(message, raw_key, CHECK_MESSAGE_LENGTH)


def state_values(state: str, validation: ApiKeyValidation, raw_key: Optional[str]) -> Dict[str, Any]:
    """The three columns for ``state``: when it was checked, and the words worth keeping."""
    message = None if state == KEY_WORKS else said(validation.message, raw_key)
    return {"check_status": state, "checked_at": validation.tested_at or datetime.utcnow(), "check_message": message}


def on_save(validation: ApiKeyValidation, raw_key: str) -> Dict[str, Any]:
    """The state a new key is saved with: the check's, or ``not_checked`` with its words."""
    state = state_after_a_persons_check(validation) or KEY_NOT_CHECKED
    return state_values(state, validation, raw_key)


def record_test(row: Any, validation: ApiKeyValidation, raw_key: str) -> bool:
    """Write Test's state onto the key's row; False when the state stays as it was."""
    state = state_after_a_persons_check(validation)
    if state is None:
        return False
    for column, value in state_values(state, validation, raw_key).items():
        setattr(row, column, value)
    return True


def state_out(row: Any, with_words: bool = True) -> Dict[str, Any]:
    """The state as ``ApiKeyOut`` shows it; a row saved before the state existed is ``not_checked``.
    The provider's words (``check_message``) only ``with_words``: for one who manages keys."""
    return {
        "check_status": getattr(row, "check_status", None) or KEY_NOT_CHECKED,
        "checked_at": getattr(row, "checked_at", None),
        "check_message": getattr(row, "check_message", None) if with_words else None,
    }


__all__ = [
    "KEY_CUT", "on_save", "record_test", "said", "state_after_a_background_check", "state_after_a_persons_check",
    "state_out", "state_values",
]
