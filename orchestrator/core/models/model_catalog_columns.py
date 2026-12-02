"""Columns PRD-287 ("Models in one place") adds to two tables of ``core.models.core``.

``core.models.core`` is over the file-size limit, so the columns live here, as declarative mixins:

* :class:`UserApiKeyCheckColumns` (R4): a workspace's key has a state. ``check_status`` is ``works``,
  ``refused`` or ``not_checked``; ``checked_at`` is when it was last checked (naive UTC, as
  ``last_used_at``); ``check_message`` holds the provider's own words for a key it refused, or why the key
  was not checked, shortened and never holding the key. Save, Test, the daily check and a call refused
  for the key itself write them (``core.llm.key_state``).
* :class:`LLMModelFactsColumns` (US-104): facts about a model the catalogue keeps from its source,
  the OpenRouter cache (``core.services.model_facts``): ``input_modalities`` (a JSON list, such as
  ``["text", "image"]``), ``supports_json_mode`` and ``supports_reasoning``. A row with no source keeps
  them empty (NULL): not known, which is not "no".

The revision ``prd287_w1_key_state_and_facts_20261202`` adds them with ``IF NOT EXISTS``.
"""
from __future__ import annotations

from sqlalchemy import Boolean, Column, DateTime, String
from sqlalchemy.dialects.postgresql import JSONB

KEY_WORKS = "works"
KEY_REFUSED = "refused"
KEY_NOT_CHECKED = "not_checked"
KEY_STATES = (KEY_WORKS, KEY_REFUSED, KEY_NOT_CHECKED)
CHECK_STATUS_LENGTH = 20
CHECK_MESSAGE_LENGTH = 300


class UserApiKeyCheckColumns:
    """Declarative mixin: whether a workspace's key works, when that was checked, and what was said."""

    check_status = Column(String(CHECK_STATUS_LENGTH), nullable=False, default=KEY_NOT_CHECKED,
                          server_default=KEY_NOT_CHECKED)
    checked_at = Column(DateTime, nullable=True)
    check_message = Column(String(CHECK_MESSAGE_LENGTH), nullable=True)


class LLMModelFactsColumns:
    """Declarative mixin: what a model takes in, and whether it answers in JSON or reasons; NULL when
    its source does not say."""

    input_modalities = Column(JSONB, nullable=True)
    supports_json_mode = Column(Boolean, nullable=True)
    supports_reasoning = Column(Boolean, nullable=True)


__all__ = [
    "CHECK_MESSAGE_LENGTH", "CHECK_STATUS_LENGTH", "KEY_NOT_CHECKED", "KEY_REFUSED", "KEY_STATES", "KEY_WORKS",
    "LLMModelFactsColumns", "UserApiKeyCheckColumns",
]
