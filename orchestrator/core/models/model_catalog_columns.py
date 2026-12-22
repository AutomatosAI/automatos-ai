"""Columns PRD-287 ("Models in one place") adds to two tables of ``core.models.core``.

``core.models.core`` is over the file-size limit, so the columns live here, as declarative mixins:

* :class:`UserApiKeyCheckColumns` (R4): a workspace's key has a state. ``check_status`` is ``works``,
  ``refused`` or ``not_checked``; ``checked_at`` is when it was last checked (naive UTC, as
  ``last_used_at``); ``check_message`` holds the provider's own words for a key it refused, or why the key
  was not checked, shortened and never holding the key. Save, Test, the daily check and a call refused
  for the key itself write them (``core.llm.key_state``). ``check_tried_at`` (US-410) is when the daily
  check last tried the key, whatever it concluded: the daily run takes the longest untried first
  (``core.llm.key_daily_check``).
* :class:`LLMModelFactsColumns` (US-104): facts about a model the catalogue keeps from its source,
  the OpenRouter cache (``core.services.model_facts``): ``input_modalities`` (a JSON list, such as
  ``["text", "image"]``), ``supports_json_mode`` and ``supports_reasoning``. A row with no source keeps
  them empty (NULL): not known, which is not "no".
* :class:`LLMModelSuggestedColumns` (R12, US-205): ``is_suggested`` marks a provider's one suggested model,
  the model Automatos names for that provider in each release and a system admin can change
  (``core.llm.suggested_models``). :func:`one_suggested_per_provider` is the database's half of "at most
  one for each provider": a unique index on ``serving_provider`` over the marked rows only.

The revision ``prd287_w1_key_state_and_facts_20261202`` adds the first two with ``IF NOT EXISTS``;
``prd287_w2_suggested_model_20261202`` adds ``is_suggested`` and its index the same way, and
``prd287_w4_key_tried_at_20261203`` adds ``check_tried_at``. ``prd293_w2b_set_by_20261205`` adds the key's
``set_at`` and ``set_by`` (PRD-293 US-210).
"""
from __future__ import annotations

from sqlalchemy import Boolean, Column, DateTime, Index, String, false, text
from sqlalchemy.dialects.postgresql import JSONB

from core.models.secret_set import SecretSetColumns

KEY_WORKS = "works"
KEY_REFUSED = "refused"
KEY_NOT_CHECKED = "not_checked"
KEY_STATES = (KEY_WORKS, KEY_REFUSED, KEY_NOT_CHECKED)
CHECK_STATUS_LENGTH = 20
CHECK_MESSAGE_LENGTH = 300


class UserApiKeyCheckColumns(SecretSetColumns):
    """Declarative mixin: whether a workspace's key works, when that was checked, and what was said; and,
    from :class:`SecretSetColumns` (PRD-293 US-210), when a person set the key and who."""

    check_status = Column(String(CHECK_STATUS_LENGTH), nullable=False, default=KEY_NOT_CHECKED,
                          server_default=KEY_NOT_CHECKED)
    checked_at = Column(DateTime, nullable=True)
    check_message = Column(String(CHECK_MESSAGE_LENGTH), nullable=True)
    check_tried_at = Column(DateTime, nullable=True)


class LLMModelFactsColumns:
    """Declarative mixin: what a model takes in, and whether it answers in JSON or reasons; NULL when
    its source does not say."""

    input_modalities = Column(JSONB, nullable=True)
    supports_json_mode = Column(Boolean, nullable=True)
    supports_reasoning = Column(Boolean, nullable=True)


# The index that holds a serving provider to one suggested model (R12). The migration creates it by name.
ONE_SUGGESTED_INDEX = "uq_llm_models_one_suggested_per_provider"
_SUGGESTED_ROWS = "is_suggested"  # the index's predicate: only the marked rows are held to one per provider


class LLMModelSuggestedColumns:
    """Declarative mixin: whether this row is its serving provider's suggested model (PRD-287 R12).

    Not null and false by default at the database, so a row any writer inserts without naming it, a
    catalogue refresh's included, is never suggested."""

    is_suggested = Column(Boolean, nullable=False, default=False, server_default=false())


def one_suggested_per_provider() -> Index:
    """A new partial unique index on ``serving_provider`` over the rows marked ``is_suggested``: at most
    one suggested model for each serving provider, whatever writes the row. SQLite, which some tests build
    the table on, gets the same predicate, so the index never holds unmarked rows to one per provider."""
    predicate = text(_SUGGESTED_ROWS)
    return Index(ONE_SUGGESTED_INDEX, "serving_provider", unique=True,
                 postgresql_where=predicate, sqlite_where=predicate)


__all__ = [
    "CHECK_MESSAGE_LENGTH", "CHECK_STATUS_LENGTH", "KEY_NOT_CHECKED", "KEY_REFUSED", "KEY_STATES", "KEY_WORKS",
    "LLMModelFactsColumns", "LLMModelSuggestedColumns", "ONE_SUGGESTED_INDEX", "UserApiKeyCheckColumns",
    "one_suggested_per_provider",
]
