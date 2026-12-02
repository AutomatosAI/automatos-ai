"""A workspace's key has a state, and a model keeps its facts (2 Dec 2026).

PRD-287, models in one place, Wave 1. The ONE migration of the wave's lists lane:

* **US-102 (R4).** ``user_api_keys`` gains ``check_status`` (``works``, ``refused`` or ``not_checked``; not
  null, ``not_checked`` by default), ``checked_at`` (naive UTC, as ``last_used_at``) and ``check_message``
  (the provider's own words for a refused key, at most 300 characters, never the key).
* **US-104.** ``llm_models`` gains ``input_modalities`` (``JSONB``, a list such as ``["text", "image"]``),
  ``supports_json_mode`` and ``supports_reasoning`` (``BOOLEAN``), all nullable: NULL is "not known".
  Nothing is backfilled: the next refresh of each list (the daily job, a Save, or Sync) fills them
  from the OpenRouter cache.

Existing keys are given the state their columns already tell, and nothing more:

* an active key with ``last_used_at`` passed its check then (Save and Test write ``last_used_at`` only for
  a key that passed, and nothing else writes it): ``works``, checked at ``last_used_at``;
* an inactive key failed its check when it was saved, and nothing has switched it back on: ``refused``,
  with no words (they were never kept), checked at its ``created_at`` (a save is what leaves a key inactive);
* any other key stays ``not_checked``.

The backfill touches only a row still in the default state with no ``checked_at``, so it never overwrites
a state the code wrote, and a second run changes nothing. A database ``create_all`` built already holds
the columns: ``ADD COLUMN IF NOT EXISTS`` keeps them, and the backfill gives its keys the same states.

Locks: adding a nullable column, or one with a constant default, is a catalogue change on Postgres 11
and later, with ``ACCESS EXCLUSIVE`` held only for it; the backfill updates rows of a table of a few rows
per workspace.
The upgrade first sets ``lock_timeout`` (``LOCK_TIMEOUT``, for this transaction only) and, as its last
statement, sets it back to the default, so a later revision in the same start-up is not bound by it.

The downgrade drops only the columns this revision added, with ``IF EXISTS``.

Revision ID: prd287_w1_key_state_and_facts_20261202
Revises: prd285_w4_models_per_workspace_20261202
Create Date: 2026-12-02
"""
from alembic import op

revision = "prd287_w1_key_state_and_facts_20261202"
down_revision = "prd285_w4_models_per_workspace_20261202"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"

_SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"

_KEY_COLUMNS = (
    "ALTER TABLE user_api_keys ADD COLUMN IF NOT EXISTS check_status VARCHAR(20) NOT NULL DEFAULT 'not_checked';",
    "ALTER TABLE user_api_keys ADD COLUMN IF NOT EXISTS checked_at TIMESTAMP WITHOUT TIME ZONE;",
    "ALTER TABLE user_api_keys ADD COLUMN IF NOT EXISTS check_message VARCHAR(300);",
)
# Only a row nobody has given a state yet: the default state, never checked.
_UNTOUCHED = "check_status = 'not_checked' AND checked_at IS NULL"
_KEY_BACKFILL = (
    "UPDATE user_api_keys SET check_status = 'works', checked_at = last_used_at "
    f"WHERE {_UNTOUCHED} AND is_active IS TRUE AND last_used_at IS NOT NULL;",
    "UPDATE user_api_keys SET check_status = 'refused', checked_at = created_at "
    f"WHERE {_UNTOUCHED} AND is_active IS FALSE;",
)
_DROP_KEY_COLUMNS = tuple(
    f"ALTER TABLE user_api_keys DROP COLUMN IF EXISTS {column};"
    for column in ("check_message", "checked_at", "check_status")
)
_FACT_COLUMNS = (
    "ALTER TABLE llm_models ADD COLUMN IF NOT EXISTS input_modalities JSONB;",
    "ALTER TABLE llm_models ADD COLUMN IF NOT EXISTS supports_json_mode BOOLEAN;",
    "ALTER TABLE llm_models ADD COLUMN IF NOT EXISTS supports_reasoning BOOLEAN;",
)
_DROP_FACT_COLUMNS = tuple(
    f"ALTER TABLE llm_models DROP COLUMN IF EXISTS {column};"
    for column in ("supports_reasoning", "supports_json_mode", "input_modalities")
)

_UPGRADE = (_SET_LOCK_TIMEOUT, *_KEY_COLUMNS, *_FACT_COLUMNS, *_KEY_BACKFILL, _DEFAULT_LOCK_TIMEOUT)
_DOWNGRADE = (*_DROP_FACT_COLUMNS, *_DROP_KEY_COLUMNS)


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in _DOWNGRADE:
        op.execute(statement)
