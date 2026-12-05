"""PRD-294 Wave 1 (US-113, US-115): a prompt's record of changes, one live version held by the database,
and the stored prompts' versions on each usage row.

The upgrade, in order:

1. ``system_prompt_changes``, ``IF NOT EXISTS``, with its index on the prompt: each change to what a
   prompt sends (the version made live, the one it replaced, the action, the reason, who and when).
2. **One live version per prompt.** Where a prompt has more than one ``active`` version (code alone held
   the rule before), the highest-numbered stays live and the others become ``archived``. Run again, it
   finds none. The maintainer's yes for changing these rows is recorded in PRD-294 §6.
3. The partial unique index ``uq_system_prompt_versions_one_live`` on ``system_prompt_versions
   (prompt_id) WHERE status = 'active'``, ``IF NOT EXISTS``: a second live version is refused.
4. ``llm_usage.prompt_versions`` (JSONB, nullable), ``IF NOT EXISTS``: the stored prompts a model call
   was built from, slug to version number. No row is written; adding a nullable column rewrites none.

Safe on a database ``create_all`` built from the models (which declare all four: every step then finds
its work done) and when run twice. The prompt tables have no Alembic revision of their own: ``create_all``
makes them. A database without them skips steps 1 to 3 and logs it. The upgrade waits for a lock at most
``LOCK_TIMEOUT`` (``SET LOCAL``, its transaction only; set back to the default as its last statement), as
``prd294_w1_scoring_removed_20261205`` does: ``llm_usage`` is written on every model call, so a start-up
that cannot take its lock in time fails, changing nothing, and the deploy's retry runs it again.

The downgrade drops the column, the index and the table, each ``IF EXISTS``. Archived rows stay archived:
nothing kept which were live.

Revision ID: prd294_w1_prompt_changes_20261205
Revises: prd293_w1_spend_limit_20261205
Create Date: 2026-12-05
"""
from __future__ import annotations

import logging

import sqlalchemy as sa
from alembic import op

revision = "prd294_w1_prompt_changes_20261205"
down_revision = "prd293_w1_spend_limit_20261205"
branch_labels = None
depends_on = None

logger = logging.getLogger("alembic.runtime.migration")

LOCK_TIMEOUT = "10s"
PROMPTS = "system_prompts"
VERSIONS = "system_prompt_versions"
USAGE = "llm_usage"

SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'"
DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT"

CREATE_CHANGES = (
    "CREATE TABLE IF NOT EXISTS system_prompt_changes ("
    "id UUID PRIMARY KEY, "
    "prompt_id UUID NOT NULL REFERENCES system_prompts (id) ON DELETE CASCADE, "
    "to_version INTEGER NOT NULL, from_version INTEGER, action VARCHAR(20) NOT NULL, "
    "reason VARCHAR(200) NOT NULL, made_by INTEGER, made_at TIMESTAMP NOT NULL)"
)
CREATE_CHANGES_INDEX = (
    "CREATE INDEX IF NOT EXISTS ix_system_prompt_changes_prompt_id ON system_prompt_changes (prompt_id)"
)
# Every live version but the highest-numbered of its prompt becomes archived.
ONE_LIVE_PER_PROMPT = (
    "UPDATE system_prompt_versions AS v SET status = :archived "
    "WHERE v.status = :live AND EXISTS ("
    "SELECT 1 FROM system_prompt_versions AS newer WHERE newer.prompt_id = v.prompt_id "
    "AND newer.status = :live AND newer.version_number > v.version_number)"
)
CREATE_ONE_LIVE_INDEX = (
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_system_prompt_versions_one_live "
    "ON system_prompt_versions (prompt_id) WHERE status = 'active'"
)
ADD_PROMPT_VERSIONS = "ALTER TABLE llm_usage ADD COLUMN IF NOT EXISTS prompt_versions JSONB"
LIVE, ARCHIVED = "active", "archived"


def _prompt_tables(bind) -> None:
    """Steps 1 to 3, on a database that has the prompt tables."""
    bind.execute(sa.text(CREATE_CHANGES))
    bind.execute(sa.text(CREATE_CHANGES_INDEX))
    archived = bind.execute(sa.text(ONE_LIVE_PER_PROMPT), {"live": LIVE, "archived": ARCHIVED}).rowcount or 0
    logger.info("[prd294_w1_prompt_changes] %d extra live prompt version(s) archived", archived)
    bind.execute(sa.text(CREATE_ONE_LIVE_INDEX))


def upgrade() -> None:
    bind = op.get_bind()
    tables = set(sa.inspect(bind).get_table_names())
    bind.execute(sa.text(SET_LOCK_TIMEOUT))
    if {PROMPTS, VERSIONS} <= tables:
        _prompt_tables(bind)
    else:
        logger.info("[prd294_w1_prompt_changes] no prompt tables: create_all makes them with the models")
    if USAGE in tables:
        bind.execute(sa.text(ADD_PROMPT_VERSIONS))
    bind.execute(sa.text(DEFAULT_LOCK_TIMEOUT))


def downgrade() -> None:
    bind = op.get_bind()
    for statement in (
        SET_LOCK_TIMEOUT,
        "ALTER TABLE IF EXISTS llm_usage DROP COLUMN IF EXISTS prompt_versions",
        "DROP INDEX IF EXISTS uq_system_prompt_versions_one_live",
        "DROP TABLE IF EXISTS system_prompt_changes",
        DEFAULT_LOCK_TIMEOUT,
    ):
        bind.execute(sa.text(statement))
