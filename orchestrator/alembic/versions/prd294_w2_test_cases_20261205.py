"""PRD-294 Wave 2 (US-201): a stored prompt's test cases and its test runs.

The upgrade, on a database that has the prompt tables:

1. ``system_prompt_test_cases``, ``IF NOT EXISTS``: a prompt's cases (the input the call site fills in,
   the checks ``must_contain``, ``must_not_contain`` and ``expectation``, at least one of them held by
   ``ck_system_prompt_test_cases_has_a_check``), the starter case's name when the seed wrote it
   (``seeded_as``), who made it and when, when it last changed, and when a starter case was deleted.
   Its indexes, each ``IF NOT EXISTS``: on the prompt; a case's name unique among the prompt's cases
   that are not deleted; a starter case's ``seeded_as`` unique within the prompt.
2. ``system_prompt_test_runs``, ``IF NOT EXISTS``: one Test of a prompt (the draft version, the live
   version compared with, the model route, who started it and when, the state, the totals, the cost and
   each case's result). Its indexes on the prompt and on the draft version, ``IF NOT EXISTS``.

No row is read or written. Safe on a database ``create_all`` built from the models (which declare both
tables, their indexes and the check: every step then finds its work done) and when run twice. The
prompt tables have no Alembic revision of their own: ``create_all`` makes them, so a database without
them skips both steps and logs it. Both tables are new and no other writer holds a lock on them; the
foreign keys take a short lock on ``system_prompts`` and ``system_prompt_versions``, bounded by
``LOCK_TIMEOUT`` (``SET LOCAL``, its transaction only; set back to the default as its last statement),
as ``prd294_w1_prompt_changes_20261205`` does.

The downgrade drops both tables, each ``IF EXISTS`` (their indexes and check go with them).

Revision ID: prd294_w2_test_cases_20261205
Revises: prd294_w1_prompt_changes_20261205
Create Date: 2026-12-05
"""
from __future__ import annotations

import logging

import sqlalchemy as sa
from alembic import op

revision = "prd294_w2_test_cases_20261205"
down_revision = "prd294_w1_prompt_changes_20261205"
branch_labels = None
depends_on = None

logger = logging.getLogger("alembic.runtime.migration")

LOCK_TIMEOUT = "10s"
PROMPTS = "system_prompts"
VERSIONS = "system_prompt_versions"

SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'"
DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT"

CREATE_CASES = (
    "CREATE TABLE IF NOT EXISTS system_prompt_test_cases ("
    "id UUID PRIMARY KEY, "
    "prompt_id UUID NOT NULL REFERENCES system_prompts (id) ON DELETE CASCADE, "
    "name VARCHAR(120) NOT NULL, "
    "input JSONB NOT NULL DEFAULT '{}'::jsonb, "
    "must_contain JSONB NOT NULL DEFAULT '[]'::jsonb, "
    "must_not_contain JSONB NOT NULL DEFAULT '[]'::jsonb, "
    "expectation VARCHAR(500), seeded_as VARCHAR(120), created_by INTEGER, "
    "created_at TIMESTAMP NOT NULL, updated_at TIMESTAMP NOT NULL, deleted_at TIMESTAMP, "
    "CONSTRAINT ck_system_prompt_test_cases_has_a_check CHECK ("
    "jsonb_array_length(must_contain) > 0 OR jsonb_array_length(must_not_contain) > 0 "
    "OR expectation IS NOT NULL))"
)
CASE_INDEXES = (
    "CREATE INDEX IF NOT EXISTS ix_system_prompt_test_cases_prompt_id ON system_prompt_test_cases (prompt_id)",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_system_prompt_test_cases_name "
    "ON system_prompt_test_cases (prompt_id, name) WHERE deleted_at IS NULL",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_system_prompt_test_cases_seeded_as "
    "ON system_prompt_test_cases (prompt_id, seeded_as) WHERE seeded_as IS NOT NULL",
)
CREATE_RUNS = (
    "CREATE TABLE IF NOT EXISTS system_prompt_test_runs ("
    "id UUID PRIMARY KEY, "
    "prompt_id UUID NOT NULL REFERENCES system_prompts (id) ON DELETE CASCADE, "
    "draft_version_id UUID NOT NULL REFERENCES system_prompt_versions (id) ON DELETE CASCADE, "
    "live_version_id UUID REFERENCES system_prompt_versions (id) ON DELETE SET NULL, "
    "route_service VARCHAR(100) NOT NULL, route_provider VARCHAR(100), route_model VARCHAR(255), "
    "started_by INTEGER, started_at TIMESTAMP NOT NULL, state VARCHAR(20) NOT NULL, "
    "cases_run INTEGER NOT NULL, answers_changed INTEGER NOT NULL, "
    "draft_passed INTEGER NOT NULL, draft_failed INTEGER NOT NULL, "
    "live_passed INTEGER NOT NULL, live_failed INTEGER NOT NULL, "
    "total_cost DOUBLE PRECISION NOT NULL, "
    "results JSONB NOT NULL DEFAULT '[]'::jsonb)"
)
RUN_INDEXES = (
    "CREATE INDEX IF NOT EXISTS ix_system_prompt_test_runs_prompt_id ON system_prompt_test_runs (prompt_id)",
    "CREATE INDEX IF NOT EXISTS ix_system_prompt_test_runs_draft_version_id "
    "ON system_prompt_test_runs (draft_version_id)",
)


def upgrade() -> None:
    bind = op.get_bind()
    tables = set(sa.inspect(bind).get_table_names())
    if not {PROMPTS, VERSIONS} <= tables:
        logger.info("[prd294_w2_test_cases] no prompt tables: create_all makes them with the models")
        return
    for statement in (SET_LOCK_TIMEOUT, CREATE_CASES, *CASE_INDEXES, CREATE_RUNS, *RUN_INDEXES,
                      DEFAULT_LOCK_TIMEOUT):
        bind.execute(sa.text(statement))


def downgrade() -> None:
    bind = op.get_bind()
    for statement in (
        SET_LOCK_TIMEOUT,
        "DROP TABLE IF EXISTS system_prompt_test_runs",
        "DROP TABLE IF EXISTS system_prompt_test_cases",
        DEFAULT_LOCK_TIMEOUT,
    ):
        bind.execute(sa.text(statement))
