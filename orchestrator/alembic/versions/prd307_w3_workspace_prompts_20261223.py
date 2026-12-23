"""PRD-307 Wave 3: the versions, test cases and test runs of a workspace's own prompts.

Expand-only. Three new tables and no rows: the history of a persona or of a Playbook step begins with its first
change after this. A database the models built already (``create_all``) keeps its tables and gets the indexes it
is missing.

Revision ID: prd307_w3_workspace_prompts_20261223
Revises: prd316_w1_signed_changes_20261222
"""
from __future__ import annotations

from alembic import op

revision = "prd307_w3_workspace_prompts_20261223"
down_revision = "prd316_w1_signed_changes_20261222"
branch_labels = None
depends_on = None

VERSIONS, CASES, RUNS = "workspace_prompt_versions", "workspace_prompt_test_cases", "workspace_prompt_test_runs"
_TARGET = """
        id UUID PRIMARY KEY,
        workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        target_kind VARCHAR(20) NOT NULL,
        target_id VARCHAR(128) NOT NULL,
        agent_id INTEGER REFERENCES agents(id) ON DELETE CASCADE,
        playbook_id INTEGER REFERENCES workflow_recipes(id) ON DELETE CASCADE,"""
_ONE_OWNER = "CHECK ((agent_id IS NULL) <> (playbook_id IS NULL))"
_HAS_A_CHECK = ("CHECK (jsonb_array_length(must_contain) > 0 OR jsonb_array_length(must_not_contain) > 0 "
                "OR expectation IS NOT NULL)")

_TABLES = (
    f"""
    CREATE TABLE IF NOT EXISTS {VERSIONS} ({_TARGET}
        version_number INTEGER NOT NULL,
        content TEXT NOT NULL,
        change_note VARCHAR(500),
        status VARCHAR(20) NOT NULL,
        created_by INTEGER,
        created_by_agent_id INTEGER,
        created_at TIMESTAMP NOT NULL,
        action VARCHAR(20),
        reason VARCHAR(200),
        from_version INTEGER,
        made_live_by INTEGER,
        made_live_by_agent_id INTEGER,
        made_live_at TIMESTAMP,
        without_test BOOLEAN NOT NULL DEFAULT false,
        CONSTRAINT uq_workspace_prompt_versions_number
            UNIQUE (workspace_id, target_kind, target_id, version_number),
        CONSTRAINT ck_workspace_prompt_versions_one_owner {_ONE_OWNER}
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {CASES} ({_TARGET}
        name VARCHAR(120) NOT NULL,
        input JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        must_contain JSONB NOT NULL DEFAULT '[]'::jsonb,
        must_not_contain JSONB NOT NULL DEFAULT '[]'::jsonb,
        expectation VARCHAR(500),
        created_by INTEGER,
        created_at TIMESTAMP NOT NULL,
        updated_at TIMESTAMP NOT NULL,
        CONSTRAINT ck_workspace_prompt_test_cases_has_a_check {_HAS_A_CHECK},
        CONSTRAINT ck_workspace_prompt_test_cases_one_owner {_ONE_OWNER}
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {RUNS} ({_TARGET}
        draft_version_id UUID NOT NULL REFERENCES {VERSIONS}(id) ON DELETE CASCADE,
        live_version_id UUID REFERENCES {VERSIONS}(id) ON DELETE SET NULL,
        route_service VARCHAR(100) NOT NULL,
        route_provider VARCHAR(100),
        route_model VARCHAR(255),
        started_by INTEGER,
        started_at TIMESTAMP NOT NULL,
        state VARCHAR(20) NOT NULL,
        cases_run INTEGER NOT NULL,
        answers_changed INTEGER NOT NULL,
        draft_passed INTEGER NOT NULL,
        draft_failed INTEGER NOT NULL,
        live_passed INTEGER NOT NULL,
        live_failed INTEGER NOT NULL,
        total_cost DOUBLE PRECISION NOT NULL,
        results JSONB NOT NULL DEFAULT '[]'::jsonb,
        finished_at TIMESTAMP,
        error VARCHAR(300),
        CONSTRAINT ck_workspace_prompt_test_runs_one_owner {_ONE_OWNER}
    )
    """,
)
_INDEXES = (
    f"CREATE UNIQUE INDEX IF NOT EXISTS uq_workspace_prompt_versions_one_live "
    f"ON {VERSIONS} (workspace_id, target_kind, target_id) WHERE status = 'active'",
    f"CREATE UNIQUE INDEX IF NOT EXISTS uq_workspace_prompt_test_cases_name "
    f"ON {CASES} (workspace_id, target_kind, target_id, name)",
    f"CREATE UNIQUE INDEX IF NOT EXISTS uq_workspace_prompt_test_runs_one_active "
    f"ON {RUNS} (workspace_id, target_kind, target_id) WHERE state IN ('queued', 'running')",
    f"CREATE INDEX IF NOT EXISTS ix_workspace_prompt_test_runs_draft_version_id ON {RUNS} (draft_version_id)",
    *(f"CREATE INDEX IF NOT EXISTS ix_{table}_{column} ON {table} ({column})"
      for table in (VERSIONS, CASES, RUNS) for column in ("agent_id", "playbook_id")),
)


def upgrade() -> None:
    for statement in (*_TABLES, *_INDEXES):
        op.execute(statement)


def downgrade() -> None:
    for table in (RUNS, CASES, VERSIONS):
        op.execute(f"DROP TABLE IF EXISTS {table}")
