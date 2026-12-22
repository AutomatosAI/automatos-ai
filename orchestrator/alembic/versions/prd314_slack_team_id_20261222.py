"""PRD-314: the Slack team a shared-app connection answers for, one connection per team.

Expand-only:
- Adds nullable ``channel_connections.slack_team_id``. Existing rows keep NULL: they were made with a pasted
  token, and two of them may belong to one Slack team.
- Adds a unique index over the rows that name a team, so a Slack team has one shared-app connection across
  every workspace.

The wait for a lock is bounded, and set back as the last statement. Safe on a database ``create_all`` built, which has both already.
"""
from __future__ import annotations

from alembic import op

revision = "prd314_slack_team_id_20261222"
down_revision = "prd311_w1_allow_agent_read_20261216"
branch_labels = None
depends_on = None


LOCK_TIMEOUT = "10s"


def upgrade() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    op.execute("ALTER TABLE IF EXISTS channel_connections ADD COLUMN IF NOT EXISTS slack_team_id VARCHAR(64)")
    op.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_channel_connections_slack_team "
        "ON channel_connections (slack_team_id) WHERE slack_team_id IS NOT NULL"
    )
    op.execute("SET LOCAL lock_timeout TO DEFAULT")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS uq_channel_connections_slack_team")
    op.execute("ALTER TABLE IF EXISTS channel_connections DROP COLUMN IF EXISTS slack_team_id")
