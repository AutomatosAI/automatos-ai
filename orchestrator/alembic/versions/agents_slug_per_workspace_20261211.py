"""Agent slugs are unique per workspace on every database: the table-wide slug index goes (11 Dec 2026).

``20260226_cto_agent`` made ``idx_agents_slug_unique``, a unique index on ``agents (slug)`` where the slug is set:
one agent per slug in the whole table. ``agent_public_id_and_slug_fix`` was written to make a slug unique per
workspace instead, and added ``uq_agent_workspace_slug`` (``workspace_id``, ``slug``), the rule
``core/models/core.py`` declares; but the old index it removes goes by other names (``ix_agents_slug``,
``agents_slug_key``), so a database that ran ``20260226_cto_agent`` kept the table-wide index beside the new rule.

A fresh install is such a database: ``scripts/generate_schema_baseline.py`` builds the models' schema and then
replays every revision, ``20260226_cto_agent`` included. There a workspace's copy of a marketplace agent, which keeps
the marketplace agent's slug (``integrations/provisioning._seed_roster``), broke the table-wide index, so a product
(PRD-274) or a vertical could not make a workspace with a roster. A database ``create_all`` built never had it.

This revision drops ``idx_agents_slug_unique`` where it exists. ``uq_agent_workspace_slug`` is not touched, and no
row is read or written.

Safe on every database: the drop is ``IF EXISTS``, so a database that never had the index, or a second run, changes
nothing. Dropping an index takes an ACCESS EXCLUSIVE lock on ``agents`` until the transaction commits, so the upgrade
first sets ``lock_timeout`` (``LOCK_TIMEOUT``, for its transaction only) and sets it back to the default as its last
statement, as ``prd291_w3_agents_unmapped_columns_20261203`` does: a start-up that cannot take the lock in time fails,
changing nothing, and the deploy's retry runs it again. No row is rewritten.

The drop runs inside a ``DO`` block on purpose. When the generator builds a fresh database it skips every
``op.execute`` statement that begins with ``DROP`` (its replay never drops: the models define the current shape). A
fresh database is where this index comes from, and the model does not declare it, so the block runs there as it runs
everywhere else and leaves the fresh database as the model declares it.

The downgrade does nothing. The table-wide index cannot be made again on a database where a workspace's agent shares
a slug with a marketplace agent or with another workspace's agent, which is what this revision exists to allow, and
clearing those slugs to make room would lose how those agents are found (a product's roster finds its agents by
slug). A database that needs the index back is restored from a copy taken before this revision. Because the index is
not made again, a downgrade that goes on past ``20260226_cto_agent`` stops at that revision's own drop of the index,
which has no ``IF EXISTS``; a database that must go back that far is restored from a copy as well.

Revision ID: agents_slug_per_workspace_20261211
Revises: prd300_w1_dashboards_20261210
Create Date: 2026-12-11
"""
from alembic import op

revision = "agents_slug_per_workspace_20261211"
down_revision = "prd300_w1_dashboards_20261210"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"

_SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"

# The index 20260226_cto_agent made; the per-workspace rule (uq_agent_workspace_slug) stays.
TABLE_WIDE_SLUG_INDEX = "idx_agents_slug_unique"

_UPGRADE = (
    _SET_LOCK_TIMEOUT,
    f"DO $$ BEGIN DROP INDEX IF EXISTS {TABLE_WIDE_SLUG_INDEX}; END $$;",
    _DEFAULT_LOCK_TIMEOUT,
)


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    """No-op: the table-wide index is not made again (see the module docstring)."""
