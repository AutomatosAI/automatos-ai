"""Track D (IDEA-069): multi-account & scope-separated Composio connector bindings.

Replaces ``uq_composio_entity_app (entity_id, app_name)`` with
``uq_composio_entity_app_alias (entity_id, app_name, alias)`` and adds
``alias``, ``scope_tier``, ``inheritable``, ``is_default``, and ``granted_scopes``
to ``composio_connections``.
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "track_d_multi_account_composio_bindings_20261227"
down_revision = "track_c_cli_host_owner_and_scope_20261227"
branch_labels = None
depends_on = None


def _table_exists(conn, name: str) -> bool:
    return bool(sa.inspect(conn).has_table(name))


def _columns(conn, table: str) -> set[str]:
    return {col["name"] for col in sa.inspect(conn).get_columns(table)}


def _unique_constraints(conn, table: str) -> set[str]:
    return {uc["name"] for uc in sa.inspect(conn).get_unique_constraints(table) if uc.get("name")}


def _indexes(conn, table: str) -> set[str]:
    return {idx["name"] for idx in sa.inspect(conn).get_indexes(table) if idx.get("name")}


def upgrade() -> None:
    conn = op.get_bind()
    if not _table_exists(conn, "composio_connections"):
        return
    cols = _columns(conn, "composio_connections")
    if "alias" not in cols:
        op.add_column(
            "composio_connections",
            sa.Column("alias", sa.String(length=64), nullable=False, server_default="default"),
        )
    if "scope_tier" not in cols:
        op.add_column(
            "composio_connections",
            sa.Column("scope_tier", sa.String(length=32), nullable=False, server_default="standard"),
        )
    if "inheritable" not in cols:
        op.add_column(
            "composio_connections",
            sa.Column("inheritable", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        )
    if "is_default" not in cols:
        op.add_column(
            "composio_connections",
            sa.Column("is_default", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        )
    if "granted_scopes" not in cols:
        op.add_column(
            "composio_connections",
            sa.Column(
                "granted_scopes",
                postgresql.JSONB(astext_type=sa.Text()),
                nullable=False,
                server_default=sa.text("'[]'::jsonb"),
            ),
        )
    ucs = _unique_constraints(conn, "composio_connections")
    if "uq_composio_entity_app" in ucs:
        op.drop_constraint("uq_composio_entity_app", "composio_connections", type_="unique")
    if "uq_composio_entity_app_alias" not in ucs:
        op.create_unique_constraint(
            "uq_composio_entity_app_alias",
            "composio_connections",
            ["entity_id", "app_name", "alias"],
        )
    idxs = _indexes(conn, "composio_connections")
    if "ix_composio_entity_app_single_default" not in idxs:
        op.create_index(
            "ix_composio_entity_app_single_default",
            "composio_connections",
            ["entity_id", "app_name"],
            unique=True,
            postgresql_where=sa.text("is_default IS TRUE"),
        )


def downgrade() -> None:
    conn = op.get_bind()
    if not _table_exists(conn, "composio_connections"):
        return
    cols = _columns(conn, "composio_connections")
    ucs = _unique_constraints(conn, "composio_connections")
    idxs = _indexes(conn, "composio_connections")
    if "ix_composio_entity_app_single_default" in idxs:
        op.drop_index("ix_composio_entity_app_single_default", table_name="composio_connections")
    if "uq_composio_entity_app_alias" in ucs:
        op.drop_constraint("uq_composio_entity_app_alias", "composio_connections", type_="unique")
    if "alias" in cols:
        # Preserve one binding per (entity_id, app_name) (preferring 'default', then is_default, then oldest)
        # so lone read_only/named bindings survive rollback without cascading cloud_sync data loss.
        conn.execute(
            sa.text(
                "DELETE FROM composio_connections c "
                "WHERE c.id NOT IN ("
                "  SELECT DISTINCT ON (entity_id, app_name) id "
                "  FROM composio_connections "
                "  ORDER BY entity_id, app_name, (alias = 'default') DESC, is_default DESC, id ASC"
                ")"
            )
        )
    if "uq_composio_entity_app" not in ucs:
        op.create_unique_constraint(
            "uq_composio_entity_app",
            "composio_connections",
            ["entity_id", "app_name"],
        )
    for col in ("granted_scopes", "is_default", "inheritable", "scope_tier", "alias"):
        if col in cols:
            op.drop_column("composio_connections", col)
