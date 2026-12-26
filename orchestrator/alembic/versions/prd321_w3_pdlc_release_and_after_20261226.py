"""PRD-321 Wave 3: release provenance, traceable observability config on ``pdlc_apps``, ``pdlc_releases``, and ``pdlc_incident_links``.

Checks table, column, constraint, and index existence via ``sa.inspect(bind)`` so upgrade
and downgrade are idempotent on both fresh ``create_all`` databases and Alembic-migrated databases.

Revision ID: prd321_w3_pdlc_release_and_after_20261226
Revises: prd321_w2_pdlc_ticket_to_merge_20261226
Create Date: 2026-12-26
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "prd321_w3_pdlc_release_and_after_20261226"
down_revision = "prd321_w2_pdlc_ticket_to_merge_20261226"
branch_labels = None
depends_on = None

_APPS_TABLE = "pdlc_apps"
_RELEASES_TABLE = "pdlc_releases"
_INCIDENT_LINKS_TABLE = "pdlc_incident_links"

_PROVENANCE_CHECK_NAME = "ck_pdlc_apps_provenance_mode"
_PROVENANCE_CHECK_SQL = "provenance_mode IN ('github_attestations', 'cosign_key', 'both')"
_RELEASE_STATUS_CHECK_SQL = (
    "status IN ('pending', 'verifying', 'awaiting_approval', 'releasing', "
    "'released', 'watching', 'failed', 'rolled_back')"
)
_LINK_KIND_CHECK_SQL = "link_kind IN ('auto', 'manual')"
_LINK_TARGET_CHECK_SQL = "incident_room_id IS NOT NULL OR incident_task_id IS NOT NULL"

_APP_COLUMNS = (
    ("image_repository", sa.String(300), True, None),
    ("provenance_mode", sa.String(32), False, sa.text("'github_attestations'")),
    ("cosign_public_key_pem", sa.Text(), True, None),
    ("trusted_workflow_ref", sa.String(300), True, None),
    ("release_executor_name", sa.String(256), True, None),
    ("release_template_name", sa.String(120), True, None),
    ("release_digest_field", sa.String(120), True, None),
    ("release_resource", sa.String(300), True, None),
    ("release_paths", postgresql.JSONB(), False, sa.text("'[]'::jsonb")),
    ("release_pass_if", sa.String(300), True, None),
    ("release_window_seconds", sa.Integer(), True, None),
    ("runbook_path", sa.String(300), True, None),
    ("alert_rules_path", sa.String(300), True, None),
    ("alert_test_command", sa.String(500), True, None),
    ("service_labels", postgresql.JSONB(), False, sa.text("'[]'::jsonb")),
)


def _inspector() -> sa.Inspector:
    return sa.inspect(op.get_bind())


def _table_exists(inspector: sa.Inspector, table: str) -> bool:
    return table in inspector.get_table_names()


def _column_names(inspector: sa.Inspector, table: str) -> set[str]:
    if not _table_exists(inspector, table):
        return set()
    return {col["name"] for col in inspector.get_columns(table)}


def _check_names(inspector: sa.Inspector, table: str) -> set[str]:
    if not _table_exists(inspector, table):
        return set()
    return {ck["name"] for ck in inspector.get_check_constraints(table) if ck.get("name")}


def _index_names(inspector: sa.Inspector, table: str) -> set[str]:
    if not _table_exists(inspector, table):
        return set()
    return {ix["name"] for ix in inspector.get_indexes(table) if ix.get("name")}


def _upgrade_pdlc_apps(inspector: sa.Inspector) -> None:
    if not _table_exists(inspector, _APPS_TABLE):
        return
    existing_cols = _column_names(inspector, _APPS_TABLE)
    for name, col_type, nullable, server_default in _APP_COLUMNS:
        if name not in existing_cols:
            op.add_column(
                _APPS_TABLE,
                sa.Column(name, col_type, nullable=nullable, server_default=server_default),
            )
    if _PROVENANCE_CHECK_NAME not in _check_names(inspector, _APPS_TABLE):
        op.create_check_constraint(_PROVENANCE_CHECK_NAME, _APPS_TABLE, _PROVENANCE_CHECK_SQL)


def _upgrade_pdlc_releases(inspector: sa.Inspector) -> None:
    if not _table_exists(inspector, _RELEASES_TABLE):
        op.create_table(
            _RELEASES_TABLE,
            sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
            sa.Column("workspace_id", sa.Uuid(as_uuid=True), sa.ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False),
            sa.Column("app_id", sa.Uuid(as_uuid=True), sa.ForeignKey("pdlc_apps.id", ondelete="CASCADE"), nullable=False),
            sa.Column("source_run_id", sa.Uuid(as_uuid=True), sa.ForeignKey("workflow_runs.id", ondelete="SET NULL"), nullable=True),
            sa.Column("release_run_id", sa.Uuid(as_uuid=True), sa.ForeignKey("workflow_runs.id", ondelete="SET NULL"), nullable=True),
            sa.Column("change_proposal_id", sa.Uuid(as_uuid=True), sa.ForeignKey("change_proposals.id", ondelete="SET NULL"), nullable=True),
            sa.Column("rollback_proposal_id", sa.Uuid(as_uuid=True), sa.ForeignKey("change_proposals.id", ondelete="SET NULL"), nullable=True),
            sa.Column("commit_sha", sa.String(64), nullable=False),
            sa.Column("image_digest", sa.String(128), nullable=False),
            sa.Column("image_ref", sa.String(500), nullable=True),
            sa.Column("provenance_verified", sa.Boolean(), nullable=False, server_default=sa.text("false")),
            sa.Column("provenance_summary", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
            sa.Column("status", sa.String(32), nullable=False, server_default=sa.text("'pending'")),
            sa.Column("released_by", sa.Integer(), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
            sa.Column("released_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("rolled_back_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
            sa.CheckConstraint(_RELEASE_STATUS_CHECK_SQL, name="ck_pdlc_releases_status"),
        )
    existing_ix = _index_names(_inspector(), _RELEASES_TABLE)
    for ix_name, cols in (
        ("ix_pdlc_releases_ws_app_created", ["workspace_id", "app_id", "created_at"]),
        ("ix_pdlc_releases_ws_source_run", ["workspace_id", "source_run_id"]),
        ("ix_pdlc_releases_ws_release_run", ["workspace_id", "release_run_id"]),
        ("ix_pdlc_releases_ws_change_proposal", ["workspace_id", "change_proposal_id"]),
    ):
        if ix_name not in existing_ix:
            op.create_index(ix_name, _RELEASES_TABLE, cols)


def _upgrade_pdlc_incident_links(inspector: sa.Inspector) -> None:
    if not _table_exists(inspector, _INCIDENT_LINKS_TABLE):
        op.create_table(
            _INCIDENT_LINKS_TABLE,
            sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
            sa.Column("workspace_id", sa.Uuid(as_uuid=True), sa.ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False),
            sa.Column("release_id", sa.Uuid(as_uuid=True), sa.ForeignKey("pdlc_releases.id", ondelete="CASCADE"), nullable=False),
            sa.Column("source_run_id", sa.Uuid(as_uuid=True), sa.ForeignKey("workflow_runs.id", ondelete="SET NULL"), nullable=True),
            sa.Column("incident_room_id", sa.Uuid(as_uuid=True), sa.ForeignKey("chats.id", ondelete="CASCADE"), nullable=True),
            sa.Column("incident_task_id", sa.Integer(), sa.ForeignKey("board_tasks.id", ondelete="CASCADE"), nullable=True),
            sa.Column("link_kind", sa.String(16), nullable=False, server_default=sa.text("'manual'")),
            sa.Column("match_reason", sa.String(500), nullable=True),
            sa.Column("linked_by", sa.Integer(), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
            sa.CheckConstraint(_LINK_KIND_CHECK_SQL, name="ck_pdlc_incident_links_kind"),
            sa.CheckConstraint(_LINK_TARGET_CHECK_SQL, name="ck_pdlc_incident_links_target"),
        )
    existing_ix = _index_names(_inspector(), _INCIDENT_LINKS_TABLE)
    if "uq_pdlc_incident_links_ws_release_room" not in existing_ix:
        op.create_index(
            "uq_pdlc_incident_links_ws_release_room",
            _INCIDENT_LINKS_TABLE,
            ["workspace_id", "release_id", "incident_room_id"],
            unique=True,
            postgresql_where=sa.text("incident_room_id IS NOT NULL"),
        )
    if "uq_pdlc_incident_links_ws_release_task" not in existing_ix:
        op.create_index(
            "uq_pdlc_incident_links_ws_release_task",
            _INCIDENT_LINKS_TABLE,
            ["workspace_id", "release_id", "incident_task_id"],
            unique=True,
            postgresql_where=sa.text("incident_task_id IS NOT NULL"),
        )


def upgrade() -> None:
    inspector = _inspector()
    _upgrade_pdlc_apps(inspector)
    _upgrade_pdlc_releases(inspector)
    _upgrade_pdlc_incident_links(inspector)


def downgrade() -> None:
    inspector = _inspector()
    if _table_exists(inspector, _INCIDENT_LINKS_TABLE):
        op.drop_table(_INCIDENT_LINKS_TABLE)
    if _table_exists(inspector, _RELEASES_TABLE):
        op.drop_table(_RELEASES_TABLE)
    if _table_exists(inspector, _APPS_TABLE):
        if _PROVENANCE_CHECK_NAME in _check_names(inspector, _APPS_TABLE):
            op.drop_constraint(_PROVENANCE_CHECK_NAME, _APPS_TABLE, type_="check")
        existing_cols = _column_names(inspector, _APPS_TABLE)
        for name, _, _, _ in reversed(_APP_COLUMNS):
            if name in existing_cols:
                op.drop_column(_APPS_TABLE, name)
