"""PRD-313 US-205: seals, which show that an audit row is missing.

* ``audit_seals``: one chain for each workspace, and one for the rows with no workspace. A unique index on a seal's
  place keeps a chain from forking.
* ``audit_seal_rows``: which rows a seal lists, with the hash of each. A row is sealed once.
* Both have the guard. Its function learns one more job: sealing gives a row from before signing its digests, once.

Changes no row. The first run of the sealing job after this seals every row that is there. Safe to run again, and on
a database that ``create_all`` made. ``downgrade`` drops both tables; the digests given to older rows stay.
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "prd313_w2_audit_seals_20261222"
down_revision = "prd313_w2_audit_signed_rows_20261222"
branch_labels = None
depends_on = None

_FUNCTION = "audit_rows_are_written_once"
_TABLES = ("audit_seals", "audit_seal_rows")
_REFUSE = """
CREATE OR REPLACE FUNCTION audit_rows_are_written_once() RETURNS trigger LANGUAGE plpgsql AS $guard$
DECLARE
    purpose text := coalesce(current_setting('automatos.audit_maintenance', true), '');
    digests text[] := ARRAY['event_id', 'actor_salt', 'actor_digest', 'actor_mark', 'content_salt', 'content_digest', 'content_mark'];
    was jsonb := to_jsonb(OLD);
    will jsonb := to_jsonb(NEW);
    part text;
BEGIN
    IF TG_OP = 'DELETE' AND purpose IN ('erasure', 'retention') THEN
        RETURN OLD;
    END IF;
    IF TG_OP = 'UPDATE' AND purpose = 'erasure' AND will - TG_ARGV = was - TG_ARGV THEN
        FOREACH part IN ARRAY TG_ARGV LOOP
            CONTINUE WHEN will -> part IN ('null', '{}', 'true') OR will -> part = was -> part;
            CONTINUE WHEN part LIKE '%_mark' AND was -> part = 'null';
            RAISE EXCEPTION 'erasure of % refused: it may empty %, and not fill it', TG_TABLE_NAME, part
                USING ERRCODE = 'restrict_violation';
        END LOOP;
        RETURN NEW;
    END IF;
    IF TG_OP = 'UPDATE' AND purpose = 'sealing' AND was -> 'event_id' = 'null' AND will -> 'event_id' <> 'null'
        AND will - digests = was - digests
        AND NOT (will @> '{"actor_erased": true}' AND will -> 'actor_salt' <> 'null')
        AND NOT (will @> '{"content_erased": true}' AND will -> 'content_salt' <> 'null') THEN
        RETURN NEW;
    END IF;
    RAISE EXCEPTION '% on % refused: an audit row is written once', TG_OP, TG_TABLE_NAME
        USING ERRCODE = 'restrict_violation',
              HINT = 'Only services/audit_erasure.py and services/audit_retention.py may, each for its own purpose.';
END
$guard$
"""
# As ``prd313_w2_audit_guard_20261222`` left it.
_REFUSE_BEFORE = """
CREATE OR REPLACE FUNCTION audit_rows_are_written_once() RETURNS trigger LANGUAGE plpgsql AS $guard$
DECLARE
    purpose text := coalesce(current_setting('automatos.audit_maintenance', true), '');
    was jsonb := to_jsonb(OLD);
    will jsonb := to_jsonb(NEW);
    part text;
BEGIN
    IF TG_OP = 'DELETE' AND purpose IN ('erasure', 'retention') THEN
        RETURN OLD;
    END IF;
    IF TG_OP = 'UPDATE' AND purpose = 'erasure' AND will - TG_ARGV = was - TG_ARGV THEN
        FOREACH part IN ARRAY TG_ARGV LOOP
            CONTINUE WHEN will -> part IN ('null', '{}', 'true') OR will -> part = was -> part;
            CONTINUE WHEN part LIKE '%_mark' AND was -> part = 'null';
            RAISE EXCEPTION 'erasure of % refused: it may empty %, and not fill it', TG_TABLE_NAME, part
                USING ERRCODE = 'restrict_violation';
        END LOOP;
        RETURN NEW;
    END IF;
    RAISE EXCEPTION '% on % refused: an audit row is written once', TG_OP, TG_TABLE_NAME
        USING ERRCODE = 'restrict_violation',
              HINT = 'Only services/audit_erasure.py and services/audit_retention.py may, each for its own purpose.';
END
$guard$
"""


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '10s'")
    if not sa.inspect(op.get_bind()).has_table("audit_seals"):
        _create_tables()
    op.execute(_REFUSE)
    for table in _TABLES:
        for name in ("written_once", "not_truncated"):
            op.execute(f"DROP TRIGGER IF EXISTS {table}_{name} ON {table}")
        op.execute(f"CREATE TRIGGER {table}_written_once BEFORE UPDATE OR DELETE ON {table} "
                   f"FOR EACH ROW EXECUTE FUNCTION {_FUNCTION}()")
        op.execute(f"CREATE TRIGGER {table}_not_truncated BEFORE TRUNCATE ON {table} "
                   f"FOR EACH STATEMENT EXECUTE FUNCTION {_FUNCTION}()")
    op.execute("SET LOCAL lock_timeout TO DEFAULT")


def _create_tables() -> None:
    op.create_table(
        "audit_seals",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("rows", sa.Integer(), nullable=False),
        sa.Column("last_row_id", sa.Integer(), nullable=False),
        sa.Column("before_signing", sa.Boolean(), nullable=False),
        sa.Column("rows_hash", sa.String(64), nullable=False),
        sa.Column("previous_hash", sa.String(64), nullable=True),
        sa.Column("hash", sa.String(64), nullable=False),
        sa.Column("key_id", sa.String(16), nullable=True),
        sa.Column("signature", sa.String(64), nullable=True),
    )
    op.execute("CREATE UNIQUE INDEX ux_audit_seals_place ON audit_seals "
               "(coalesce(workspace_id, '00000000-0000-0000-0000-000000000000'::uuid), number)")
    op.create_index("ix_audit_seals_created", "audit_seals", ["created_at"])
    op.create_index("ix_audit_seals_not_signed", "audit_seals", ["workspace_id"],
                    postgresql_where=sa.text("signature IS NULL"))
    op.create_table(
        "audit_seal_rows",
        sa.Column("seal_id", sa.BigInteger(), sa.ForeignKey("audit_seals.id"), primary_key=True),
        sa.Column("row_id", sa.Integer(), primary_key=True),
        sa.Column("row_hash", sa.String(64), nullable=False),
        sa.Column("signed", sa.Boolean(), nullable=False),
    )
    op.create_index("ux_audit_seal_rows_row", "audit_seal_rows", ["row_id"], unique=True)


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '10s'")
    op.execute("DROP TABLE IF EXISTS audit_seal_rows")
    op.execute("DROP TABLE IF EXISTS audit_seals")
    op.execute(_REFUSE_BEFORE)
    op.execute("SET LOCAL lock_timeout TO DEFAULT")
