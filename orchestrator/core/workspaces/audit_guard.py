"""PRD-313 §4.5: the database itself refuses to change an audit row.

A trigger refuses UPDATE, DELETE and TRUNCATE on the audit tables. ``audit_maintenance.maintenance`` names the
two jobs it lets through: an erasure may delete, or empty the parts of a row that can point to a person and
nothing else, and write a mark beside each; retention may delete. Neither may TRUNCATE. The sealing job may give a
row from before signing its digests, once.

It stops a bug, a stray script or SQL run without care. It does not stop somebody who means to: the app owns
the table, and an owner can switch a trigger off.

``create_all`` puts it on a table it makes. An existing install gets it from ``prd313_w2_audit_guard_20261222``,
and those after it, which hold the same statements; ``tests/test_prd313_w2_migrations.py`` compares the two.
"""
from __future__ import annotations

from typing import Sequence, Tuple

from sqlalchemy import DDL, Table, event

from core.workspaces.audit_maintenance import ERASURE, RETENTION, SEALING, SETTING

FUNCTION = "audit_rows_are_written_once"
# What an erasure may change in an audit row: who acted, what the row says, the salt of each, and the marks that
# say it did.
ERASABLE = (
    "user_id", "ip_address", "user_agent", "actor_erased", "actor_salt", "actor_mark",
    "resource_id", "resource_name", "details", "content_erased", "content_salt", "content_mark",
)
DIGESTS = ("event_id", "actor_salt", "actor_digest", "actor_mark", "content_salt", "content_digest", "content_mark")

REFUSE = f"""
CREATE OR REPLACE FUNCTION {FUNCTION}() RETURNS trigger LANGUAGE plpgsql AS $guard$
DECLARE
    purpose text := coalesce(current_setting('{SETTING}', true), '');
    digests text[] := ARRAY[{", ".join(f"'{column}'" for column in DIGESTS)}];
    was jsonb := to_jsonb(OLD);
    will jsonb := to_jsonb(NEW);
    part text;
BEGIN
    IF TG_OP = 'DELETE' AND purpose IN ('{ERASURE}', '{RETENTION}') THEN
        RETURN OLD;
    END IF;
    IF TG_OP = 'UPDATE' AND purpose = '{ERASURE}' AND will - TG_ARGV = was - TG_ARGV THEN
        FOREACH part IN ARRAY TG_ARGV LOOP
            CONTINUE WHEN will -> part IN ('null', '{{}}', 'true') OR will -> part = was -> part;
            CONTINUE WHEN part LIKE '%_mark' AND was -> part = 'null';
            RAISE EXCEPTION 'erasure of % refused: it may empty %, and not fill it', TG_TABLE_NAME, part
                USING ERRCODE = 'restrict_violation';
        END LOOP;
        RETURN NEW;
    END IF;
    IF TG_OP = 'UPDATE' AND purpose = '{SEALING}' AND was -> 'event_id' = 'null' AND will -> 'event_id' <> 'null'
        AND will - digests = was - digests
        AND NOT (will @> '{{"actor_erased": true}}' AND will -> 'actor_salt' <> 'null')
        AND NOT (will @> '{{"content_erased": true}}' AND will -> 'content_salt' <> 'null') THEN
        RETURN NEW;
    END IF;
    RAISE EXCEPTION '% on % refused: an audit row is written once', TG_OP, TG_TABLE_NAME
        USING ERRCODE = 'restrict_violation',
              HINT = 'Only services/audit_erasure.py and services/audit_retention.py may, each for its own purpose.';
END
$guard$
"""


def on_table(table: str, erasable: Sequence[str] = ()) -> Tuple[str, ...]:
    """The statements that put the guard on ``table``. Safe to run again."""
    may_empty = ", ".join(f"'{column}'" for column in erasable)
    return (
        f"DROP TRIGGER IF EXISTS {table}_written_once ON {table}",
        f"CREATE TRIGGER {table}_written_once BEFORE UPDATE OR DELETE ON {table} "
        f"FOR EACH ROW EXECUTE FUNCTION {FUNCTION}({may_empty})",
        f"DROP TRIGGER IF EXISTS {table}_not_truncated ON {table}",
        f"CREATE TRIGGER {table}_not_truncated BEFORE TRUNCATE ON {table} "
        f"FOR EACH STATEMENT EXECUTE FUNCTION {FUNCTION}()",
    )


def guard(table: Table, erasable: Sequence[str] = ()) -> None:
    """``create_all`` guards ``table`` as it makes it. PostgreSQL only."""
    for statement in (REFUSE, *on_table(table.name, erasable)):
        # DDL reads "%" as its own marker, so one that PostgreSQL should see is doubled.
        ddl = DDL(statement.replace("%", "%%")).execute_if(dialect="postgresql")
        event.listen(table, "after_create", ddl)


__all__ = ["DIGESTS", "ERASABLE", "FUNCTION", "REFUSE", "guard", "on_table"]
