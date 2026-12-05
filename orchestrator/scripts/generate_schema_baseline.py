#!/usr/bin/env python3
"""
Generate the fresh-install schema baseline (PRD-209 S2, revision 2).

Schema truth lives in TWO writers: SQLAlchemy models (create_all — the only source
for ~8 core tables no migration ever creates: workspaces, chats, messages,
system_settings, …) and the Alembic forest (the only source for ~52 tables that have
no model: notifications, deliverables, playbooks, agent_skills, …). Neither alone
yields a complete database, and the forest's 41 orphan-root revisions cannot replay
cleanly from empty. So the baseline is GENERATED:

  1. init_test_db.init_db()  — create_all + raw-DDL extras (the CI-proven model layer)
  2. tolerant replay          — every revision, topological order, one at a time; a
                                 revision that fails (ALTER on a table create_all already
                                 shaped, orphan-root ordering, …) is stamped past and
                                 logged — the model layer already carries its intent.
  3. alembic_version ends at heads (every revision applied or stamped past).

A marker table (INCOMPLETE_MARKER) exists from the build's first statement to its
last, so an interrupted build is told apart from a finished one and resumed
(scripts/init_fresh_db.py) instead of being served half-built.

The model layer's own unique=True indexes and the forest's UNNAMED unique
constraints on the same columns (e.g. users.email) both replay, so the repair
stages end with a parity pass (#832) that drops the Postgres-auto-named
duplicates (_key, _key1, _key2...) and keeps the canonical one.

There is deliberately NO committed schema dump: this generator IS the fresh path —
scripts/init_fresh_db.py (boot) and the CI from-zero gate both run build_schema(), so
there is no snapshot artifact that can rot. First boot pays ~2-3 minutes once.

Run against an EMPTY database (DATABASE_URL). Prints the skipped-revision log.
"""
import pathlib
import sys
from alembic import command
from alembic.config import Config as AlembicConfig
from alembic.script import ScriptDirectory
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext
import functools
import re
from sqlalchemy import text

from config import config
from core.database.tls import create_app_engine
from scripts.init_test_db import init_db


# --- statement-granular tolerance ------------------------------------------------
# Revision-granular skipping loses sibling tables: a revision that creates a
# model-covered table AND a model-less one dies on the first DuplicateTable and takes
# the second with it. Wrap every alembic op in a SAVEPOINT so each statement succeeds
# or is skipped on its own. Failures are expected and logged (DuplicateTable /
# DuplicateColumn = the model layer already carries that intent).
_OP_NAMES = ["create_table", "drop_table", "add_column", "drop_column", "alter_column",
             "create_index", "drop_index", "create_foreign_key", "drop_constraint",
             "create_unique_constraint", "create_check_constraint", "create_primary_key",
             "rename_table", "execute", "bulk_insert"]
SKIPPED_OPS: list[str] = []


def _install_tolerant_ops() -> None:
    for name in _OP_NAMES:
        orig = getattr(Operations, name, None)
        if orig is None:
            continue

        @functools.wraps(orig)
        def wrapper(self, *a, __orig=orig, __name=name, **k):
            # NEVER drop during fresh generation: models define the current shape;
            # drops are history. A tolerated drop_table whose re-create then failed
            # silently deleted document_chunks (found 2026-08-29). Dead tables that a
            # migration would drop simply linger, harmlessly.
            if __name.startswith("drop_") or (
                __name == "execute" and a and isinstance(a[0], str)
                and re.match(r"\s*(DROP|TRUNCATE)\b", a[0], re.I)
            ):
                SKIPPED_OPS.append(f"{__name}: skipped by policy (generator never drops)")
                return None
            bind = self.get_bind()
            try:
                with bind.begin_nested():
                    return __orig(self, *a, **k)
            except Exception as exc:  # noqa: BLE001
                SKIPPED_OPS.append(f"{__name}: {str(exc).strip().splitlines()[0][:110]}")
                return None

        setattr(Operations, name, wrapper)


def _missing_tables(engine, wanted: set[str]) -> set[str]:
    with engine.connect() as conn:
        have = {r[0] for r in conn.execute(text(
            "SELECT table_name FROM information_schema.tables WHERE table_schema='public'"))}
    return wanted - have


def _created_by(script: ScriptDirectory) -> dict[str, str]:
    """table -> revision that create_table()s it (first seen)."""
    out: dict[str, str] = {}
    for rev in script.walk_revisions("base", "heads"):
        src = open(rev.path, encoding="utf-8", errors="replace").read()
        for m in re.finditer(r"op\.create_table\(\s*['\"]([A-Za-z_]\w*)['\"]", src):
            out.setdefault(m.group(1), rev.revision)
        for m in re.finditer(r"CREATE TABLE\s+(?:IF NOT EXISTS\s+)?[\"']?([A-Za-z_]\w*)", src, re.I):
            out.setdefault(m.group(1), rev.revision)
    return out


def _rerun_upgrade(engine, script: ScriptDirectory, rev: str) -> None:
    """Re-execute one already-stamped revision's upgrade() (tolerant ops) — for creators
    whose create_table lost an FK race in the main pass."""
    module = script.get_revision(rev).module
    with engine.begin() as conn:
        ctx = MigrationContext.configure(conn)
        with Operations.context(ctx):
            module.upgrade()


def _final_state_dropped(script: ScriptDirectory) -> set[str]:
    """Tables whose LAST touch in topological forest order is a DROP — relics that a
    cleanup migration retired for good (prd135 drop buckets, prd142 wave5, prd187 s5,
    prd195 …). A table dropped and later re-created is NOT a relic (final state =
    created). Static text parse over upgrade() bodies only."""
    state: dict[str, str] = {}
    for rev in reversed(list(script.walk_revisions("base", "heads"))):
        src = open(rev.path, encoding="utf-8", errors="replace").read()
        up = src.split("def downgrade")[0]
        for m in re.finditer(r"op\.create_table\(\s*['\"]([A-Za-z_]\w*)['\"]|CREATE TABLE\s+(?:IF NOT EXISTS\s+)?[\"']?([A-Za-z_]\w*)", up, re.I):
            state[(m.group(1) or m.group(2))] = "created"
        for m in re.finditer(r"op\.drop_table\(\s*['\"]([A-Za-z_]\w*)['\"]|DROP TABLE\s+(?:IF EXISTS\s+)?[\"']?([A-Za-z_]\w*)", up, re.I):
            state[(m.group(1) or m.group(2))] = "dropped"
        # f-string / loop drops: `for table in [...]: op.execute(f'DROP TABLE IF EXISTS {table} CASCADE')`
        if re.search(r"DROP TABLE IF EXISTS \{", up):
            for m in re.finditer(r"^\s*['\"]([a-z_]{3,})['\"],\s*$", up, re.M):
                state[m.group(1)] = "dropped"
    return {t for t, st in state.items() if st == "dropped"}


def _drop_relics(engine, script: ScriptDirectory) -> list[str]:
    """Post-replay parity pass: drop tables whose final forest state is 'dropped' and
    that neither a model nor RAW-DDL extras (init_test_db) legitimately own. Without
    this the never-drop replay policy leaves stale-shaped zombies that live code
    (written against the pre-drop shape) then trips over."""
    from sqlalchemy import inspect as _inspect
    from core.database.database import Base
    protected = set(Base.metadata.tables) | {
        "document_chunks", "codegraph_projects", "codegraph_files", "codegraph_symbols",
        "codegraph_relationships", "codegraph_query_logs", "knowledge_items", "kb_types",
        "tool_usage_logs", "agent_tool_assignments",
    }
    relics = sorted(_final_state_dropped(script) - protected)
    dropped: list[str] = []
    with engine.begin() as conn:
        existing = set(_inspect(conn).get_table_names())
        for t in relics:
            if t in existing:
                conn.execute(text(f'DROP TABLE IF EXISTS "{t}" CASCADE'))
                dropped.append(t)
    return dropped


# --------------------------------------------------------------------------- #
# PRD-233 live-test finding: orphan-root ORDERING loses columns and views.
# prd82a (a root) adds agent_reports.orchestration_task_id before the revision
# that creates agent_reports has run; the tolerant replay skips the ALTER and
# nothing re-tries it, so prd133b's v_workspace_outputs (another root) fails on
# the missing column and the Deliverables feed 500s on every fresh database.
# Two idempotent passes close the class: (1) add every model column the DB
# lacks (create_all never ALTERs); (2) re-run the forest's idempotent raw SQL
# (IF NOT EXISTS indexes / column adds, DO-block column adds, OR REPLACE views)
# at the end, views last, until a round adds nothing.
# --------------------------------------------------------------------------- #
_IDEMPOTENT_MARKERS = ("create or replace view", "create index if not exists",
                       "create unique index if not exists", "add column if not exists", "do $$")
_FORBIDDEN_MARKERS = ("drop table", "drop column", "truncate", "drop view", "drop index")


def _model_metadata():
    try:
        from core.database.database import Base  # type: ignore
        return Base.metadata
    except Exception:  # noqa: BLE001
        from core.models import Base  # type: ignore
        return Base.metadata


def _reconcile_model_columns(engine) -> list[str]:
    """ALTER TABLE ... ADD COLUMN for every model column missing from the DB."""
    from sqlalchemy import inspect as sa_inspect
    added: list[str] = []
    meta = _model_metadata()
    insp = sa_inspect(engine)
    existing_tables = set(insp.get_table_names())
    for table in meta.sorted_tables:
        if table.name not in existing_tables:
            continue
        have = {c["name"] for c in insp.get_columns(table.name)}
        for col in table.columns:
            if col.name in have:
                continue
            try:
                ctype = col.type.compile(dialect=engine.dialect)
            except Exception:  # noqa: BLE001
                continue
            ddl = f'ALTER TABLE "{table.name}" ADD COLUMN IF NOT EXISTS "{col.name}" {ctype}'
            if col.server_default is not None and getattr(col.server_default, "arg", None) is not None:
                arg = col.server_default.arg
                ddl += f" DEFAULT {getattr(arg, 'text', arg)}"
            for fk in col.foreign_keys:
                target = fk.column.table.name
                if target in existing_tables:
                    ddl += f' REFERENCES "{target}"("{fk.column.name}")'
                    if fk.ondelete:
                        ddl += f" ON DELETE {fk.ondelete}"
            with engine.begin() as conn:
                try:
                    conn.execute(text(ddl))
                    added.append(f"{table.name}.{col.name}")
                except Exception as exc:  # noqa: BLE001
                    print(f"   column {table.name}.{col.name}: {str(exc).strip().splitlines()[0][:120]}")
    return added


def _upgrade_raw_sql(script: ScriptDirectory) -> list[tuple[str, str]]:
    """(revision, sql) for every op.execute string literal inside upgrade()."""
    import re
    out: list[tuple[str, str]] = []
    for rev in script.walk_revisions():
        try:
            src = pathlib.Path(rev.path).read_text()
        except Exception:  # noqa: BLE001
            continue
        up = src.split("def downgrade", 1)[0]
        for m in re.finditer(r'op\.execute\(\s*(?:"""|\'\'\')(.*?)(?:"""|\'\'\')\s*\)', up, re.S):
            out.append((rev.revision, m.group(1)))
        for m in re.finditer(r'op\.execute\(\s*"((?:[^"\\]|\\.)*)"\s*\)', up):
            out.append((rev.revision, m.group(1)))
    return out


def _replay_idempotent_raw_sql(engine, script: ScriptDirectory) -> int:
    """Re-run the forest's idempotent raw SQL until a round adds nothing; views last."""
    bodies = []
    for rev, sql in _upgrade_raw_sql(script):
        low = sql.lower()
        if any(f in low for f in _FORBIDDEN_MARKERS):
            continue
        if not any(mk in low for mk in _IDEMPOTENT_MARKERS):
            continue
        if "do $$" in low and "add column" not in low:
            continue
        bodies.append((rev, sql, "create or replace view" in low))
    applied_total = 0
    for is_view_pass in (False, True):
        pending = [(r, q) for r, q, v in bodies if v == is_view_pass]
        for _round in range(4):
            progressed = 0
            still = []
            for rev, sql in pending:
                with engine.connect() as conn:
                    tx = conn.begin()
                    try:
                        conn.execute(text(sql))
                        tx.commit()
                        progressed += 1
                    except Exception:  # noqa: BLE001
                        tx.rollback()
                        still.append((rev, sql))
            applied_total += progressed
            pending = still
            if not still or progressed == 0:
                break
        for rev, sql in pending:
            head = " ".join(sql.split())[:90]
            print(f"   raw-sql still failing ({rev}): {head}")
    return applied_total


# --------------------------------------------------------------------------- #
# #832: create_all builds users with unique=True (its own index), and the
# creator migrations (128a785a7681, 208275450a15, ...) ALSO declare UNNAMED
# unique constraints on the same columns. Each replay of one of those — the
# tolerant forest pass, then a residual pass's _rerun_upgrade — adds another
# constraint, and Postgres auto-names each extra copy _key, _key1, _key2...
# Harmless (the indexes are identical) but wasted write/storage cost, and it
# defeats #824's CI, which compares a resumed build against a clean one BY
# INDEX DEFINITION. This pass keeps the lowest-numbered/canonical index per
# (table, definition) and drops the rest: DROP CONSTRAINT when the duplicate
# is backed by a unique constraint (DROP INDEX on those leaves the constraint
# behind, pointing at nothing), DROP INDEX for a bare duplicate index. Never
# drops an index a foreign key still depends on (pg_constraint.conindid is the
# index Postgres recorded the FK against). Idempotent: nothing is left to drop
# on a second pass.
# --------------------------------------------------------------------------- #
_DUPLICATE_UNIQUE_INDEXES_SQL = text(r"""
    SELECT
        t.relname AS table_name,
        i.relname AS index_name,
        regexp_replace(pg_get_indexdef(ix.indexrelid), 'INDEX \S+ ON', 'INDEX ON') AS normdef,
        con.contype AS constraint_type,
        con.conname AS constraint_name,
        EXISTS (
            SELECT 1 FROM pg_constraint fk
            WHERE fk.contype = 'f' AND fk.conindid = ix.indexrelid
        ) AS fk_dependent
    FROM pg_index ix
    JOIN pg_class i ON i.oid = ix.indexrelid
    JOIN pg_class t ON t.oid = ix.indrelid
    JOIN pg_namespace n ON n.oid = t.relnamespace
    LEFT JOIN pg_constraint con ON con.conindid = ix.indexrelid AND con.contype IN ('u', 'p')
    WHERE n.nspname = 'public' AND ix.indisunique AND NOT ix.indisprimary
    ORDER BY t.relname, normdef, i.relname
""")


def _unique_index_rows(engine) -> list[dict]:
    """Every non-primary unique index in the public schema, with its index-name
    masked out of the definition, whether it's backed by a unique constraint,
    and whether a foreign key depends on it (pg_constraint.conindid)."""
    with engine.connect() as conn:
        rows = conn.execute(_DUPLICATE_UNIQUE_INDEXES_SQL).mappings().all()
    return [dict(r) for r in rows]


def _duplicate_groups(rows: list[dict]) -> list[list[dict]]:
    """Rows grouped by (table, name-masked definition); only groups with more
    than one member (actual duplicates), each sorted so the canonical index is
    first: a constraint-backed one before a bare index (``ON CONFLICT ON
    CONSTRAINT`` names it), then the lowest-numbered — ``_key`` before ``_key1``
    before ``_key10``."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["table_name"], row["normdef"]), []).append(row)
    return [sorted(g, key=_canonical_order) for g in groups.values() if len(g) > 1]


def _canonical_order(row: dict) -> tuple[bool, int, str]:
    """Sort key for a duplicate group: constraint-backed first, then shortest name, then name."""
    return (row["constraint_type"] != "u", len(row["index_name"]), row["index_name"])


def _drop_duplicate_index(engine, row: dict) -> None:
    """DROP CONSTRAINT for a constraint-backed duplicate (cascades to its index
    — DROP INDEX on it would fail or orphan the constraint); DROP INDEX for a
    bare duplicate index."""
    table, index, constraint = row["table_name"], row["index_name"], row["constraint_name"]
    with engine.begin() as conn:
        if row["constraint_type"] == "u":
            conn.execute(text(f'ALTER TABLE "{table}" DROP CONSTRAINT "{constraint}"'))
        else:
            conn.execute(text(f'DROP INDEX "{index}"'))


def _dedupe_unique_indexes(engine) -> list[str]:
    """Post-replay parity pass (#832): drop every unique index/constraint whose
    definition duplicates another on the same table, keeping the canonical one.
    Returns the ``table.index`` names dropped, for logging."""
    dropped: list[str] = []
    for group in _duplicate_groups(_unique_index_rows(engine)):
        for row in group[1:]:
            if row["fk_dependent"]:
                print(f"   keeping {row['table_name']}.{row['index_name']}: a foreign key depends on it")
                continue
            _drop_duplicate_index(engine, row)
            dropped.append(f"{row['table_name']}.{row['index_name']}")
    return dropped


# --------------------------------------------------------------------------- #
# An interrupted build must never pass for a finished one. alembic_version
# exists from the first statement below and stage 2 stamps as it goes, so once a
# build dies partway (Postgres restarting, the host stopping) the database looks
# "existing" to the entrypoint: the next boot skips the fresh path, and either
# `alembic upgrade heads` fails on the model-built tables for ever, or it
# succeeds and the app serves without the columns stages 3-6 would have added.
# The marker is created in the SAME transaction as alembic_version and dropped
# as the build's very last statement, so "alembic_version without the marker"
# means finished. A database carrying the marker never served (the first boot
# refused to start), and every stage is idempotent, so the fix is to run the
# build again: init_fresh_db resumes it.
# --------------------------------------------------------------------------- #
INCOMPLETE_MARKER = "automatos_fresh_init_incomplete"


def _ensure_extension(conn, ext_name: str, sql_name: str) -> None:
    """Create a PostgreSQL extension only if it is not already installed.

    Managed PostgreSQL services such as Azure Database for PostgreSQL Flexible
    Server evaluate privilege checks for untrusted extensions (e.g. ``vector``)
    before ``IF NOT EXISTS``, causing a least-privilege application role to
    fail with ``InsufficientPrivilege`` even when the admin pre-installed it.
    """
    exists = conn.execute(
        text("SELECT 1 FROM pg_extension WHERE extname = :name"),
        {"name": ext_name},
    ).scalar()
    if not exists:
        try:
            conn.execute(text(f"CREATE EXTENSION IF NOT EXISTS {sql_name}"))
        except Exception as exc:
            orig = getattr(exc, "orig", None)
            pgcode = getattr(orig, "pgcode", None) or getattr(orig, "sqlstate", None)
            if pgcode == "42501" or "InsufficientPrivilege" in type(orig).__name__:
                raise RuntimeError(
                    f"PostgreSQL extension '{ext_name}' is not installed in this database "
                    f"and the current database role lacks privilege to create it; the "
                    f"database administrator must run `CREATE EXTENSION IF NOT EXISTS {sql_name};` first."
                ) from exc
            raise


def _begin_build(engine) -> None:
    """Extensions, the incomplete-build marker and a wide alembic_version, atomically."""
    with engine.begin() as conn:
        _ensure_extension(conn, "vector", "vector")
        _ensure_extension(conn, "uuid-ossp", '"uuid-ossp"')  # prd008a_sites uses uuid_generate_v4()
        conn.execute(text(f"CREATE TABLE IF NOT EXISTS {INCOMPLETE_MARKER} (started_at TIMESTAMPTZ DEFAULT now())"))
        # Alembic's default version table is VARCHAR(32); this repo has revision ids
        # up to 35 chars (dedupe_skills_unique_workspace_name). Prod's table is wider;
        # pre-create it wide so stamps never truncate.
        conn.execute(text("CREATE TABLE IF NOT EXISTS alembic_version (version_num VARCHAR(255) NOT NULL PRIMARY KEY)"))


def _finish_build(engine) -> None:
    """The build's last statement: from here on the database counts as initialised."""
    with engine.begin() as conn:
        conn.execute(text(f"DROP TABLE IF EXISTS {INCOMPLETE_MARKER}"))


def _replay_forest(cfg, script: ScriptDirectory) -> tuple[int, int]:
    """Stage 2: every revision in topological order; a failing one is stamped past."""
    _install_tolerant_ops()
    order = [r.revision for r in reversed(list(script.walk_revisions("base", "heads")))]
    applied = skipped = 0
    for rev in order:
        try:
            command.upgrade(cfg, rev)
            applied += 1
        except Exception as exc:  # noqa: BLE001 — whole-revision failure (raw bind.execute etc.)
            skipped += 1
            print(f"   skip {rev}: {str(exc).strip().splitlines()[0][:150]}")
            command.stamp(cfg, rev)
    print(f"   ({len(SKIPPED_OPS)} individual ops tolerated inside applied revisions)")
    return applied, skipped


def build_schema(engine) -> int:
    """Build the complete fresh schema on an EMPTY database — or finish one an
    interrupted build left behind — and leave alembic at heads. Returns the table
    count. Used by scripts/init_fresh_db.py (the boot path) and by this module's
    CLI (the CI gate)."""
    _begin_build(engine)

    print("== 1/2 model layer: create_all + raw-DDL extras")
    init_db()

    print("== 2/2 tolerant replay of the migration forest (topological, one revision per step)")
    cfg = AlembicConfig("alembic.ini")
    script = ScriptDirectory.from_config(cfg)
    applied, skipped = _replay_forest(cfg, script)
    creators = _created_by(script)
    _residual_passes(engine, script, creators)
    _repair_passes(engine, script)
    _finish_build(engine)
    with engine.begin() as conn:
        total = conn.execute(text("SELECT count(*) FROM information_schema.tables WHERE table_schema='public'")).scalar()
    print(f"== done: {applied} revisions applied, {skipped} stamped past; {total} tables")
    print(f"== still-missing migration-created tables: {sorted(_missing_tables(engine, set(creators)))}")
    return int(total or 0)


def _residual_passes(engine, script: ScriptDirectory, creators: dict) -> None:
    """Tables a migration creates but that lost an ordering/FK race: re-run their creators."""
    for rnd in range(1, 4):
        missing = _missing_tables(engine, set(creators))
        if not missing:
            break
        print(f"== residual pass {rnd}: {len(missing)} migration-created tables missing — re-running their creators")
        for rev in sorted({creators[t] for t in missing}):
            before = len(SKIPPED_OPS)
            try:
                _rerun_upgrade(engine, script, rev)
            except Exception as exc:  # noqa: BLE001
                print(f"   residual {rev}: {str(exc).strip().splitlines()[0][:120]}")
            for reason in SKIPPED_OPS[before:]:
                if "already exists" not in reason and "skipped by policy" not in reason:
                    print(f"      {rev} op: {reason}")
        still = _missing_tables(engine, set(creators))
        if still == missing:
            print(f"   no progress; still missing: {sorted(still)}")
            break


def _repair_passes(engine, script: ScriptDirectory) -> None:
    """Stages 3-7, the repairs only the END of a build can make."""
    # Re-assert the model layer + raw-DDL extras: a migration's raw
    # `conn.execute(text("DROP ..."))` bypasses alembic ops and can remove an extra;
    # create_all is checkfirst and the extras are IF NOT EXISTS, so this is idempotent.
    print("== 3/7 re-asserting the model layer + raw-DDL extras")
    init_db()
    added = _reconcile_model_columns(engine)
    print(f"== 4/7 model-column reconciliation: added {len(added)} column(s) create_all could not: {added}")
    raw = _replay_idempotent_raw_sql(engine, script)
    print(f"== 5/7 idempotent raw-SQL re-run (indexes, column adds, views last): {raw} statement(s) applied")
    relics = _drop_relics(engine, script)
    print(f"== 6/7 relic parity pass: dropped {len(relics)} table(s) whose final forest state is DROP: {relics}")
    deduped = _dedupe_unique_indexes(engine)
    print(f"== 7/7 duplicate-unique-index parity pass: dropped {len(deduped)} redundant index(es): {deduped}")


def main() -> int:
    engine = create_app_engine(config.DATABASE_URL)
    with engine.connect() as conn:
        n = conn.execute(text("SELECT count(*) FROM information_schema.tables WHERE table_schema='public'")).scalar()
    if n:
        print(f"generate_schema_baseline: REFUSING — database has {n} tables; use an empty one.", file=sys.stderr)
        return 1
    build_schema(engine)
    return 0


if __name__ == "__main__":
    sys.exit(main())
