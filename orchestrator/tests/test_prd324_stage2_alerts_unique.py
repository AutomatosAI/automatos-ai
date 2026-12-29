"""PRD-324 Stage 2: contract migration dropping legacy ``UNIQUE(fingerprint, starts_at)``."""
from __future__ import annotations

import ast
import importlib.util
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import sessionmaker

from config import config
from core.monitoring import automatos_alerts

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION = "prd324_w3_stage2_drop_legacy_alerts_unique_20261229"
PARENT = "prd324_w3_event_bridge_20261229"
LEGACY_NAME = "infrastructure_alerts_fingerprint_starts_at_key"
IDX_WS = "uq_infra_alerts_workspace_fp_starts"
IDX_GLOBAL = "uq_infra_alerts_global_fp_starts"
MIGRATION_PATH = VERSIONS / f"{REVISION}.py"


def _load_migration():
    spec = importlib.util.spec_from_file_location(f"{REVISION}_{uuid.uuid4().hex[:6]}", MIGRATION_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_step(engine, schema: str, step: str) -> None:
    module = _load_migration()
    with engine.connect() as conn:
        conn.execute(text(f"SET search_path TO {schema}"))
        conn.commit()
        ctx = MigrationContext.configure(conn)
        with Operations.context(ctx), ctx.begin_transaction():
            getattr(module, step)()


def _create_stage1_table(engine, schema: str, *, include_partials: bool = True) -> None:
    with engine.begin() as conn:
        conn.execute(text(f"DROP SCHEMA IF EXISTS {schema} CASCADE"))
        conn.execute(text(f"CREATE SCHEMA {schema}"))
        conn.execute(text(f"SET LOCAL search_path TO {schema}"))
        conn.execute(text("""
            CREATE TABLE infrastructure_alerts (
                id SERIAL PRIMARY KEY,
                workspace_id UUID NULL,
                fingerprint VARCHAR(64) NOT NULL,
                alertname VARCHAR(255) NOT NULL,
                severity VARCHAR(32) NOT NULL DEFAULT 'unknown',
                status VARCHAR(32) NOT NULL DEFAULT 'firing',
                service VARCHAR(255),
                instance VARCHAR(255),
                labels JSONB NOT NULL DEFAULT '{}',
                annotations JSONB NOT NULL DEFAULT '{}',
                starts_at TIMESTAMPTZ,
                ends_at TIMESTAMPTZ,
                generator_url TEXT,
                receiver VARCHAR(255),
                raw_payload JSONB,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                resolved_at TIMESTAMPTZ,
                UNIQUE(fingerprint, starts_at)
            )
        """))
        if include_partials:
            conn.execute(text(
                f"CREATE UNIQUE INDEX {IDX_WS} ON infrastructure_alerts "
                "(workspace_id, fingerprint, starts_at) WHERE workspace_id IS NOT NULL"
            ))
            conn.execute(text(
                f"CREATE UNIQUE INDEX {IDX_GLOBAL} ON infrastructure_alerts "
                "(fingerprint, starts_at) WHERE workspace_id IS NULL"
            ))


def _has_legacy_constraint(engine, schema: str) -> bool:
    with engine.connect() as conn:
        return bool(conn.execute(
            text(
                "SELECT EXISTS (SELECT 1 FROM pg_constraint "
                "WHERE conrelid = to_regclass(:tbl) AND conname = :name)"
            ),
            {"tbl": f"{schema}.infrastructure_alerts", "name": LEGACY_NAME},
        ).scalar())


def _has_index(engine, schema: str, idx_name: str) -> bool:
    with engine.connect() as conn:
        return bool(conn.execute(
            text(
                "SELECT EXISTS (SELECT 1 FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
                "WHERE i.indrelid = to_regclass(:tbl) AND c.relname = :idx "
                "AND i.indisvalid AND i.indisunique)"
            ),
            {"tbl": f"{schema}.infrastructure_alerts", "idx": idx_name},
        ).scalar())


def _lock_timeout(engine, schema: str) -> str:
    with engine.connect() as conn:
        conn.execute(text(f"SET search_path TO {schema}"))
        return str(conn.execute(text("SHOW lock_timeout")).scalar())


@pytest.fixture
def pg_schema():
    engine = create_engine(config.DATABASE_URL, pool_size=4, max_overflow=4)
    schema = f"prd324_s2_{uuid.uuid4().hex[:8]}"
    try:
        yield engine, schema
    finally:
        with engine.begin() as conn:
            conn.execute(text(f"DROP SCHEMA IF EXISTS {schema} CASCADE"))
        engine.dispose()


def _insert_alert_row(engine, schema: str, ws_id, fp: str, starts_at: datetime, status: str = "firing") -> None:
    with engine.begin() as conn:
        conn.execute(text(f"SET LOCAL search_path TO {schema}"))
        conn.execute(
            text(
                "INSERT INTO infrastructure_alerts "
                "(workspace_id, fingerprint, alertname, severity, status, starts_at) "
                "VALUES (:ws, :fp, 'HighErrorRate', 'critical', :status, :starts_at)"
            ),
            {"ws": str(ws_id) if ws_id is not None else None, "fp": fp, "status": status, "starts_at": starts_at},
        )


def _upsert_ws_in_schema(session_maker, schema: str, ws_id: uuid.UUID, fp: str, starts_at: datetime, **kwargs):
    with session_maker() as db:
        db.execute(text(f"SET LOCAL search_path TO {schema}"))
        alert_id = automatos_alerts.upsert_workspace_alert(
            db,
            workspace_id=ws_id,
            fingerprint=fp,
            alertname="HighErrorRate",
            severity="critical",
            starts_at=starts_at,
            **kwargs,
        )
        db.commit()
        return alert_id


def _upsert_global_in_schema(engine, schema: str, fp: str, starts_at: datetime, status: str) -> int:
    with engine.begin() as conn:
        conn.execute(text(f"SET LOCAL search_path TO {schema}"))
        row = conn.execute(
            text(automatos_alerts.UPSERT_SQL),
            {
                "fingerprint": fp,
                "alertname": "NodeDown",
                "severity": "critical",
                "status": status,
                "service": "platform",
                "instance": "node-1",
                "labels": "{}",
                "annotations": '{"note":"global"}',
                "starts_at": starts_at,
                "ends_at": None,
                "generator_url": None,
                "receiver": "alertmanager",
                "raw_payload": "{}",
            },
        ).fetchone()
        return int(row[0])


def test_migration_revision_and_static_ddl_alignment():
    tree = ast.parse(MIGRATION_PATH.read_text(encoding="utf-8"))
    assigned = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in {"revision", "down_revision"}
    }
    assert assigned == {"revision": REVISION, "down_revision": PARENT}

    init_db_src = (ORCH / "scripts" / "init_test_db.py").read_text(encoding="utf-8")
    for label, ddl in (("CREATE_TABLE_SQL", automatos_alerts.CREATE_TABLE_SQL), ("init_test_db.py", init_db_src)):
        assert "UNIQUE(fingerprint, starts_at)" not in ddl, f"legacy constraint still present in {label}"
        assert IDX_WS in ddl and IDX_GLOBAL in ddl, f"partial unique indexes missing in {label}"


def test_upgrade_downgrade_upgrade_round_trip_and_duplicate_guard(pg_schema):
    engine, schema = pg_schema
    _create_stage1_table(engine, schema, include_partials=True)
    assert _has_legacy_constraint(engine, schema) is True

    _run_step(engine, schema, "upgrade")
    assert _has_legacy_constraint(engine, schema) is False
    assert _has_index(engine, schema, IDX_WS) is True
    assert _has_index(engine, schema, IDX_GLOBAL) is True
    assert _lock_timeout(engine, schema) == "0"

    # Idempotent second upgrade
    _run_step(engine, schema, "upgrade")
    assert _has_legacy_constraint(engine, schema) is False

    # Cross-workspace duplicates block downgrade non-destructively
    t0 = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)
    ws_a, ws_b = uuid.uuid4(), uuid.uuid4()
    _insert_alert_row(engine, schema, ws_a, "fp-shared", t0)
    _insert_alert_row(engine, schema, ws_b, "fp-shared", t0)
    with pytest.raises(DBAPIError, match=f"Cannot downgrade {REVISION}: 1"):
        _run_step(engine, schema, "downgrade")
    assert _has_legacy_constraint(engine, schema) is False

    # Remove duplicate and verify downgrade -> upgrade round-trip
    with engine.begin() as conn:
        conn.execute(text(f"DELETE FROM {schema}.infrastructure_alerts WHERE workspace_id = :ws"), {"ws": str(ws_b)})
    _run_step(engine, schema, "downgrade")
    assert _has_legacy_constraint(engine, schema) is True
    assert _lock_timeout(engine, schema) == "0"

    _run_step(engine, schema, "upgrade")
    assert _has_legacy_constraint(engine, schema) is False
    assert _has_index(engine, schema, IDX_WS) and _has_index(engine, schema, IDX_GLOBAL)


def test_upgrade_recreates_missing_partial_index_and_drops_standalone_legacy_index(pg_schema):
    engine, schema = pg_schema
    _create_stage1_table(engine, schema, include_partials=False)
    with engine.begin() as conn:
        conn.execute(text(f"ALTER TABLE {schema}.infrastructure_alerts DROP CONSTRAINT {LEGACY_NAME}"))
        conn.execute(text(
            f"CREATE UNIQUE INDEX {LEGACY_NAME} ON {schema}.infrastructure_alerts (fingerprint, starts_at)"
        ))
    assert _has_index(engine, schema, IDX_WS) is False
    assert _has_index(engine, schema, LEGACY_NAME) is True

    _run_step(engine, schema, "upgrade")
    assert _has_index(engine, schema, IDX_WS) is True
    assert _has_index(engine, schema, IDX_GLOBAL) is True
    assert _has_index(engine, schema, LEGACY_NAME) is False
    assert _has_legacy_constraint(engine, schema) is False


def test_concurrent_cross_workspace_and_global_upserts(pg_schema):
    engine, schema = pg_schema
    _create_stage1_table(engine, schema, include_partials=True)
    _run_step(engine, schema, "upgrade")
    session_maker = sessionmaker(bind=engine)
    t0 = datetime(2026, 12, 29, 13, 0, 0, tzinfo=timezone.utc)
    ws_a, ws_b = uuid.uuid4(), uuid.uuid4()
    fp = "fp-concurrent-same"

    # Two distinct workspaces insert the exact same (fingerprint, starts_at) concurrently
    barrier = threading.Barrier(2)

    def _fire(ws_id: uuid.UUID):
        barrier.wait()
        return _upsert_ws_in_schema(session_maker, schema, ws_id, fp, t0, status="firing", annotations={"k": "v1"})

    with ThreadPoolExecutor(max_workers=2) as pool:
        id_a, id_b = list(pool.map(_fire, (ws_a, ws_b)))
    assert id_a is not None and id_b is not None and id_a != id_b

    # Concurrent same-workspace upsert updates in place and returns the same row ID
    barrier2 = threading.Barrier(2)

    def _resolve_a(_i: int):
        barrier2.wait()
        return _upsert_ws_in_schema(session_maker, schema, ws_a, fp, t0, status="resolved", annotations={"r": "ok"})

    with ThreadPoolExecutor(max_workers=2) as pool:
        r1, r2 = list(pool.map(_resolve_a, (0, 1)))
    assert r1 == id_a and r2 == id_a

    # Cluster-global NULL-workspace alert coexists with ws_a & ws_b and upserts cleanly
    g1 = _upsert_global_in_schema(engine, schema, fp, t0, "firing")
    g2 = _upsert_global_in_schema(engine, schema, fp, t0, "resolved")
    assert g1 == g2 and g1 not in (id_a, id_b)

    with engine.connect() as conn:
        rows = conn.execute(
            text(f"SELECT workspace_id, status, resolved_at FROM {schema}.infrastructure_alerts ORDER BY id")
        ).fetchall()
    assert len(rows) == 3
    by_ws = {str(r[0]) if r[0] is not None else "global": (r[1], r[2]) for r in rows}
    assert by_ws[str(ws_a)][0] == "resolved" and by_ws[str(ws_a)][1] is not None
    assert by_ws[str(ws_b)][0] == "firing" and by_ws[str(ws_b)][1] is None
    assert by_ws["global"][0] == "resolved" and by_ws["global"][1] is not None


def test_migration_is_noop_when_table_absent(pg_schema):
    engine, schema = pg_schema
    with engine.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA {schema}"))
    _run_step(engine, schema, "upgrade")
    _run_step(engine, schema, "downgrade")
