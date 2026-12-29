"""PRD-300 (with PRD-308/309): prd300_credential_servers_20261223, the servers each telemetry datasource credential is
sent to.

* The revision chains onto ``prd307_w3_workspace_prompts_20261223`` and sits under the one head; the head pins name it.
* Its upgrade makes ``telemetry_credential_servers`` and its index only when missing, then writes the server of every
  datasource already bound to a credential (insert-if-absent), leaving out an address that reads as no server; it
  reads servers as the service does. Its downgrade removes the table.
* The model declares what the DDL builds, and the table stays behind on a workspace move.
* On Postgres, inside a transaction rolled back at the end: the upgrade twice over ``create_all``'s tables writes the
  bound datasource's server once, and a workspace's servers go with the workspace.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import text

import core.models  # noqa: F401  (registers every table on Base)
from core.models.dashboards import TelemetryCredentialServer
from services.dashboards.telemetry.credential_origin import origin_of

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd300_credential_servers_20261223", "prd307_w3_workspace_prompts_20261223"
MIGRATION = VERSIONS / f"{REVISION}.py"
TABLE = "telemetry_credential_servers"
INDEX = "ix_telemetry_credential_servers_credential"


def _module():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Bind:
    """A connection that answers the bound datasources ``rows`` and keeps what is written."""

    def __init__(self, rows):
        self.rows, self.written = rows, []

    def execute(self, statement, params=None):
        if params is None:
            return SimpleNamespace(fetchall=lambda: list(self.rows))
        self.written.append(dict(params))
        return None


def _upgrade(rows=()):
    module, statements, bind = _module(), [], _Bind(rows)
    module.op = SimpleNamespace(execute=statements.append, get_bind=lambda: bind)
    module.upgrade()
    return statements, bind.written


def _parents(down) -> list:
    return list(down) if isinstance(down, (list, tuple)) else [down] if down else []


def _revisions() -> dict:
    revisions = {}
    for path in VERSIONS.glob("*.py"):
        values = {}
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in ("revision", "down_revision"):
                    values[node.targets[0].id] = ast.literal_eval(node.value)
        if isinstance(values.get("revision"), str):
            revisions[values["revision"]] = values.get("down_revision")
    return revisions


def test_the_revision_chains_onto_the_head_before_it_and_the_head_pins_follow():
    module = _module()
    assert (module.revision, module.down_revision) == (REVISION, PARENT)
    revisions = _revisions()
    assert [rev for rev, down in revisions.items() if PARENT in _parents(down)] == [REVISION]
    heads = set(revisions) - {parent for down in revisions.values() for parent in _parents(down)}
    assert len(heads) == 1
    single_head = (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    # prd321_w3_pdlc_release_and_after_20261226 is now the last on it: the pin names this revision in its history, and that one as
    # the head.
    assert REVISION in single_head and 'EXPECTED_HEAD = "prd324_w3_stage2_drop_legacy_alerts_unique_20261229"' in single_head
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_the_upgrade_makes_only_what_is_missing_and_the_downgrade_removes_it():
    statements, written = _upgrade()
    assert [s.strip().split("(")[0].strip() for s in statements] == [
        f"CREATE TABLE IF NOT EXISTS {TABLE}", f"CREATE INDEX IF NOT EXISTS {INDEX} ON {TABLE}"]
    assert written == []
    module, dropped = _module(), []
    module.op = SimpleNamespace(execute=dropped.append)
    module.downgrade()
    assert dropped == [f"DROP TABLE IF EXISTS {TABLE};"]


def test_the_upgrade_writes_the_server_of_each_bound_datasource():
    ws = uuid.uuid4()
    rows = [(ws, 7, "https://Prom.Example.com/prometheus"), (ws, 8, "http://loki.internal:3100"),
            (ws, 9, "not an address")]

    _statements, written = _upgrade(rows)

    assert written == [{"workspace_id": ws, "credential_id": 7, "origin": "https://prom.example.com:443"},
                       {"workspace_id": ws, "credential_id": 8, "origin": "http://loki.internal:3100"}]
    assert "ON CONFLICT DO NOTHING" in _module()._WRITE


@pytest.mark.parametrize("address", [
    "https://prom.example.com", "https://PROM.example.com.:443/x", "http://10.0.0.5:9090", "http://[fd00::1]:9090/",
    "ftp://prom.example.com", "https://", "https://prom.example.com:99999", "https://prom.example.com:0",
    "https://user:pw@prom.example.com", "https://prom.example.com/?q=1", "https://prom.example.com/a/../b",
])
def test_the_migration_reads_servers_as_the_service_does(address):
    assert _module().origin_of(address) == origin_of(address)


def test_the_model_declares_what_the_ddl_builds_and_the_table_stays_behind():
    from services.workspace_move.table_map import rule_for

    sql = MIGRATION.read_text(encoding="utf-8")
    for column in TelemetryCredentialServer.__table__.columns:
        assert f"\n    {column.name} " in sql, column.name
    assert {index.name for index in TelemetryCredentialServer.__table__.indexes} == {INDEX}
    assert [c.name for c in TelemetryCredentialServer.__table__.primary_key.columns] == [
        "workspace_id", "credential_id", "origin"]
    rule = rule_for(TABLE)
    assert rule is not None and not rule.moved


# --------------------------------------------------------------------------- Postgres (CI)


def _run_upgrade(db) -> None:
    module = _module()
    module.op = SimpleNamespace(execute=lambda sql: db.execute(text(sql)), get_bind=lambda: db)
    module.upgrade()


def _bound_datasource(db, workspace_id: str) -> int:
    type_id = db.execute(text(
        "INSERT INTO credential_types (name, display_name, category, schema_definition) "
        "VALUES (:name, 'Bearer', 'observability', CAST(:schema AS json)) RETURNING id"),
        {"name": f"bearer_{uuid.uuid4().hex[:8]}", "schema": json.dumps([{"name": "token"}])}).scalar_one()
    credential_id = db.execute(text(
        "INSERT INTO credentials (name, workspace_id, credential_type_id, encrypted_data) "
        "VALUES ('Prom', CAST(:ws AS uuid), :type_id, 'sealed') RETURNING id"), {"ws": workspace_id, "type_id": type_id}
    ).scalar_one()
    db.execute(text(
        "INSERT INTO telemetry_datasources (id, workspace_id, name, engine, base_url, auth_mode, credential_id, "
        "tenant_label, tenant_values) VALUES (CAST(:id AS uuid), CAST(:ws AS uuid), 'Prom', 'prometheus', "
        "'https://prom.example.com', 'bearer', :credential_id, 'namespace', CAST('[\"prod\"]' AS jsonb))"),
        {"id": str(uuid.uuid4()), "ws": workspace_id, "credential_id": credential_id})
    return credential_id


def _servers(db, credential_id: int) -> list:
    return [row[0] for row in db.execute(text(
        "SELECT origin FROM telemetry_credential_servers WHERE credential_id = :id"), {"id": credential_id})]


@pytest.fixture
def pg(db_session, seed_workspace):
    db_session.execute(text("SET LOCAL lock_timeout = '5s'"))
    return SimpleNamespace(db=db_session, workspace=seed_workspace())


def test_over_create_all_the_upgrade_twice_writes_each_bound_server_once(pg):
    credential_id = _bound_datasource(pg.db, pg.workspace)

    _run_upgrade(pg.db)
    _run_upgrade(pg.db)

    assert _servers(pg.db, credential_id) == ["https://prom.example.com:443"]


def test_a_workspaces_servers_go_with_it(pg):
    credential_id = _bound_datasource(pg.db, pg.workspace)
    _run_upgrade(pg.db)

    pg.db.execute(text("DELETE FROM workspaces WHERE id = CAST(:ws AS uuid)"), {"ws": pg.workspace})

    assert _servers(pg.db, credential_id) == []
