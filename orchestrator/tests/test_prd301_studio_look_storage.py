"""PRD-301 US-104 — where Studio's look is kept, and the reserved theme id.

* ``prd301_studio_look_20261212`` chains onto the head before it and both pins name it (PRD-303's revision now sits on it as the head); it adds the two
  nullable JSONB columns to ``theme_workspace_settings`` only when the table lacks them (create_all-first safe),
  writes no row, and its downgrade drops exactly those two. The model declares the same two columns
  (``test_prd261_theme_models.py`` holds the column DDL to the model).
* ``automatos/studio`` is reserved: ``contract.RESERVED_THEME_IDS`` names the limits file's id; a package with
  that id is refused by the reader every route uses (an upload, a submission, a publish, a Sync), naming
  ``theme.json#id``; and ``/api/themes/looks/automatos/studio`` is 404 for read and write even when a row of that
  id is installed, so a theme's schema can never overwrite a person's Studio look.
"""
from __future__ import annotations

import ast
import os
import sys
import uuid
from pathlib import Path

import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

import sqlalchemy as sa  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

import api.themes_looks as looks_api  # noqa: E402
import core.models  # noqa: E402,F401  (registers every table the FKs name)
from core.auth.dependencies import RequestContext, UserContext  # noqa: E402
from core.auth.hybrid import get_request_context_hybrid  # noqa: E402
from core.database.database import get_db  # noqa: E402
from core.models.themes import ThemeInstallation, ThemeLook, ThemePackage, ThemeWorkspaceSettings  # noqa: E402
from services.themes import contract  # noqa: E402
from services.themes.package import RESERVED_THEME_ID, ThemePackageError, read_theme_package  # noqa: E402
from services.themes.studio_look_data import STUDIO_LOOK_THEME_ID  # noqa: E402
from tests.fixtures.themes import build  # noqa: E402

VERSIONS = _ORCH / "alembic" / "versions"
REVISION, PARENT = "prd301_studio_look_20261212", "prd273_w2_workspace_import_sources"
MIGRATION = VERSIONS / f"{REVISION}.py"
COLUMNS = ("studio_look", "studio_look_locks")
WS_A = uuid.UUID("00000000-0000-0000-0000-0000000000a1")
ANN = (1, "user_ann")
STUDIO_URL = f"/api/themes/looks/{STUDIO_LOOK_THEME_ID}"


def _assigned() -> dict:
    found = {}
    for node in ast.parse(MIGRATION.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                found[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    return found


# --------------------------------------------------------------------------- the migration and the model


def test_the_revision_chains_onto_the_head_before_it_and_both_pins_name_it():
    assert (_assigned()["revision"], _assigned()["down_revision"]) == (REVISION, PARENT)
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")
    single_head = (_ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    # The GDPR erasure audit change chained gdpr_audit_logs_ws_nullable_20261213 onto it, and PRD-303 US-C1
    # chained prd303_end_users_in_rooms_20261213 onto that: the pin names this revision in its history and
    # the latest one as the head.
    assert REVISION in single_head and 'EXPECTED_HEAD = "prd324_w3_stage2_drop_legacy_alerts_unique_20261229"' in single_head
    child = (VERSIONS / "gdpr_audit_logs_ws_nullable_20261213.py").read_text(encoding="utf-8")
    assert f'down_revision = "{REVISION}"' in child
    chain = (_ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain


def test_it_adds_the_two_columns_only_when_missing_and_writes_no_row():
    constants = _assigned()
    added = constants["_ADD_STUDIO_LOOK"]
    for column in COLUMNS:
        assert f"ALTER TABLE theme_workspace_settings ADD COLUMN {column} JSONB;" in added
        assert f"attname = '{column}' AND NOT attisdropped" in added
    assert added.count("IF NOT EXISTS") == len(COLUMNS)
    text = MIGRATION.read_text(encoding="utf-8").upper()
    for writes in ("DELETE FROM", "UPDATE THEME", "INSERT INTO", "TRUNCATE", "DEFAULT '"):
        assert writes not in text, writes


def test_the_downgrade_drops_exactly_the_two_columns():
    drops = _assigned()["_DROP_STUDIO_LOOK"]
    assert sorted(drops) == sorted(
        f"ALTER TABLE theme_workspace_settings DROP COLUMN IF EXISTS {column};" for column in COLUMNS
    )


def test_the_model_declares_the_two_nullable_json_columns():
    table = ThemeWorkspaceSettings.__table__
    for column in COLUMNS:
        assert table.c[column].nullable and table.c[column].server_default is None
        assert isinstance(table.c[column].type, sa.JSON)


# --------------------------------------------------------------------------- the reserved id


def test_the_reserved_id_is_the_limits_files():
    assert contract.RESERVED_THEME_IDS == (STUDIO_LOOK_THEME_ID,) == ("automatos/studio",)


def _package_errors(theme_id: str) -> list:
    data = build.build_package(replace={"theme.json": build.changed_manifest({"id": theme_id})})
    try:
        read_theme_package(data)
    except ThemePackageError as exc:
        return exc.errors
    return []


def test_no_package_may_take_the_reserved_id():
    errors = _package_errors(STUDIO_LOOK_THEME_ID)
    assert [(error["code"], error["path"]) for error in errors] == [(RESERVED_THEME_ID, "theme.json#id")]
    assert "kept by Automatos" in errors[0]["message"]


def test_a_neighbouring_id_is_any_themes():
    assert _package_errors("automatos/studio-two") == []
    assert _package_errors("acme/studio") == []


@pytest.fixture
def db():
    engine = sa.create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    with engine.begin() as conn:
        conn.execute(sa.text("CREATE TABLE users (id INTEGER PRIMARY KEY, clerk_user_id TEXT, email TEXT)"))
        conn.execute(sa.text("CREATE TABLE workspaces (id TEXT PRIMARY KEY, owner_id INTEGER)"))
        conn.execute(sa.text(
            "CREATE TABLE workspace_members (workspace_id TEXT, user_id INTEGER, role TEXT, is_active BOOLEAN)"
        ))
        conn.execute(sa.text("INSERT INTO users VALUES (:pk, :clerk, :email)"),
                     {"pk": ANN[0], "clerk": ANN[1], "email": f"{ANN[1]}@example.test"})
        conn.execute(sa.text("INSERT INTO workspace_members VALUES (:ws, :pk, 'viewer', 1)"),
                     {"ws": str(WS_A), "pk": ANN[0]})
    ThemePackage.metadata.create_all(engine, tables=[ThemePackage.__table__, ThemeInstallation.__table__,
                                                     ThemeLook.__table__])
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _client(db) -> TestClient:
    app = FastAPI()
    app.include_router(looks_api.router)
    user = UserContext(id=ANN[1], email=f"{ANN[1]}@example.test", clerk_user_id=ANN[1])
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=WS_A, user=user, auth_type="clerk")

    def _db():
        yield db

    app.dependency_overrides[get_db] = _db
    return TestClient(app)


def test_the_looks_route_never_serves_or_writes_the_studio_look(db):
    # Even a row that names the id (written before the reader refused it) changes nothing.
    package = ThemePackage(
        theme_id=STUDIO_LOOK_THEME_ID, version="1.0.0", owner_type="workspace", workspace_id=WS_A, digest="ab" * 32,
        manifest={"id": STUDIO_LOOK_THEME_ID}, file_manifest={}, storage_prefix="themes/x/",
    )
    db.add(package)
    db.commit()
    db.add(ThemeInstallation(workspace_id=WS_A, theme_id=STUDIO_LOOK_THEME_ID, package_id=package.id))
    stored = {"fonts": {"heading": "newsreader"}}
    db.add(ThemeLook(workspace_id=WS_A, user_id=ANN[0], theme_id=STUDIO_LOOK_THEME_ID, looks=[], active=stored))
    db.commit()
    client = _client(db)
    assert client.get(STUDIO_URL).status_code == 404
    assert client.put(STUDIO_URL, json={"looks": [], "active": None}).status_code == 404
    row = db.query(ThemeLook).one()
    assert (row.looks, row.active) == ([], stored)
