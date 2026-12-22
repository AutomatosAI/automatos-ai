"""PRD-313 US-401 — the feed: a reader that stops and goes on misses nothing and gets nothing twice, on PostgreSQL."""
from __future__ import annotations

import re
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.orm import Session

from api.admin_products import ProductCreate
from api.api_keys import ApiKeyCreateRequest
from api.audit_feed import ONLY_THIS_SCOPE, operator_router, router
from config import config
from core.auth.scopes import AUDIT_READ, GOVERNANCE_READ, VALID_PERMISSIONS
from core.auth.super_admin import require_system_admin
from core.database.database import engine
from core.monitoring.request_context import RequestContextMiddleware
from core.services.api_key_service import ApiKeyService
from core.workspaces.audit import AuditLog, AuditService
from core.workspaces.audit_canonical import row_hash
from core.workspaces.audit_maintenance import RETENTION, maintenance
from services import audit_feed, audit_retention
from services.audit_check import snapshot
from services.audit_erasure import erase_person
from services.audit_feed import AnotherLog, Cursor, read_feed
from services.audit_sealing import seal_new_rows
from services.audit_state import READ, state
from tests.helpers_audit_rows import forget_every_seal, remove_audit_rows
from tests.helpers_prd313 import as_person, committed_world, signed_in_api

FEED = "/api/v1/governance/audit/feed"
A_YEAR = timedelta(days=400)


@pytest.fixture(autouse=True)
def key(monkeypatch):
    forget_every_seal()
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "feed-" + "k" * 32)
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEYS_PREVIOUS", "")
    yield
    forget_every_seal()


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


@pytest.fixture
def db(world):
    with Session(bind=engine) as session:
        yield session
        session.rollback()


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router)
    app.add_middleware(RequestContextMiddleware)
    return TestClient(app)


def _write(db, world, count=1, *, at=None, **fields):
    rows = [AuditService(db).add(world.workspace, None, "agent:updated", actor_type="system", **fields) for _ in range(count)]
    for row in rows:
        if at is not None:
            row.created_at = at
    db.commit()
    return [row.id for row in rows]


def _mint(db, world, *scopes, key_type="server"):
    return ApiKeyService.create_api_key(db, uuid.UUID(world.workspace), "Monitoring", key_type=key_type, permissions=list(scopes))


def _ask(client, key, **asked):
    return client.get(FEED, params=asked, headers={"Authorization": f"Bearer {key}"})


def _read(world, after=None, limit=1000):
    with snapshot() as log:
        return read_feed(log, world.workspace, after, limit)


def _all(world, after=None, limit=2):
    got = []
    while True:
        page = _read(world, after, limit)
        got += [row["id"] for row in page.rows]
        after = page.next
        if not page.more:
            return got, after


# --- nothing missed, nothing twice ------------------------------------------------------------------------------------


@pytest.mark.parametrize("limit", (1, 2, 3, 7, 1000))
def test_every_row_comes_once_whatever_the_page(db, world, limit):
    wrote = []
    for count in (3, 1, 5):
        wrote += _write(db, world, count)
        seal_new_rows(db)
    got, after = _all(world, limit=limit)
    assert got == wrote
    assert _all(world, after, limit) == ([], after)
    later = _write(db, world, 2)
    assert _all(world, after, limit)[0] == []  # not sealed yet
    seal_new_rows(db)
    assert _all(world, after, limit)[0] == later


def test_a_reader_can_go_on_from_any_row(db, world):
    wrote = _write(db, world, 3)
    seal_new_rows(db)
    wrote += _write(db, world, 2)
    seal_new_rows(db)
    rows = _read(world).rows
    for at, row in enumerate(rows):
        assert [each["id"] for each in _read(world, Cursor.read(row["cursor"])).rows] == wrote[at + 1:]


def test_a_row_that_was_saved_late_is_not_missed(db, world):
    """It got its number and time first, and was saved after the reader had gone past both."""
    with Session(bind=engine) as slow:
        late = AuditService(slow).add(world.workspace, None, "agent:created", actor_type="system")
        slow.flush()
        before = _write(db, world, 2)
        seal_new_rows(db)
        got, after = _all(world)
        assert got == before and late.id < before[0]
        slow.commit()
        late_id = late.id
    seal_new_rows(db)
    assert _all(world, after)[0] == [late_id]


def test_a_row_is_as_it_is_kept(db, world):
    _write(db, world, resource_type="agent", resource_id="7", resource_name="Ada", details={"n": 1})
    seal_new_rows(db)
    [row] = _read(world).rows
    kept = db.query(AuditLog).filter(AuditLog.id == row["id"]).one()
    assert (row["resource_name"], row["details"], row["signature"], row["seal"]) == ("Ada", {"n": 1}, kept.signature, 1)
    assert set(row) == {column.name for column in AuditLog.__table__.columns} | {"cursor", "seal", "row_hash"}
    assert row["row_hash"] == row_hash({**row, "created_at": kept.created_at})


# --- what retention removed first -------------------------------------------------------------------------------------


def _old(db, world, count):
    """Rows of long ago in one seal, which is as old."""
    ids = _write(db, world, count, at=datetime.utcnow() - A_YEAR)
    seal_new_rows(db, now=datetime.now(timezone.utc) - A_YEAR)
    return ids


def test_the_reader_is_told_which_rows_expired_first(db, world):
    old = _write(db, world, 2, at=datetime.utcnow() - A_YEAR)
    new = _write(db, world, 1)
    seal_new_rows(db)
    audit_retention.sweep_expired_audit_logs(db)
    page = _read(world)
    assert [row["id"] for row in page.rows] == new
    assert (page.removed["rows"], page.removed["seals"], page.missing) == (len(old), None, None)
    [receipt] = page.removed["receipts"]
    assert receipt["kind"] == "rows_expired" and receipt["body"]["rows"] == 2 and receipt["signature"]
    assert _read(world, page.next).removed is None  # said once


def test_the_reader_is_told_which_seals_expired_first(db, world):
    first = _old(db, world, 3)
    after = Cursor.read(_read(world).rows[0]["cursor"])  # it stopped after one of the three
    _old(db, world, 1)
    new = _write(db, world, 1)
    seal_new_rows(db)
    audit_retention.sweep_expired_audit_logs(db)
    for start, seals in ((None, {"first": 1, "last": 2}), (after, {"first": 1, "last": 2}),
                         (Cursor(1, None, after.seal_hash), {"first": 2, "last": 2})):
        page = _read(world, start)
        assert page.rows[0]["id"] == new[0] and (page.removed["seals"], page.removed["rows"], page.missing) == (seals, None, None), start
        assert [each["kind"] for each in page.removed["receipts"]] == ["seals_expired"]
    assert len(first) == 3


def test_a_page_of_rows_that_all_expired_says_to_go_on(db, world):
    _write(db, world, 3, at=datetime.utcnow() - A_YEAR)
    new = _write(db, world, 1)
    seal_new_rows(db)
    audit_retention.sweep_expired_audit_logs(db)
    page = _read(world, limit=2)
    assert (page.rows, page.more, page.removed["rows"]) == ([], True, 2)
    assert _all(world)[0] == new


def test_a_row_that_somebody_removed_is_missing_and_not_expired(db, world):
    ids = _write(db, world, 3)
    seal_new_rows(db)
    with maintenance(db, RETENTION):
        db.execute(text("DELETE FROM audit_logs WHERE id = :id"), {"id": ids[1]})
    db.commit()
    page = _read(world)
    assert [row["id"] for row in page.rows] == [ids[0], ids[2]]
    assert page.removed is None and page.missing == {"rows": 1, "row_ids": [ids[1]], "seals": 0}


def test_a_seal_that_somebody_removed_is_missing(db, world):
    for _ in range(3):
        _write(db, world)
        seal_new_rows(db)
    with maintenance(db, RETENTION):
        of = {"w": world.workspace}
        db.execute(text("DELETE FROM audit_seal_rows WHERE seal_id IN (SELECT id FROM audit_seals WHERE workspace_id = :w AND number = 2)"), of)
        db.execute(text("DELETE FROM audit_seals WHERE workspace_id = :w AND number = 2"), of)
    db.commit()
    page = _read(world)
    assert len(page.rows) == 2 and page.removed is None and page.missing["seals"] == 1


def test_a_receipt_that_cannot_be_checked_says_so(db, world, monkeypatch):
    _write(db, world, 1, at=datetime.utcnow() - A_YEAR)
    _write(db, world, 1)
    seal_new_rows(db)
    audit_retention.sweep_expired_audit_logs(db)
    assert [each["verified"] for each in _read(world).removed["receipts"]] == [True]
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "another-" + "k" * 32)
    assert [each["verified"] for each in _read(world).removed["receipts"]] == [False]


def test_a_page_ends_before_it_is_too_big(db, world, monkeypatch):
    monkeypatch.setattr(audit_feed, "_MOST_TEXT", 250)
    ids = _write(db, world, 5, details={"said": "x" * 100})
    seal_new_rows(db)
    page = _read(world)
    assert len(page.rows) == 2 and page.more and _all(world, limit=1000)[0] == ids
    monkeypatch.setattr(audit_feed, "_MOST_TEXT", 1)
    assert _all(world, limit=1000)[0] == ids  # one at least


def test_an_unsigned_receipt_explains_nothing_in_a_signed_log(db, world):
    ids = _write(db, world, 2)
    seal_new_rows(db)
    with maintenance(db, RETENTION):
        db.execute(text("DELETE FROM audit_logs WHERE id = :id"), {"id": ids[0]})
        db.execute(text("INSERT INTO audit_receipts (id, kind, workspace_id, body) VALUES (:id, 'rows_expired', :w, "
                        "jsonb_build_object('rows', 1, 'ids', jsonb_build_array(jsonb_build_array(CAST(:row AS int), CAST(:row AS int)))))"),
                   {"id": uuid.uuid4(), "w": world.workspace, "row": ids[0]})
    db.commit()
    page = _read(world)
    assert page.removed is None and page.missing["row_ids"] == [ids[0]]


# --- cursors ----------------------------------------------------------------------------------------------------------


def test_a_cursor_from_another_log_is_refused(db, world, client):
    _write(db, world)
    seal_new_rows(db)
    page = _read(world)
    for other in (Cursor(1, None, "0" * 16), Cursor(9, None, page.next.seal_hash)):
        with pytest.raises(AnotherLog):
            _read(world, other)
    key = _mint(db, world, AUDIT_READ)["key"]
    assert _ask(client, key, after=f"9.end.{'0' * 16}").status_code == 409


@pytest.mark.parametrize("given", ("1", "1.end", "x.end." + "0" * 16, "9999999999.end." + "0" * 16, "1.1." + "0" * 15,
                                   "1.end." + "0" * 16 + "\n", "٣.end." + "0" * 16))
def test_what_is_not_a_cursor_is_refused(db, world, client, given):
    assert _ask(client, _mint(db, world, AUDIT_READ)["key"], after=given).status_code == 422


def test_an_empty_log(world, db, client):
    remove_audit_rows(db, "workspace_id = CAST(:w AS uuid)", w=world.workspace)
    db.commit()
    assert _ask(client, _mint(db, world, AUDIT_READ)["key"]).json() == {
        "rows": [], "next": None, "more": False, "removed": None, "missing": None}


# --- the key ----------------------------------------------------------------------------------------------------------


def test_the_key_reads_its_own_workspace_and_leaves_a_row(db, world, client):
    with committed_world() as other:
        _write(db, other)
        wrote = _write(db, world)
        seal_new_rows(db)
        made = _mint(db, world, AUDIT_READ)
        answers = [_ask(client, made["key"]).json() for _ in range(2)]
    assert [row["id"] for row in answers[0]["rows"]] == wrote == [row["id"] for row in answers[1]["rows"]]
    [read] = db.query(AuditLog).filter(AuditLog.workspace_id == world.workspace, AuditLog.action == READ).all()
    assert read.actor_type == "api_key" and read.details["feed"] is True and made["id"] in str(read.details)


def test_only_a_key_with_this_scope_alone_is_answered(db, world, client):
    for scopes in ((AUDIT_READ, GOVERNANCE_READ), (GOVERNANCE_READ,), tuple(VALID_PERMISSIONS), ()):
        assert _ask(client, _mint(db, world, *scopes)["key"]).status_code == 403, scopes
    assert _ask(client, _mint(db, world, AUDIT_READ, key_type="public")["key"]).status_code == 403
    assert _ask(client, "a-persons-session").status_code == 403
    assert client.get(FEED).status_code == 401


def test_a_modules_key_is_refused(db, world, client):
    made = _mint(db, world, AUDIT_READ)
    db.execute(text("UPDATE sdk_api_keys SET module_id = 'acme' WHERE id = CAST(:id AS uuid)"), {"id": made["id"]})
    db.commit()
    assert _ask(client, made["key"]).status_code == 403


def test_the_routes_that_ask_for_no_scope_refuse_the_key(db, world, monkeypatch):
    """The widget plane takes any key of the workspace, and some of its routes ask for no scope."""
    from api.widgets.blog import router as blog
    from api.widgets.callback import router as callback
    from api.widgets.config import router as widget_config
    from api.widgets.session import router as session

    monkeypatch.setattr("api.widgets.session.WIDGET_TOKEN_SECRET", "planted-" + "w" * 32)
    app, routers = FastAPI(), (blog, callback, widget_config, session)
    for each in routers:
        app.include_router(each)
    plain, key = TestClient(app), _mint(db, world, AUDIT_READ)["key"]
    signed_in = {"Authorization": f"Bearer {key}"}
    body = {"api_key": key, "phone": "+447700900123", "session_id": "s", "name": "x"}
    asked = {f"{method} {route.path}": plain.request(method, route.path.replace("{slug}", "a"), headers=signed_in, json=body)
             for each in routers for route in each.routes for method in route.methods - {"HEAD", "OPTIONS"}}
    assert len(asked) >= 4
    assert {route: answer.status_code for route, answer in asked.items() if answer.status_code not in (401, 403)} == {}


def test_every_place_that_takes_a_key_is_known():
    """A new one has to ask for a scope, or refuse this key as the widget plane does."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    takes = {path.relative_to(root).as_posix(): path.read_text() for folder in ("api", "core", "modules", "services", "consumers")
             for path in (root / folder).rglob("*.py") if ".validate_api_key(" in path.read_text()}
    assert sorted(takes) == ["api/widgets/auth.py", "api/widgets/blog.py", "api/widgets/session.py", "core/auth/hybrid.py"]
    assert all(text.count(".validate_api_key(") == text.count("    refuse_on_widget_plane(") for path, text in takes.items() if "widgets" in path)


def test_no_other_route_takes_the_scope():
    """What the key can reach is what asks for its scope, and that is the feed."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    asks = [path.relative_to(root).as_posix() for folder in ("api", "core", "modules", "services", "consumers") for path in (root / folder).rglob("*.py")
            if re.search(r"\bAUDIT_READ\b|[\"']audit:read[\"']", path.read_text())]
    assert sorted(asks) == ["api/admin_products.py", "api/api_keys.py", "api/audit_feed.py", "core/auth/module_key_gate.py", "core/auth/scope_descriptions.py",
                            "core/auth/scopes.py", "services/audit_state.py", "services/module_host/manifest.py"]


def test_the_scope_goes_on_a_key_alone():
    assert ApiKeyCreateRequest(name="Monitoring", permissions=[AUDIT_READ]).permissions == [AUDIT_READ]
    with pytest.raises(ValidationError, match="no other scope"):
        ApiKeyCreateRequest(name="Monitoring", permissions=[AUDIT_READ, GOVERNANCE_READ])
    with pytest.raises(ValidationError, match="cannot have audit:read"):
        ProductCreate(slug="acme", name="Acme", key_scopes=[AUDIT_READ])
    assert ONLY_THIS_SCOPE


# --- rows with no workspace, and erasures -------------------------------------------------------------------------------


def test_rows_with_no_workspace_are_the_operators_alone(db, world, client):
    AuditService(db).add(None, None, "gdpr:erasure", actor_type="system", resource_type="workspace")
    _write(db, world)
    seal_new_rows(db)
    assert all(row["workspace_id"] == world.workspace for row in _ask(client, _mint(db, world, AUDIT_READ)["key"]).json()["rows"])
    operator = signed_in_api(as_person(world), operator_router, sign_in=require_system_admin)
    rows = operator.get("/api/admin/audit/feed").json()["rows"]
    assert rows and {row["workspace_id"] for row in rows} == {None} and "gdpr:erasure" in {row["action"] for row in rows}


def test_what_an_erasure_emptied_comes_empty(db, world):
    AuditService(db).add(world.workspace, world.person, "agent:updated", actor_type="user", ip_address="203.0.113.9")
    db.commit()
    seal_new_rows(db)
    erase_person(db, world.person, reference="r-1")
    db.commit()
    [row] = [each for each in _read(world).rows if each["action"] == "agent:updated"]
    assert row["actor_erased"] and (row["user_id"], row["ip_address"], row["actor_salt"]) == (None, None, None)


def test_a_reader_with_a_copy_hears_of_an_erasure(db, world):
    AuditService(db).add(world.workspace, world.person, "agent:updated", actor_type="user")
    db.commit()
    seal_new_rows(db)
    after = _read(world).next
    erase_person(db, world.person, reference="r-1")
    db.commit()
    seal_new_rows(db)
    [row] = _read(world, after).rows
    assert (row["action"], row["user_id"], row["details"]) == (
        "audit:person_erased", None, {"reference": "r-1", "rows_they_made": 1, "rows_that_named_them": 0})


# --- the line above the log ---------------------------------------------------------------------------------------------


def test_the_state_says_how_far_behind_a_reader_is(db, world, client):
    assert state(db, world.workspace)["feeds"] == []
    _write(db, world, 2)
    seal_new_rows(db)
    made = _mint(db, world, AUDIT_READ)
    first = _ask(client, made["key"], limit=1).json()
    [feed] = state(db, world.workspace)["feeds"]
    assert feed["name"] == "Monitoring" and feed["read_at"] and feed["more_since"]  # one of the seal's two
    second = _ask(client, made["key"], after=first["next"]).json()
    assert not second["more"] and state(db, world.workspace)["feeds"][0]["more_since"] is None
    seal_new_rows(db)  # the row that says it was read
    assert state(db, world.workspace)["feeds"][0]["more_since"]
    db.execute(text("UPDATE sdk_api_keys SET expires_at = now() - interval '1 day' WHERE id = CAST(:id AS uuid)"), {"id": made["id"]})
    db.commit()
    assert state(db, world.workspace)["feeds"][0]["more_since"]  # it stopped, and that is what to know
    assert ApiKeyService.revoke_api_key(db, uuid.UUID(made["id"]), uuid.UUID(world.workspace))
    assert state(db, world.workspace)["feeds"] == []


def test_the_migration_makes_what_the_model_declares():
    from tests.test_prd313_w2_migrations import _load

    def shape(conn):
        return [conn.execute(text(statement)).all() for statement in (
            "SELECT column_name, data_type, is_nullable FROM information_schema.columns WHERE table_name = 'audit_feed_readers' ORDER BY 1",
            "SELECT indexdef FROM pg_indexes WHERE tablename = 'audit_feed_readers' ORDER BY 1",
            "SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid::regclass::text = 'audit_feed_readers' "
            "AND contype <> 'n' ORDER BY 1")]

    with engine.connect() as conn:
        transaction = conn.begin()
        migration, declared = _load("prd313_w4_feed_readers_20261222", conn), shape(conn)
        migration.upgrade()
        assert shape(conn) == declared and len(declared[0]) == 5
        migration.downgrade()
        assert shape(conn) == [[], [], []]
        migration.upgrade()
        assert shape(conn) == declared
        transaction.rollback()
