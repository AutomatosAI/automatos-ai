"""PRD-274 §5.1, §8-8: a product reads the callback signing secret of a workspace it made, with its own key.

``GET /api/products/{id}/workspaces/{workspace_id}/callback-signing-secret`` answers ``{"secret": "whsec_…"}``:
the secret the workspace's run callbacks are signed with, made on first use and the same on every read after.
Another product's workspace, a closed one and an unknown one all answer 404 with one body. Only the product's
own key reaches it: another product's key, the workspace's own key (server or public), a made-up bearer and no
key are each 401. Each read is in the owner workspace's audit log, with the caller's address and user agent and
without the secret, before the secret is answered: when that row can't be written the answer is 503 and the
secret is nowhere in it. The answer is never cached (``Cache-Control: no-store``).
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from api.products import NOT_RECORDED, router
from config import config
from core.database.database import get_db
from core.models.products import Product
from services import run_callbacks
from services.product_signing_secret import READ_ACTION
from services.products import mint_key
from tests.helpers_audit_rows import remove_audit_rows


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url
    from core.models.run_callbacks import WorkspaceSigningSecret

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    for table in (Product.__table__, WorkspaceSigningSecret.__table__):  # a test database built before these
        table.create(eng, checkfirst=True)
    with eng.begin() as conn:
        conn.execute(text("ALTER TABLE products ADD COLUMN IF NOT EXISTS reuse_existing_key BOOLEAN NOT NULL "
                          "DEFAULT true"))
        conn.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS uq_workspaces_product_external_id ON workspaces "
                          "((settings->>'product_id'), (settings->>'source_external_id')) "
                          "WHERE settings->>'product_id' IS NOT NULL"))
    yield eng
    eng.dispose()


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setattr(config, "PRODUCTS_ENABLED", True)


@pytest.fixture
def world(new_session):
    """An owner workspace and a product factory; every workspace they make is swept after."""
    owner, made = str(uuid.uuid4()), []
    s = new_session()
    s.execute(text("INSERT INTO workspaces (id, name) VALUES (CAST(:id AS uuid), 'secret-owner')"), {"id": owner})
    s.commit()
    s.close()

    def product(**fields):
        key = mint_key()
        row = Product(**{"slug": f"secret-{uuid.uuid4().hex[:8]}", "name": "Support desk",
                         "owner_workspace_id": uuid.UUID(owner), "key_hash": key.key_hash,
                         "key_prefix": key.key_prefix, "key_scopes": ["agents:execute"], **fields})
        s = new_session()
        s.add(row)
        s.commit()
        s.close()
        made.append(str(row.id))
        return SimpleNamespace(id=str(row.id), key=key.plaintext)

    yield SimpleNamespace(owner=owner, product=product)
    _sweep(new_session, owner, made)


def _sweep(new_session, owner, products):
    s = new_session.sweep()
    theirs = "SELECT id FROM workspaces WHERE settings->>'product_id' = ANY(:p)"
    for table in ("workspace_signing_secrets", "sdk_api_keys"):
        s.execute(text(f"DELETE FROM {table} WHERE workspace_id IN ({theirs})"), {"p": products})  # noqa: S608
    s.execute(text(f"DELETE FROM workspaces WHERE id IN ({theirs})"), {"p": products})  # noqa: S608
    remove_audit_rows(s, "workspace_id = CAST(:o AS uuid)", o=owner)
    s.execute(text("DELETE FROM products WHERE owner_workspace_id = CAST(:o AS uuid)"), {"o": owner})
    s.execute(text("DELETE FROM workspaces WHERE id = CAST(:o AS uuid)"), {"o": owner})
    s.commit()
    s.close()


@pytest.fixture
def client(new_session):
    app = FastAPI()
    app.include_router(router)

    def db():
        s = new_session()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = db
    return TestClient(app)


def _as(key):
    return {"Authorization": f"Bearer {key}"}


def _open(client, product, external_id="acme-store", **fields):
    made = client.post(f"/api/products/{product.id}/workspaces", headers=_as(product.key),
                       json={"external_id": external_id, "name": external_id, **fields})
    assert made.status_code == 201
    return made.json()


def _secret(client, product, workspace_id, key=None, **headers):
    return client.get(f"/api/products/{product.id}/workspaces/{workspace_id}/callback-signing-secret",
                      headers={**_as(product.key if key is None else key), **headers})


def _audit_rows(new_session, owner):
    s = new_session()
    try:
        return s.execute(text("SELECT action, resource_id, details::text, ip_address, user_agent FROM audit_logs "
                              "WHERE workspace_id = CAST(:o AS uuid)"), {"o": owner}).all()
    finally:
        s.close()


def test_the_products_own_workspace_answers_its_signing_secret_the_same_on_every_read(client, world, new_session):
    product = world.product()
    made = _open(client, product)
    first, again = _secret(client, product, made["workspace_id"]), _secret(client, product, made["workspace_id"])
    assert first.status_code == again.status_code == 200
    assert set(first.json()) == {"secret"} and first.json()["secret"].startswith(run_callbacks.SECRET_PREFIX)
    assert again.json() == first.json() and first.headers["Cache-Control"] == "no-store"
    s = new_session()
    try:
        assert run_callbacks.signing_secret(s, made["workspace_id"]) == first.json()["secret"]  # what callbacks sign with
    finally:
        s.close()


def test_each_read_is_in_the_owner_workspaces_audit_log_without_the_secret(client, world, new_session, monkeypatch):
    monkeypatch.setattr("core.security.client_ip.client_ip", lambda request: "203.0.113.7")
    product = world.product()
    made = _open(client, product)
    secret = _secret(client, product, made["workspace_id"], **{"User-Agent": "acme-backend/1.0"}).json()["secret"]
    rows = _audit_rows(new_session, world.owner)
    assert [(action, resource) for action, resource, *_ in rows] == [(READ_ACTION, made["workspace_id"])]
    assert secret not in rows[0][2]
    assert (rows[0][3], rows[0][4]) == ("203.0.113.7", "acme-backend/1.0")


def test_a_read_the_audit_log_cannot_record_is_503_without_the_secret(client, world, new_session, monkeypatch):
    product = world.product()
    made = _open(client, product)
    monkeypatch.setattr("core.workspaces.audit.AuditService.save", lambda self, *args, **fields: None)
    refused = _secret(client, product, made["workspace_id"])
    assert (refused.status_code, refused.json()) == (503, {"detail": NOT_RECORDED})
    s = new_session()
    try:
        secret = run_callbacks.signing_secret(s, made["workspace_id"])
    finally:
        s.close()
    assert secret not in refused.text and run_callbacks.SECRET_PREFIX not in refused.text
    assert _audit_rows(new_session, world.owner) == []


def test_another_products_workspace_is_404_with_the_body_of_an_unknown_one(client, world):
    product, other = world.product(), world.product()
    theirs = _open(client, other)
    refused, unknown = _secret(client, product, theirs["workspace_id"]), _secret(client, product, uuid.uuid4())
    assert refused.status_code == unknown.status_code == 404
    assert refused.json() == unknown.json()


def test_a_closed_workspace_is_404_with_the_body_of_an_unknown_one(client, world):
    product = world.product()
    made = _open(client, product)
    assert client.delete(f"/api/products/{product.id}/workspaces/{made['workspace_id']}",
                         headers=_as(product.key)).status_code == 202
    refused, unknown = _secret(client, product, made["workspace_id"]), _secret(client, product, uuid.uuid4())
    assert refused.status_code == 404 and refused.json() == unknown.json()


@pytest.mark.parametrize("key_type", ["server", "public"])
def test_only_the_products_own_key_reaches_it(client, world, key_type):
    product, other = world.product(key_type=key_type), world.product()
    made = _open(client, product, allowed_domains=["https://acme.example"])
    workspace_id = made["workspace_id"]
    assert made["api_key"].startswith("ak_srv_" if key_type == "server" else "ak_pub_")
    for wrong in (other.key, made["api_key"], "ak_prod_" + "0" * 64, ""):
        assert _secret(client, product, workspace_id, key=wrong).status_code == 401, wrong[:8]
    url = f"/api/products/{product.id}/workspaces/{workspace_id}/callback-signing-secret"
    assert client.get(url).status_code == 401
    assert client.get(url, headers={"Authorization": made["api_key"]}).status_code == 401  # no Bearer scheme


def test_off_the_route_answers_404(client, world, monkeypatch):
    product = world.product()
    made = _open(client, product)
    monkeypatch.setattr(config, "PRODUCTS_ENABLED", False)
    assert _secret(client, product, made["workspace_id"]).status_code == 404
