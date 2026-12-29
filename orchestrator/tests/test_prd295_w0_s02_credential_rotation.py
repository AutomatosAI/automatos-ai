"""PRD-295 Wave 0 · S0.2 (PRD-281 Wave 1 + durable re-encrypt): credential key rotation & fail-closed startup.

Proves:
- Multi-key decryption via ``CREDENTIAL_ENCRYPTION_KEYS_PREVIOUS`` (newest encrypts, older decrypts)
- Malformed keys rejected with setting name and never echoing any key material
- Fail-closed startup: auto-generation only on fresh ``local`` with 0 stored values; refuses missing
  key on ``saas``/``enterprise`` or on ``local`` with stored data; refuses mismatched key without
  logging ciphertext or plaintext
- Single shared ``EncryptionService`` guard (no direct ``EncryptionService(`` outside ``encryption.py``)
- End-to-end 4-step rotation across stores with CAS concurrent-update preservation, unreadable-row
  accounting, key-usage report reaching zero, and old key unable to read rewritten rows
- Admin step-up route enforcement (non-admin 403, admin + step-up enqueues job, never leaks keys)
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
import sqlalchemy as sa
from cryptography.fernet import Fernet
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import api.admin_credential_rotation as rot_api
from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.credentials import encryption as enc_mod
from core.credentials.rotation import (
    EncryptedStoreSpec,
    get_encrypted_stores,
    reencrypt_all_stores,
    report_key_usage,
    verify_credential_key_at_startup,
    verify_credential_key_on_boot,
)
from core.database.database import get_db

CREDENTIAL_ROTATION_STEP_UP_ROUTES = {
    ("POST", "/api/admin/credentials/rotate/reencrypt"),
    ("POST", "/api/admin/credentials/rotate/report"),
}


def _make_key() -> str:
    return Fernet.generate_key().decode("utf-8")


@pytest.fixture(autouse=True)
def _clean_singleton():
    enc_mod.reset_encryption_service()
    yield
    enc_mod.reset_encryption_service()


def _configure_keys(monkeypatch, *, primary: str | None, previous: str = "", edition: str = "local", key_file: Path):
    monkeypatch.setattr(config, "CREDENTIAL_ENCRYPTION_KEY", primary, raising=False)
    monkeypatch.setattr(config, "CREDENTIAL_ENCRYPTION_KEYS_PREVIOUS", previous, raising=False)
    monkeypatch.setattr(config, "CREDENTIAL_KEY_FILE", str(key_file), raising=False)
    monkeypatch.setattr(config, "AUTH_EDITION", edition, raising=False)


def test_single_key_backward_compat_and_multi_key_decryption(tmp_path, monkeypatch):
    key1, key2 = _make_key(), _make_key()
    _configure_keys(monkeypatch, primary=key1, previous="", key_file=tmp_path / ".key")
    svc1 = enc_mod.EncryptionService()
    token_k1 = svc1.encrypt("secret-payload-v1")
    assert svc1.decrypt(token_k1) == "secret-payload-v1"
    assert svc1.is_encrypted_with_primary(token_k1) is True

    _configure_keys(monkeypatch, primary=key2, previous=key1, key_file=tmp_path / ".key")
    svc2 = enc_mod.EncryptionService()
    assert svc2.decrypt(token_k1) == "secret-payload-v1"
    assert svc2.is_encrypted_with_primary(token_k1) is False

    token_k2 = svc2.encrypt("secret-payload-v2")
    assert svc2.is_encrypted_with_primary(token_k2) is True
    assert svc2.get_key_info()["previous_keys_count"] == 1
    assert key1 not in str(svc2.get_key_info()) and key2 not in str(svc2.get_key_info())

    rewritten, changed = svc2.rotate_token(token_k1)
    assert changed is True
    assert svc2.is_encrypted_with_primary(rewritten) is True
    assert svc2.decrypt(rewritten) == "secret-payload-v1"
    # Second rotate is a no-op
    again, changed_again = svc2.rotate_token(rewritten)
    assert changed_again is False and again == rewritten


def test_malformed_key_names_setting_and_redacts_value(tmp_path, monkeypatch):
    bad = "not-a-valid-fernet-key-MARKER-999"
    _configure_keys(monkeypatch, primary=bad, key_file=tmp_path / ".key")
    with pytest.raises(enc_mod.EncryptionKeyError) as exc:
        enc_mod.EncryptionService()
    assert "CREDENTIAL_ENCRYPTION_KEY" in str(exc.value)
    assert bad not in str(exc.value)

    _configure_keys(monkeypatch, primary=_make_key(), previous=bad, key_file=tmp_path / ".key")
    with pytest.raises(enc_mod.EncryptionKeyError) as exc2:
        enc_mod.EncryptionService()
    assert "CREDENTIAL_ENCRYPTION_KEYS_PREVIOUS" in str(exc2.value)
    assert bad not in str(exc2.value)


def test_rotate_key_in_memory_promotes_new_primary(tmp_path, monkeypatch):
    key1, key2 = _make_key(), _make_key()
    _configure_keys(monkeypatch, primary=key1, key_file=tmp_path / ".key")
    svc = enc_mod.EncryptionService()
    ct1 = svc.encrypt("alpha")
    svc.rotate_key(key2.encode("utf-8"))
    assert svc.decrypt(ct1) == "alpha"
    assert svc.is_encrypted_with_primary(ct1) is False
    ct2 = svc.encrypt("beta")
    assert svc.is_encrypted_with_primary(ct2) is True


@pytest.mark.parametrize("edition", ["enterprise", "saas"])
def test_missing_key_refuses_to_auto_generate_outside_local(tmp_path, monkeypatch, edition):
    key_file = tmp_path / ".key"
    _configure_keys(monkeypatch, primary=None, edition=edition, key_file=key_file)
    with pytest.raises(enc_mod.EncryptionKeyError) as exc:
        enc_mod.EncryptionService()
    assert "CREDENTIAL_ENCRYPTION_KEY" in str(exc.value)
    assert not key_file.exists()


def _sqlite_kv_store():
    engine = sa.create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    meta = sa.MetaData()
    tbl = sa.Table(
        "secret_rows",
        meta,
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("ciphertext", sa.Text, nullable=False),
    )
    meta.create_all(engine)
    session_factory = sessionmaker(bind=engine)

    def _fetch(db, last_id, limit):
        stmt = sa.select(tbl.c.id, tbl.c.ciphertext).order_by(tbl.c.id.asc()).limit(limit)
        if last_id is not None:
            stmt = stmt.where(tbl.c.id > last_id)
        rows = [(r[0], r[1]) for r in db.execute(stmt).fetchall()]
        next_cursor = rows[-1][0] if len(rows) == limit else None
        return rows, next_cursor

    def _cas(db, row_id, old_val, new_val):
        res = db.execute(
            sa.update(tbl)
            .where(tbl.c.id == row_id, tbl.c.ciphertext == old_val)
            .values(ciphertext=new_val)
        )
        return res.rowcount == 1

    spec = EncryptedStoreSpec(
        name="test.secret_rows",
        table_name="secret_rows",
        schema=None,
        fetch_batch=_fetch,
        write_cas=_cas,
    )
    return session_factory, tbl, spec


def test_startup_probe_fails_on_missing_or_wrong_key_and_passes_on_fresh_local(tmp_path, monkeypatch, caplog):
    session_factory, tbl, spec = _sqlite_kv_store()
    key1, key2 = _make_key(), _make_key()
    key_file = tmp_path / "fresh" / ".key"

    # Fresh local with 0 rows auto-generates key
    _configure_keys(monkeypatch, primary=None, edition="local", key_file=key_file)
    with session_factory() as db:
        verify_credential_key_at_startup(db, stores=(spec,))
    assert key_file.exists()

    # Insert row encrypted with key1
    secret_plain = "TOP-SECRET-VALUE-DO-NOT-LOG"
    ct1 = Fernet(key1.encode()).encrypt(secret_plain.encode()).decode()
    with session_factory() as db:
        db.execute(sa.insert(tbl).values(id="row-1", ciphertext=ct1))
        db.commit()

    # Missing key with stored data fails closed even on local
    missing_file = tmp_path / "missing" / ".key"
    _configure_keys(monkeypatch, primary=None, edition="local", key_file=missing_file)
    enc_mod.reset_encryption_service()
    with session_factory() as db, pytest.raises(enc_mod.EncryptionKeyError) as exc_missing:
        verify_credential_key_at_startup(db, stores=(spec,))
    assert "CREDENTIAL_ENCRYPTION_KEY" in str(exc_missing.value)
    assert not missing_file.exists()

    # Wrong key fails closed and never logs plaintext or ciphertext
    _configure_keys(monkeypatch, primary=key2, previous="", edition="enterprise", key_file=missing_file)
    enc_mod.reset_encryption_service()
    with caplog.at_level(logging.DEBUG), session_factory() as db, pytest.raises(enc_mod.EncryptionKeyError):
        verify_credential_key_at_startup(db, stores=(spec,))
    assert secret_plain not in caplog.text
    assert ct1 not in caplog.text

    # Correct previous key passes probe
    _configure_keys(monkeypatch, primary=key2, previous=key1, edition="enterprise", key_file=missing_file)
    enc_mod.reset_encryption_service()
    with session_factory() as db:
        verify_credential_key_at_startup(db, stores=(spec,))


def test_end_to_end_four_step_rotation_with_cas_and_unreadable_row(tmp_path, monkeypatch):
    session_factory, tbl, spec = _sqlite_kv_store()
    key1, key2 = _make_key(), _make_key()

    _configure_keys(monkeypatch, primary=key1, previous="", key_file=tmp_path / ".key")
    svc1 = enc_mod.EncryptionService()
    with session_factory() as db:
        db.execute(sa.insert(tbl).values(id="a-1", ciphertext=svc1.encrypt("val-1")))
        db.execute(sa.insert(tbl).values(id="a-2", ciphertext=svc1.encrypt("val-2")))
        db.execute(sa.insert(tbl).values(id="a-3", ciphertext="corrupted-not-fernet"))
        db.commit()

    # Step 1: Add key2 as current, key1 as previous
    _configure_keys(monkeypatch, primary=key2, previous=key1, key_file=tmp_path / ".key")
    svc2 = enc_mod.EncryptionService()

    # Report before re-encrypt shows 2 previous, 1 unreadable, not safe
    with session_factory() as db:
        before = report_key_usage(db, encryption=svc2, stores=(spec,), batch_size=1)
    assert before["totals"] == {"primary": 0, "previous": 2, "unreadable": 1}
    assert before["safe_to_remove_previous_keys"] is False

    # Step 2: Re-encrypt in batches; simulate concurrent edit on a-2 via CAS check
    orig_write = spec.write_cas

    def _racy_cas(db, row_id, old_val, new_val):
        if row_id == "a-2":
            # User concurrently updated a-2 to a fresh primary-encrypted value
            db.execute(
                sa.update(tbl)
                .where(tbl.c.id == "a-2")
                .values(ciphertext=svc2.encrypt("user-concurrent-edit"))
            )
        return orig_write(db, row_id, old_val, new_val)

    racy_spec = EncryptedStoreSpec(
        name=spec.name,
        table_name=spec.table_name,
        schema=spec.schema,
        fetch_batch=spec.fetch_batch,
        write_cas=_racy_cas,
    )
    with session_factory() as db:
        res = reencrypt_all_stores(db, encryption=svc2, stores=(racy_spec,), batch_size=1)
    assert res["totals"]["rewritten"] == 1
    assert res["totals"]["skipped_concurrent"] == 1
    assert res["totals"]["unreadable"] == 1

    # Step 3: Report now shows 0 previous -> safe to remove key1
    with session_factory() as db:
        after = report_key_usage(db, encryption=svc2, stores=(spec,), batch_size=2)
    assert after["totals"] == {"primary": 2, "previous": 0, "unreadable": 1}
    assert after["safe_to_remove_previous_keys"] is True

    # Step 4: Remove key1; key2 reads both values (including concurrent edit); key1 alone fails!
    _configure_keys(monkeypatch, primary=key2, previous="", key_file=tmp_path / ".key")
    svc_key2_only = enc_mod.EncryptionService()
    with session_factory() as db:
        rows = dict(db.execute(sa.select(tbl.c.id, tbl.c.ciphertext)).fetchall())
    assert svc_key2_only.decrypt(rows["a-1"]) == "val-1"
    assert svc_key2_only.decrypt(rows["a-2"]) == "user-concurrent-edit"

    with pytest.raises(enc_mod.EncryptionKeyError):
        svc1.decrypt(rows["a-1"])


def test_single_encryption_service_guard():
    """PRD-281 US-103: no production code constructs ``EncryptionService(`` directly."""
    orch_root = Path(__file__).resolve().parents[1]
    offenders = []
    pattern = re.compile(r"\bEncryptionService\s*\(")
    for py_file in orch_root.rglob("*.py"):
        rel = py_file.relative_to(orch_root)
        if rel.parts[0] in ("tests", "alembic") or "__pycache__" in rel.parts:
            continue
        if rel == Path("core/credentials/encryption.py"):
            continue
        text = py_file.read_text(encoding="utf-8", errors="ignore")
        if pattern.search(text):
            offenders.append(str(rel))
    assert offenders == [], f"Use get_encryption_service() instead of EncryptionService(): {offenders}"


def test_admin_rotation_routes_enforce_admin_and_never_return_keys(tmp_path, monkeypatch):
    key1 = _make_key()
    _configure_keys(monkeypatch, primary=key1, key_file=tmp_path / ".key")
    app = FastAPI()
    app.include_router(rot_api.router)

    fake_db = SimpleNamespace(commit=lambda: None, query=lambda *_a, **_kw: SimpleNamespace(
        filter=lambda *_f, **_k: SimpleNamespace(order_by=lambda *_o: SimpleNamespace(first=lambda: None))
    ))
    app.dependency_overrides[get_db] = lambda: fake_db
    app.dependency_overrides[rot_api.STEP_UP] = lambda: None

    # Non-admin gets 403
    non_admin = RequestContext(
        workspace_id=uuid4(),
        user=SimpleNamespace(id=str(uuid4()), email="member@example.test", system_role="user"),
    )
    app.dependency_overrides[get_request_context_hybrid] = lambda: non_admin
    client = TestClient(app)
    assert client.get("/api/admin/credentials/rotate/status").status_code == 403
    assert client.post("/api/admin/credentials/rotate/reencrypt").status_code == 403

    # Platform admin succeeds and never receives key material
    admin_ctx = RequestContext(
        workspace_id=uuid4(),
        user=SimpleNamespace(id=str(uuid4()), email="admin@example.test", system_role="super_admin"),
    )
    app.dependency_overrides[get_request_context_hybrid] = lambda: admin_ctx
    queued_kinds = []
    monkeypatch.setattr(rot_api, "enqueue", lambda _db, kind, _payload, workspace_id=None: queued_kinds.append(kind) or uuid4())
    monkeypatch.setattr(rot_api.admin_audit, "record_after", lambda *_a, **_kw: None)

    resp_status = client.get("/api/admin/credentials/rotate/status")
    assert resp_status.status_code == 200
    assert key1 not in resp_status.text
    assert resp_status.json()["key_info"]["previous_keys_count"] == 0

    resp_reenc = client.post("/api/admin/credentials/rotate/reencrypt")
    assert resp_reenc.status_code == 200 and resp_reenc.json()["queued"] is True
    assert queued_kinds == ["credentials.reencrypt"]


def test_get_encrypted_stores_imports_all_real_models():
    """Every registered store in get_encrypted_stores() resolves real ORM models without ImportError."""
    stores = get_encrypted_stores()
    names = [s.name for s in stores]
    assert "credentials.encrypted_data" in names
    assert "user_api_keys.encrypted_key" in names
    assert "workspace_signing_secrets.secret_encrypted" in names
    assert "workflow_starts.secret_encrypted" in names
    assert "workflow_starts.previous_secret_encrypted" in names
    assert "workflow_webhook_deliveries.replay_payload_encrypted" in names
    assert "workspaces.settings.shopify_access_token" in names
    assert "jobs.payload.contact_sealed" in names


def test_sparse_store_pagination_advances_past_empty_pages(tmp_path, monkeypatch):
    """Stores that filter JSON payloads in Python keep scanning past >100 empty rows."""
    key1, key2 = _make_key(), _make_key()
    _configure_keys(monkeypatch, primary=key1, key_file=tmp_path / ".key")
    svc1 = enc_mod.EncryptionService()
    token_ct = svc1.encrypt("shpat_secret_123")

    # 150 token-less workspaces followed by 1 workspace with a Shopify token.
    all_rows = [(i, None) for i in range(1, 151)] + [(151, token_ct)]
    stored = dict(all_rows)

    def _fetch(_db, last_id, limit):
        rows = [(i, stored[i]) for i in sorted(stored) if last_id is None or i > last_id][:limit]
        items = [(i, v) for i, v in rows if v]
        next_cursor = rows[-1][0] if len(rows) == limit else None
        return items, next_cursor

    def _cas(_db, row_id, old_val, new_val):
        if stored.get(row_id) != old_val:
            return False
        stored[row_id] = new_val
        return True

    spec = EncryptedStoreSpec(
        name="sparse.shopify", table_name="secret_rows", schema=None,
        fetch_batch=_fetch, write_cas=_cas,
    )
    session_factory, _, _ = _sqlite_kv_store()
    _configure_keys(monkeypatch, primary=key2, previous=key1, key_file=tmp_path / ".key")
    svc2 = enc_mod.EncryptionService()

    with session_factory() as db:
        before = report_key_usage(db, encryption=svc2, stores=(spec,), batch_size=50)
        assert before["totals"]["previous"] == 1
        assert before["safe_to_remove_previous_keys"] is False
        res = reencrypt_all_stores(db, encryption=svc2, stores=(spec,), batch_size=50)
        assert res["totals"]["rewritten"] == 1
        after = report_key_usage(db, encryption=svc2, stores=(spec,), batch_size=50)
        assert after["totals"] == {"primary": 1, "previous": 0, "unreadable": 0}
        assert after["safe_to_remove_previous_keys"] is True


@pytest.mark.asyncio
async def test_boot_probe_tolerates_unreachable_db_and_dedupes_previous_keys(tmp_path, monkeypatch):
    from sqlalchemy.exc import OperationalError
    import core.credentials.rotation as rot_mod

    key1, key2 = _make_key(), _make_key()
    _configure_keys(monkeypatch, primary=key2, previous=f"{key2},{key1},{key1}", edition="enterprise", key_file=tmp_path / ".key")
    svc = enc_mod.EncryptionService()
    assert svc.previous_keys == [key1.encode("utf-8")]
    assert svc.get_key_info()["key_file_path"] is None

    def _db_down():
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    monkeypatch.setattr(rot_mod, "_verify_on_own_session", _db_down)
    # Must NOT raise on DB outage (readiness handles DB health)
    await verify_credential_key_on_boot()
