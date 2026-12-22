"""PRD-288 Wave 1 (§9.1, D13): the key that signed a stored package is asked about on every read.

* ``reviewed`` is true while the stored key is an active key of the keys file that signs modules and that
  the feed has not revoked; it is false once that key is retired or revoked in the keys file, once the
  feed revokes it, once its entry no longer lists ``modules`` in ``signs``, and when the keys file can't
  be read.
* A module in the ``automatos`` namespace whose key no longer counts is not present, with the reason:
  it is not visible, and the gate refuses its key. A module in another namespace stays present, not
  reviewed.

Real Postgres, in a transaction rolled back at the end. The keys file is the test's own; the add-time
signature check stands in for a signed package (``test_prd288_w1_module_signature.py`` pins that check).
"""
from __future__ import annotations

import base64
import contextvars
import json
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi import HTTPException
from starlette.requests import Request

from config import config
from core.auth import hybrid, module_key_gate
from core.auth.scopes import TASKS_WRITE
from services.module_host import entitlement, packages, states, switching
from services.module_host.entitlement import ProviderRegistry
from services.module_host.packages import Actor, PackageRequest, add_package
from services.module_host.rows import module_row
from services.module_host.signature import SignatureVerdict
from services.module_host.signer import UNTRUSTED_SIGNER
from services.module_host.states import state_of
from services.module_host.visible import visible_modules
from services.themes import signature_state, signature_verify
from tests import helpers_prd288_w1_modules as h


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def keys_file(tmp_path, monkeypatch):
    """A key of the test's own in a keys file of the test's own; ``write(status, signs)`` rewrites its status and
    what it signs (``None``: no ``signs`` field, so themes only)."""
    private = Ed25519PrivateKey.generate()
    spki = private.public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
    key_id = signature_verify.key_id_of(spki)
    path = tmp_path / "signing-keys.json"
    monkeypatch.setattr(signature_verify, "KEYS_PATH", path)

    def write(status: str = "active", signs=("modules",)) -> None:
        entry = {"keyId": key_id, "spki": base64.b64encode(spki).decode("ascii"), "status": status,
                 "added": "2026-12-02"}
        what = {} if signs is None else {"signs": list(signs)}
        path.write_text(json.dumps({"schema": 1, "keys": [{**entry, **what}]}), encoding="utf-8")

    write()
    return SimpleNamespace(key_id=key_id, write=write, path=path)


def _signed_on(db, ws, monkeypatch, key_id, namespace):
    """A present package stored as verified by ``key_id``, switched on in ``ws``: ``(package, minted key)``."""
    raw = h.manifest(h.module_id(namespace=namespace))
    actor = Actor(workspace_id=ws, user_id=None)
    with monkeypatch.context() as patched:
        patched.setattr(packages, "check_signature",
                        lambda session, manifest, envelope: SignatureVerdict(True, key_id))
        package = add_package(db, PackageRequest(module_id=raw["module"]["id"], manifest=raw,
                                                 files=h.files_of(raw, h.ALL_TEXTS)), actor)
    return package, switching.switch_on(db, actor, package, h.SCOPES).key


def _resolve(db, token):
    request = Request({"type": "http", "method": "GET", "path": "/api/v1/tasks", "query_string": b"",
                       "path_params": {}, "headers": [(b"authorization", f"Bearer {token}".encode())],
                       "route": SimpleNamespace(path="/api/v1/tasks")})
    return contextvars.copy_context().run(hybrid._resolve_sdk_key_context, request, db,
                                          required_scope=TASKS_WRITE)


def test_reviewed_only_while_the_signing_key_is_still_active(db, ws, keys_file, monkeypatch):
    package, _ = _signed_on(db, ws, monkeypatch, keys_file.key_id, "acme")
    assert state_of(db, ws, package).reviewed is True
    assert module_row(db, h.operator(db, ws), state_of(db, ws, package))["reviewed"] is True

    for status in ("retired", "revoked"):
        keys_file.write(status)
        state = state_of(db, ws, package)
        assert (state.reviewed, state.present.value, state.state) == (False, True, states.ON), status
        assert module_row(db, h.operator(db, ws), state)["reviewed"] is False

    keys_file.write("active")
    assert state_of(db, ws, package).reviewed is True


def test_a_key_the_feed_revoked_no_longer_counts(db, ws, keys_file, monkeypatch):
    package, _ = _signed_on(db, ws, monkeypatch, keys_file.key_id, "acme")
    monkeypatch.setattr(signature_state, "revoked_key_ids", lambda session: frozenset({keys_file.key_id}))
    assert state_of(db, ws, package).reviewed is False


def test_a_keys_file_that_does_not_load_trusts_no_key(db, ws, keys_file, monkeypatch):
    package, _ = _signed_on(db, ws, monkeypatch, keys_file.key_id, "acme")
    keys_file.path.write_text("not json", encoding="utf-8")
    assert state_of(db, ws, package).reviewed is False


def test_an_automatos_module_whose_key_no_longer_counts_is_hidden_and_its_key_refused(db, ws, keys_file,
                                                                                      monkeypatch):
    package, key = _signed_on(db, ws, monkeypatch, keys_file.key_id, "automatos")
    operator = h.operator(db, ws)
    assert [module.id for module in visible_modules(db, operator)] == [package.module_id]
    assert _resolve(db, key.secret).module_id == package.module_id

    keys_file.write("revoked")

    state = state_of(db, ws, package)
    assert (state.state, state.present.as_dict()) == (states.NOT_PRESENT, {"value": False, "reason": UNTRUSTED_SIGNER})
    assert visible_modules(db, operator) == ()
    with pytest.raises(HTTPException) as refused:
        _resolve(db, key.secret)
    assert refused.value.status_code == 403 and UNTRUSTED_SIGNER in refused.value.detail
    assert module_key_gate.NOT_PRESENT.format(module=package.module_id, reason=UNTRUSTED_SIGNER) == refused.value.detail


@pytest.mark.parametrize("signs", [None, ("themes",)], ids=["no signs field", "themes only"])
def test_a_key_that_does_not_sign_modules_does_not_count(db, ws, keys_file, monkeypatch, signs):
    package, _ = _signed_on(db, ws, monkeypatch, keys_file.key_id, "acme")
    keys_file.write("active", signs)
    assert state_of(db, ws, package).reviewed is False
    keys_file.write("active", ("themes", "modules"))
    assert state_of(db, ws, package).reviewed is True
