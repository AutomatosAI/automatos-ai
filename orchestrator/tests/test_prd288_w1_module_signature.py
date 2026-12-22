"""PRD-288 W1 US-102 (§9.1 "The signature", D13) — a module's signature, checked against the themes' trusted keys.

Every key is an Ed25519 pair generated in the test and handed in through ``keys=`` (or a keys file written to a
temporary path); the revocation feed's row lives in SQLite, as ``test_prd261_revocation_sync_state`` keeps it.
Pinned:

* no signature: refused in the ``automatos`` namespace, naming it and the module; any other namespace is taken,
  not reviewed;
* a signature an active key that signs modules verifies over ``{form, id, version, digest}``, by the key its
  ``keyId`` names, is reviewed by that key, in every namespace (also through the keys file);
* refused, in every namespace: another key's id in ``keyId``; a manifest changed after signing (its description,
  its version, a file's sha256); a theme-shaped payload ``{id, version, digest, files}`` or a payload without the
  form, signed by the same key; a retired or revoked key; a key the hosted feed revoked; bytes no key signed; an
  envelope off its shape (a key missing or extra, a theme's form, another algorithm, a keyId or signature that is no
  text); a keys file that doesn't load;
* a key that verifies the signature but does not sign modules (an entry with no ``signs``, as the theme key has,
  or one that lists themes only) counts as no key: refused exactly as a signature no active key verifies, in
  every namespace; a key that signs both themes and modules is taken;
* the check takes no caller, so no role can change its answer.
"""
from __future__ import annotations

import base64
import inspect
import json
import os
import sys
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

import sqlalchemy as sa  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

import core.models  # noqa: E402,F401  (every model mapped, as the app maps them)
from config import config  # noqa: E402
from core.models.themes import THEME_REVOCATION_SYNC_ROW_ID, ThemeRevocationSync  # noqa: E402
from services.module_host.errors import ManifestRefused, shown  # noqa: E402
from services.module_host.manifest import manifest_digest, parse_manifest  # noqa: E402
from services.module_host.signature import (  # noqa: E402
    NOT_REVIEWED, NOT_VERIFIED, SIGNATURE_FORM, SignatureVerdict, check_signature, signed_payload,
)
from services.themes import revocation_sync_state, signature_verify, signing  # noqa: E402
from tests.test_prd288_w1_manifest import module_manifest, sha  # noqa: E402

OURS, THEIRS = "automatos.example", "acme.example"
NAMESPACES = (OURS, THEIRS)
NO_ONES_SIGNATURE = base64.b64encode(bytes(range(64))).decode("ascii")  # 64 bytes no key signed


@pytest.fixture
def db(monkeypatch):
    engine = sa.create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    ThemeRevocationSync.metadata.create_all(engine, tables=[ThemeRevocationSync.__table__])
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    session = sessionmaker(bind=engine)()
    revocation_sync_state._malformed.forget()
    try:
        yield session
    finally:
        revocation_sync_state._malformed.forget()
        session.close()
        engine.dispose()


def _feed_revokes(db, *key_ids):
    db.merge(ThemeRevocationSync(id=THEME_REVOCATION_SYNC_ROW_ID, revoked_key_ids=list(key_ids)))
    db.commit()


def _spki(private):
    return private.public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)


def _key(status="active", signs=(signature_verify.SIGNS_MODULES,)):
    """A fresh Ed25519 pair: the private half signs here, the public half is a trusted key of ``status`` that
    signs ``signs`` (modules, unless a test says otherwise)."""
    private = Ed25519PrivateKey.generate()
    key_id = signature_verify.key_id_of(_spki(private))
    return private, signature_verify.SigningKey(key_id=key_id, status=status, public_key=private.public_key(),
                                                signs=signs)


def _sign(private, payload):
    return base64.b64encode(private.sign(signature_verify.canonical_bytes(payload))).decode("ascii")


def _envelope(key, signature, **changes):
    return {"form": SIGNATURE_FORM, "algorithm": "ed25519", "keyId": key.key_id, "signature": signature, **changes}


def _manifest(module_id, **changes):
    document = module_manifest(module_id)
    document.update(changes)
    return parse_manifest(document)


def _signed(module_id, private, key):
    manifest = _manifest(module_id)
    return manifest, _envelope(key, _sign(private, signed_payload(manifest)))


def _refused(db, manifest, envelope, keys):
    with pytest.raises(ManifestRefused) as refused:
        check_signature(db, manifest, envelope, keys=keys)
    assert refused.value.code == "signature"
    return refused.value.message


def test_the_signed_payload_names_its_form_and_the_manifest_digest():
    manifest = _manifest(THEIRS)
    assert signed_payload(manifest) == {
        "form": "automatos-module-signature/v1", "id": THEIRS, "version": "0.1.0", "digest": manifest_digest(manifest),
    }


def test_an_unsigned_module_in_the_automatos_namespace_is_refused(db):
    _, key = _key()
    message = _refused(db, _manifest(OURS), None, (key,))
    assert '"automatos"' in message and f'"{OURS}"' in message


def test_an_unsigned_module_in_another_namespace_is_taken_not_reviewed(db):
    _, key = _key()
    assert check_signature(db, _manifest(THEIRS), None, keys=(key,)) == NOT_REVIEWED == SignatureVerdict(False, None)


@pytest.mark.parametrize("module_id", NAMESPACES)
def test_a_good_signature_is_reviewed_by_its_key(db, module_id):
    private, key = _key()
    _, other = _key()
    manifest, envelope = _signed(module_id, private, key)
    assert check_signature(db, manifest, envelope, keys=(other, key)) == SignatureVerdict(True, key.key_id)


def test_the_keys_file_is_the_default_list_of_trusted_keys(db, monkeypatch, tmp_path):
    private, key = _key()
    entry = {"keyId": key.key_id, "spki": base64.b64encode(_spki(private)).decode("ascii"), "status": "active",
             "added": "2026-12-02", "signs": ["modules"]}
    keys_file = tmp_path / "signing-keys.json"
    keys_file.write_text(json.dumps({"schema": 1, "keys": [entry]}), encoding="utf-8")
    monkeypatch.setattr(signature_verify, "KEYS_PATH", keys_file)
    manifest, envelope = _signed(OURS, private, key)
    assert check_signature(db, manifest, envelope) == SignatureVerdict(True, key.key_id)
    keys_file.write_text("not json", encoding="utf-8")
    assert "can't be read" in _refused(db, manifest, envelope, None)


@pytest.mark.parametrize("module_id", NAMESPACES)
def test_a_signature_whose_key_id_names_another_key_is_refused(db, module_id):
    private, key = _key()
    _, other = _key()
    manifest, envelope = _signed(module_id, private, key)
    _refused(db, manifest, {**envelope, "keyId": other.key_id}, (key, other))
    _refused(db, manifest, {**envelope, "keyId": "ed25519:" + "0" * 16}, (key, other))


@pytest.mark.parametrize("module_id", NAMESPACES)
def test_a_manifest_changed_after_signing_is_refused(db, module_id):
    private, key = _key()
    manifest, envelope = _signed(module_id, private, key)
    assert check_signature(db, manifest, envelope, keys=(key,)).reviewed
    _refused(db, _manifest(module_id, description="Changed after signing."), envelope, (key,))
    _refused(db, _manifest(module_id, version="0.1.1"), envelope, (key,))
    document = module_manifest(module_id)
    document["module"]["parts"][0]["files"][0]["sha256"] = sha("{}")  # a file swapped under the same path
    _refused(db, parse_manifest(document), envelope, (key,))


@pytest.mark.parametrize("module_id", NAMESPACES)
def test_a_theme_signature_or_one_without_the_form_is_never_a_module_signature(db, module_id):
    private, key = _key()
    manifest = _manifest(module_id)
    digest = manifest_digest(manifest)
    files = {path: sha(path) for path in manifest.file_paths}
    theme_shaped = {"id": manifest.id, "version": manifest.version, "digest": digest, "files": files}
    without_form = {"id": manifest.id, "version": manifest.version, "digest": digest}
    for payload in (theme_shaped, without_form):
        _refused(db, manifest, _envelope(key, _sign(private, payload)), (key,))


@pytest.mark.parametrize("status", ["retired", "revoked"])
def test_a_retired_or_revoked_key_counts_for_nothing(db, status):
    private, key = _key(status)
    manifest, envelope = _signed(OURS, private, key)
    _refused(db, manifest, envelope, (key,))
    _refused(db, _manifest(THEIRS), _signed(THEIRS, private, key)[1], (key,))


@pytest.mark.parametrize("module_id", NAMESPACES)
def test_a_key_the_hosted_feed_revoked_counts_for_nothing(db, module_id):
    private, key = _key()
    manifest, envelope = _signed(module_id, private, key)
    assert check_signature(db, manifest, envelope, keys=(key,)).reviewed
    _feed_revokes(db, key.key_id)
    _refused(db, manifest, envelope, (key,))


@pytest.mark.parametrize("module_id", NAMESPACES)
def test_bytes_no_key_signed_are_refused(db, module_id):
    _, key = _key()
    manifest = _manifest(module_id)
    _refused(db, manifest, _envelope(key, NO_ONES_SIGNATURE), (key,))
    _refused(db, manifest, _envelope(key, "not base64 at all"), (key,))


ENVELOPE_EDITS = {
    "no form": lambda e: {k: v for k, v in e.items() if k != "form"},
    "an extra key": lambda e: {**e, "payload": {}},
    "a theme's form": lambda e: {**e, "form": signing.SIGNED_FORM},
    "another algorithm": lambda e: {**e, "algorithm": "rsa"},
    "a keyId that is no text": lambda e: {**e, "keyId": 7},
    "an empty keyId": lambda e: {**e, "keyId": ""},
    "a signature that is no text": lambda e: {**e, "signature": ["x"]},
    "an empty signature": lambda e: {**e, "signature": ""},
    "a signature over its cap": lambda e: {**e, "signature": "A" * (signing.SIGNATURE_TEXT_MAX + 1)},
    "a list": lambda e: list(e.items()),
}


@pytest.mark.parametrize("module_id", NAMESPACES)
@pytest.mark.parametrize("case", sorted(ENVELOPE_EDITS))
def test_an_envelope_off_its_shape_is_refused(db, case, module_id):
    private, key = _key()
    manifest, envelope = _signed(module_id, private, key)
    _refused(db, manifest, ENVELOPE_EDITS[case](envelope), (key,))


def test_the_check_takes_no_caller_so_no_role_changes_it():
    assert list(inspect.signature(check_signature).parameters) == ["db", "manifest", "envelope", "keys"]


THEMES_ONLY = {"default (no signs)": signature_verify.SIGNS_DEFAULT, "themes": (signature_verify.SIGNS_THEMES,)}


@pytest.mark.parametrize("module_id", NAMESPACES)
@pytest.mark.parametrize("case", sorted(THEMES_ONLY))
def test_a_key_that_does_not_sign_modules_counts_as_no_key(db, module_id, case):
    private, theme_key = _key(signs=THEMES_ONLY[case])
    manifest, envelope = _signed(module_id, private, theme_key)
    message = _refused(db, manifest, envelope, (theme_key,))
    assert message == _refused(db, manifest, envelope, ()) == NOT_VERIFIED.format(
        module=shown(manifest.id), version=shown(manifest.version))


def test_a_keys_file_entry_without_signs_does_not_sign_modules(db, monkeypatch, tmp_path):
    private, key = _key()
    entry = {"keyId": key.key_id, "spki": base64.b64encode(_spki(private)).decode("ascii"), "status": "active",
             "added": "2026-12-02"}
    keys_file = tmp_path / "signing-keys.json"
    monkeypatch.setattr(signature_verify, "KEYS_PATH", keys_file)
    manifest, envelope = _signed(OURS, private, key)
    keys_file.write_text(json.dumps({"schema": 1, "keys": [entry]}), encoding="utf-8")
    _refused(db, manifest, envelope, None)
    keys_file.write_text(json.dumps({"schema": 1, "keys": [{**entry, "signs": ["themes", "modules"]}]}),
                         encoding="utf-8")
    assert check_signature(db, manifest, envelope) == SignatureVerdict(True, key.key_id)
