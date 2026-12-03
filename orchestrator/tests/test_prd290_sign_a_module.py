"""PRD-290 — "Sign a module": ``scripts/sign_module.py`` (prepare, verify) and ``scripts/module_signer.py`` (sign).

Every key is an Ed25519 pair generated in the test; the keys file is written to a temporary path. Pinned:

* ``prepare`` refuses a module outside the namespaces Automatos signs for, a theme's ``theme.json``, text that is not
  JSON (deeply nested, or a file that is not UTF-8, included) and a digest other than the expected one, each with one
  sentence; for an ``automatos`` module it gives the id, version, digest and exact signed text, and its summary shows
  who started the run and what the module asks for (needs, permission keys, scopes, every part's files);
* the signer signs only canonical text of exactly ``{form, id, version, digest}`` with the module form, an id in an
  ``automatos`` namespace and the approved digest; it refuses everything else, and a key that is no key;
* ``verify`` with a key the keys file marks ``"signs": ["modules"]`` gives an envelope core's ``check_signature``
  takes as reviewed, by that key; it refuses a key not in the file, a key that signs themes only (or has no
  ``signs``), a retired key, a digest other than the approved one, a signed text other than the manifest's and an
  answer off its shape, and writes nothing when it refuses;
* the key never appears in what the signer prints or writes, only its id.
"""
from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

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
from core.models.themes import ThemeRevocationSync  # noqa: E402
from scripts import module_signer, sign_module  # noqa: E402
from scripts.module_signer import SignerRefused  # noqa: E402
from scripts.sign_module import SigningRefused, prepare, verify_signed  # noqa: E402
from services.module_host.manifest import manifest_digest, parse_manifest  # noqa: E402
from services.module_host.signature import SignatureVerdict, check_signature  # noqa: E402
from services.module_host.signed_bytes import signed_bytes  # noqa: E402
from services.themes import revocation_sync_state, signature_verify  # noqa: E402
from tests.test_prd288_w1_manifest import RECORDS_TEXT, module_manifest, sha  # noqa: E402

THEME_MANIFEST = _ORCH / "tests" / "fixtures" / "themes" / "hello" / "theme.json"
OURS, THEIRS = "automatos.example", "acme.example"
MODULES, THEMES = signature_verify.SIGNS_MODULES, signature_verify.SIGNS_THEMES
TOO_DEEP = "[" * 100_000 + "]" * 100_000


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


def _manifest_text(module_id: str = OURS) -> str:
    return json.dumps(module_manifest(module_id))


def _pem(private: Ed25519PrivateKey) -> str:
    return private.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()).decode("ascii")


def _entry(private: Ed25519PrivateKey, status: str = "active", signs: Any = (MODULES,)) -> dict:
    spki = private.public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
    entry = {"keyId": signature_verify.key_id_of(spki), "spki": base64.b64encode(spki).decode("ascii"),
             "status": status, "added": "2026-12-03"}
    return entry if signs is None else {**entry, "signs": list(signs)}


def _signer(tmp_path: Path, **entry_changes: Any) -> Tuple[Ed25519PrivateKey, Path]:
    private = Ed25519PrivateKey.generate()
    path = tmp_path / "signing-keys.json"
    path.write_text(json.dumps({"schema": 1, "keys": [_entry(private, **entry_changes)]}), encoding="utf-8")
    return private, path


def _digest(module_id: str = OURS) -> str:
    return manifest_digest(parse_manifest(module_manifest(module_id)))


def _signed_text(module_id: str = OURS) -> str:
    return signed_bytes(parse_manifest(module_manifest(module_id))).decode("ascii")


def _answer(private: Ed25519PrivateKey) -> str:
    return json.dumps(module_signer.sign(_signed_text(), _digest(), _pem(private)))


def _verify(private: Ed25519PrivateKey, keys_path: Path, **changes: Any):
    args: Dict[str, Any] = {"manifest_text": _manifest_text(), "approved_digest": _digest(),
                            "signed_text": _signed_text(), "answer_text": _answer(private), **changes}
    return verify_signed(keys_path=keys_path, **args)


# --- prepare -----------------------------------------------------------------------------------------------------


def test_prepare_gives_the_id_version_digest_and_signed_text_of_an_automatos_module():
    prepared = prepare(_manifest_text())
    assert prepared.names() == {"id": OURS, "version": "0.1.0", "digest": _digest()}
    assert prepared.signed_text == _signed_text()
    assert json.loads(prepared.signed_text) == {
        "form": "automatos-module-signature/v1", "id": OURS, "version": "0.1.0", "digest": _digest(),
    }
    assert prepare(_manifest_text(), _digest()).digest == _digest()


def test_what_the_module_asks_for_lists_its_needs_keys_scopes_and_every_file():
    asked = sign_module.asks(prepare(_manifest_text()).manifest)
    document = module_manifest(OURS)
    assert asked["publisher"] == "Test Publisher"
    assert asked["needs"] == {"core": ">=0.14.0", "modules": ["acme.base"], "optional": ["acme.extra"]}
    assert asked["permissions"] == document["module"]["permissions"]
    assert asked["scopes"] == document["module"]["scopes"]
    assert {"path": "records.json", "sha256": sha(RECORDS_TEXT)} in asked["parts"][0]["files"]
    assert [part["socket"] for part in asked["parts"]] == [part["socket"] for part in document["module"]["parts"]]


def test_prepare_refuses_a_module_outside_the_namespaces_automatos_signs_for():
    with pytest.raises(SigningRefused) as refused:
        prepare(_manifest_text(THEIRS))
    assert THEIRS in str(refused.value) and "automatos" in str(refused.value)


def test_prepare_refuses_a_theme_manifest():
    with pytest.raises(SigningRefused) as refused:
        prepare(THEME_MANIFEST.read_text(encoding="utf-8"))
    assert "not a module's manifest" in str(refused.value)


@pytest.mark.parametrize("text", ["not json", "", "{", "[]", TOO_DEEP])
def test_prepare_refuses_text_that_is_not_a_module_manifest(text):
    with pytest.raises(SigningRefused):
        prepare(text)


def test_deeply_nested_text_is_refused_as_not_json():
    with pytest.raises(SigningRefused) as refused:
        prepare(TOO_DEEP)
    assert str(refused.value) == sign_module.NOT_JSON


@pytest.mark.parametrize("expected", ["0" * 64, "not a digest"])
def test_prepare_refuses_a_digest_other_than_the_expected_one(expected):
    with pytest.raises(SigningRefused):
        prepare(_manifest_text(), expected)


def test_the_prepare_command_prints_and_writes_the_summary_and_outputs(tmp_path, capsys):
    manifest_file = tmp_path / "module.json"
    manifest_file.write_text(_manifest_text(), encoding="utf-8")
    summary, outputs = tmp_path / "summary.md", tmp_path / "outputs"
    code = sign_module.main(["prepare", "--manifest", str(manifest_file), "--expect-digest", "", "--actor", "someone",
                             "--summary", str(summary), "--outputs", str(outputs)])
    assert code == sign_module.EXIT_OK
    assert f"Digest: {_digest()}" in capsys.readouterr().out
    assert outputs.read_text(encoding="utf-8").splitlines() == [
        f"id={OURS}", "version=0.1.0", f"digest={_digest()}", f"signed_text={_signed_text()}"]
    shown = summary.read_text(encoding="utf-8")
    assert all(part in shown for part in ("`someone`", _digest(), sha(RECORDS_TEXT), f"{OURS}:manage", _signed_text()))


def test_a_manifest_file_that_is_not_utf8_is_refused_as_not_json(tmp_path, capsys):
    manifest_file = tmp_path / "module.json"
    manifest_file.write_bytes(b'{"bundle": "\xff\xfe"}')
    outputs = tmp_path / "outputs"
    assert sign_module.main(["prepare", "--manifest", str(manifest_file), "--outputs", str(outputs)]) == 1
    assert capsys.readouterr().err == sign_module.NOT_JSON + "\n"
    assert not outputs.exists()


def test_a_summary_fence_is_longer_than_any_backtick_run_inside_it():
    fenced = sign_module._fenced('{"name": "````` breaks out?"}', "json")
    assert fenced.startswith("``````json\n") and fenced.endswith("\n``````\n")


# --- the signer --------------------------------------------------------------------------------------------------


def test_the_signer_signs_the_approved_text_with_the_key_core_names():
    private = Ed25519PrivateKey.generate()
    answer = module_signer.sign(_signed_text(), _digest(), _pem(private))
    assert set(answer) == {"keyId", "signature"} and answer["keyId"] == _entry(private)["keyId"]
    private.public_key().verify(base64.b64decode(answer["signature"]), _signed_text().encode("ascii"))


def _payload(**changes: str) -> str:
    payload = {**json.loads(_signed_text()), **changes}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


SIGNER_REFUSALS = {
    "another digest": lambda: (_payload(digest="0" * 64), _digest()),
    "pretty-printed": lambda: (json.dumps(json.loads(_signed_text()), indent=2), _digest()),
    "keys unsorted": lambda: (json.dumps(dict(reversed(json.loads(_signed_text()).items())), separators=(",", ":")),
                              _digest()),
    "an extra key": lambda: (_payload(files="{}"), _digest()),
    "a theme's form": lambda: (_payload(form="automatos-theme-signature/v1"), _digest()),
    "another namespace": lambda: (_payload(id=THEIRS), _digest()),
    "a namespace only starting with automatos": lambda: (_payload(id="automatosx.example"), _digest()),
    "not json": lambda: ("not json", _digest()),
    "too deep": lambda: (TOO_DEEP, _digest()),
    "no text": lambda: (None, _digest()),
    "a digest that is no digest": lambda: (_signed_text(), "not a digest"),
}


@pytest.mark.parametrize("case", sorted(SIGNER_REFUSALS))
def test_the_signer_refuses_anything_but_the_approved_canonical_payload(case):
    text, digest = SIGNER_REFUSALS[case]()
    with pytest.raises(SignerRefused):
        module_signer.sign(text, digest, _pem(Ed25519PrivateKey.generate()))


@pytest.mark.parametrize("pem", [None, "", "not a key"])
def test_the_signer_refuses_no_key_or_a_key_that_is_not_one(pem):
    with pytest.raises(SignerRefused):
        module_signer.sign(_signed_text(), _digest(), pem)


def _key_traces(private: Ed25519PrivateKey) -> Tuple[str, ...]:
    """The PEM's base64 body and the raw private bytes, as hex and base64: none may appear anywhere."""
    pem_body = "".join(line for line in _pem(private).splitlines() if not line.startswith("-----"))
    raw = private.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
    return pem_body, raw.hex(), base64.b64encode(raw).decode("ascii")


def _run_signer(tmp_path: Path, monkeypatch, private: Ed25519PrivateKey, digest: str) -> Tuple[int, Path]:
    out = tmp_path / "signer" / "answer.json"
    monkeypatch.setenv(module_signer.KEY_ENV, _pem(private))
    monkeypatch.setenv(module_signer.TEXT_ENV, _signed_text())
    monkeypatch.setenv(module_signer.DIGEST_ENV, digest)
    return module_signer.main(["--out", str(out)]), out


def test_the_signer_writes_its_answer_and_never_the_key(tmp_path, monkeypatch, capsys):
    private = Ed25519PrivateKey.generate()
    code, out = _run_signer(tmp_path, monkeypatch, private, _digest())
    assert code == module_signer.EXIT_OK
    answer = json.loads(out.read_text(encoding="ascii"))
    printed = capsys.readouterr()
    assert f"Signed with key {answer['keyId']}" in printed.out
    everything = printed.out + printed.err + out.read_text(encoding="ascii")
    assert all(trace not in everything for trace in _key_traces(private))


def test_a_refused_signer_writes_nothing_and_never_shows_the_key(tmp_path, monkeypatch, capsys):
    private = Ed25519PrivateKey.generate()
    code, out = _run_signer(tmp_path, monkeypatch, private, "0" * 64)
    assert code == module_signer.EXIT_REFUSED and not out.exists()
    printed = capsys.readouterr()
    assert printed.err == module_signer.DIGEST_DIFFERS + "\n"
    assert all(trace not in printed.out + printed.err for trace in _key_traces(private))


# --- verify ------------------------------------------------------------------------------------------------------


def test_a_verified_signature_is_reviewed_by_core_check_signature(db, tmp_path, monkeypatch):
    private, keys_path = _signer(tmp_path)
    signed = _verify(private, keys_path)
    key_id = _entry(private)["keyId"]
    assert signed.envelope == {"form": "automatos-module-signature/v1", "algorithm": "ed25519", "keyId": key_id,
                               "signature": json.loads(_answer(private))["signature"]}
    assert signed.names == {"id": OURS, "version": "0.1.0", "digest": _digest()}
    monkeypatch.setattr(signature_verify, "KEYS_PATH", keys_path)
    manifest = parse_manifest(module_manifest(OURS))
    assert check_signature(db, manifest, signed.envelope) == SignatureVerdict(True, key_id)


def test_a_key_that_signs_themes_and_modules_passes(tmp_path):
    private, keys_path = _signer(tmp_path, signs=(THEMES, MODULES))
    assert _verify(private, keys_path).envelope["keyId"] == _entry(private)["keyId"]


def test_a_key_not_in_the_keys_file_is_refused(tmp_path):
    _, keys_path = _signer(tmp_path)
    stranger = Ed25519PrivateKey.generate()
    with pytest.raises(SigningRefused) as refused:
        _verify(stranger, keys_path)
    assert _entry(stranger)["keyId"] in str(refused.value) and "not in" in str(refused.value)


@pytest.mark.parametrize("signs", [(THEMES,), None], ids=["themes only", "no signs"])
def test_a_key_that_does_not_sign_modules_is_refused(tmp_path, signs):
    private, keys_path = _signer(tmp_path, signs=signs)
    with pytest.raises(SigningRefused) as refused:
        _verify(private, keys_path)
    assert "does not sign modules" in str(refused.value)


def test_a_retired_key_is_refused(tmp_path):
    private, keys_path = _signer(tmp_path, status="retired")
    with pytest.raises(SigningRefused) as refused:
        _verify(private, keys_path)
    assert "retired" in str(refused.value)


VERIFY_REFUSALS = {
    "another approved digest": {"approved_digest": "0" * 64},
    "an approved digest that is no digest": {"approved_digest": "nope"},
    "another signed text": {"signed_text": _signed_text().replace(OURS, "automatos.other")},
    "an answer that is not json": {"answer_text": "not json"},
    "an answer too deep": {"answer_text": TOO_DEEP},
    "an answer with an extra key": {"answer_text": json.dumps({"keyId": "k", "signature": "s", "x": "y"})},
    "an answer with a number": {"answer_text": json.dumps({"keyId": 7, "signature": "s"})},
    "an answer with no signature": {"answer_text": json.dumps({"keyId": "ed25519:" + "0" * 16, "signature": ""})},
    "a manifest outside automatos": {"manifest_text": _manifest_text(THEIRS)},
}


@pytest.mark.parametrize("case", sorted(VERIFY_REFUSALS))
def test_verify_refuses_anything_but_the_approved_signed_manifest(tmp_path, case):
    private, keys_path = _signer(tmp_path)
    with pytest.raises(SigningRefused):
        _verify(private, keys_path, **VERIFY_REFUSALS[case])


def _run_verify(tmp_path: Path, monkeypatch, answer: bytes, keys_path: Path) -> Tuple[int, Path, Path]:
    manifest_file, answer_file = tmp_path / "module.json", tmp_path / "answer.json"
    out, summary = tmp_path / "out", tmp_path / "summary.md"
    manifest_file.write_text(_manifest_text(), encoding="utf-8")
    answer_file.write_bytes(answer)
    monkeypatch.setattr(signature_verify, "KEYS_PATH", keys_path)
    code = sign_module.main(["verify", "--manifest", str(manifest_file), "--digest", _digest(), "--signed-text",
                             _signed_text(), "--answer", str(answer_file), "--out", str(out),
                             "--summary", str(summary)])
    return code, out, summary


def test_the_verify_command_writes_the_envelope_and_names(tmp_path, monkeypatch, capsys):
    private, keys_path = _signer(tmp_path)
    code, out, summary = _run_verify(tmp_path, monkeypatch, _answer(private).encode("ascii"), keys_path)
    assert code == sign_module.EXIT_OK
    envelope = json.loads((out / sign_module.ENVELOPE_FILE).read_text(encoding="utf-8"))
    names = json.loads((out / sign_module.SIGNED_FILE).read_text(encoding="utf-8"))
    assert envelope["keyId"] == _entry(private)["keyId"]
    assert names == {"id": OURS, "version": "0.1.0", "digest": _digest()}
    assert f"Key id: {envelope['keyId']}" in capsys.readouterr().out
    assert envelope["signature"] in summary.read_text(encoding="utf-8")


@pytest.mark.parametrize("answer", [b"\xff\xfe", b'{"keyId": "k"}'], ids=["not utf-8", "off its shape"])
def test_a_refused_verify_writes_nothing(tmp_path, monkeypatch, answer):
    _, keys_path = _signer(tmp_path)
    code, out, summary = _run_verify(tmp_path, monkeypatch, answer, keys_path)
    assert code == sign_module.EXIT_REFUSED
    assert not out.exists() and not summary.exists()


def test_a_verify_by_a_themes_only_key_writes_nothing(tmp_path, monkeypatch):
    private, keys_path = _signer(tmp_path, signs=(THEMES,))
    code, out, summary = _run_verify(tmp_path, monkeypatch, _answer(private).encode("ascii"), keys_path)
    assert code == sign_module.EXIT_REFUSED
    assert not out.exists() and not summary.exists()
