"""PRD-290 — "Sign a module": ``scripts/sign_module.py`` and ``.github/workflows/sign-module.yml``.

Every key is an Ed25519 pair generated in the test; the keys file is written to a temporary path. Pinned:

* ``prepare`` refuses a module outside the namespaces Automatos signs for, a theme's ``theme.json`` and text that
  is not JSON, each with one sentence; for an ``automatos`` module it gives the id, the version, the digest
  (``manifest_digest``) and the exact signed text (``signed_bytes``), and writes them to the summary and outputs;
* ``sign`` with a key the keys file marks ``"signs": ["modules"]`` gives an envelope core's ``check_signature``
  takes as reviewed, by that key; it refuses a key not in the file, a key that signs themes only (or has no
  ``signs``), a retired key, a digest other than the one the approver saw and a key that is not one, and writes
  nothing when it refuses;
* the key never appears in what the script prints or writes, only its id;
* the workflow: the manifest input reaches a step only through ``env``; no ``run`` holds an expression; only the
  sign job's Sign step reads a secret, ``MODULE_SIGNING_KEY``; the sign job runs on main only, in the
  ``module-signing`` environment, after ``prepare``, which has no environment and a read-only token.
"""
from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterator, Tuple

import pytest
import yaml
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
from scripts import sign_module  # noqa: E402
from scripts.sign_module import SigningRefused, prepare, sign  # noqa: E402
from services.module_host.manifest import manifest_digest, parse_manifest  # noqa: E402
from services.module_host.signature import SignatureVerdict, check_signature  # noqa: E402
from services.module_host.signed_bytes import signed_bytes  # noqa: E402
from services.themes import revocation_sync_state, signature_verify  # noqa: E402
from tests.test_prd288_w1_manifest import module_manifest  # noqa: E402

ROOT = _ORCH.parent
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "sign-module.yml"
THEME_MANIFEST = _ORCH / "tests" / "fixtures" / "themes" / "hello" / "theme.json"
OURS, THEIRS = "automatos.example", "acme.example"
MODULES, THEMES = signature_verify.SIGNS_MODULES, signature_verify.SIGNS_THEMES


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


def _keys_file(tmp_path: Path, *entries: dict) -> Path:
    path = tmp_path / "signing-keys.json"
    path.write_text(json.dumps({"schema": 1, "keys": list(entries)}), encoding="utf-8")
    return path


def _signer(tmp_path: Path, **entry_changes: Any) -> Tuple[Ed25519PrivateKey, Path]:
    private = Ed25519PrivateKey.generate()
    return private, _keys_file(tmp_path, _entry(private, **entry_changes))


def _digest(module_id: str = OURS) -> str:
    return manifest_digest(parse_manifest(module_manifest(module_id)))


# --- prepare -----------------------------------------------------------------------------------------------------


def test_prepare_gives_the_id_version_digest_and_signed_text_of_an_automatos_module():
    prepared = prepare(_manifest_text())
    manifest = parse_manifest(module_manifest(OURS))
    assert prepared.names() == {"id": OURS, "version": "0.1.0", "digest": manifest_digest(manifest)}
    assert prepared.signed_text.encode("ascii") == signed_bytes(manifest)
    assert json.loads(prepared.signed_text) == {
        "form": "automatos-module-signature/v1", "id": OURS, "version": "0.1.0", "digest": manifest_digest(manifest),
    }


def test_prepare_refuses_a_module_outside_the_namespaces_automatos_signs_for():
    with pytest.raises(SigningRefused) as refused:
        prepare(_manifest_text(THEIRS))
    assert THEIRS in str(refused.value) and "automatos" in str(refused.value)


def test_prepare_refuses_a_theme_manifest():
    with pytest.raises(SigningRefused) as refused:
        prepare(THEME_MANIFEST.read_text(encoding="utf-8"))
    assert "not a module's manifest" in str(refused.value)


@pytest.mark.parametrize("text", ["not json", "", "{", "[]"])
def test_prepare_refuses_text_that_is_not_a_module_manifest(text):
    with pytest.raises(SigningRefused):
        prepare(text)


def test_the_prepare_command_prints_and_writes_the_summary_and_outputs(tmp_path, capsys):
    manifest_file = tmp_path / "module.json"
    manifest_file.write_text(_manifest_text(), encoding="utf-8")
    summary, outputs = tmp_path / "summary.md", tmp_path / "outputs"
    code = sign_module.main(["prepare", "--manifest", str(manifest_file), "--summary", str(summary),
                             "--outputs", str(outputs)])
    assert code == sign_module.EXIT_OK
    digest = _digest()
    assert f"Digest: {digest}" in capsys.readouterr().out
    assert outputs.read_text(encoding="utf-8").splitlines() == [f"id={OURS}", "version=0.1.0", f"digest={digest}"]
    assert digest in summary.read_text(encoding="utf-8")


def test_the_prepare_command_refuses_with_one_sentence_and_exit_1(tmp_path, capsys):
    manifest_file = tmp_path / "module.json"
    manifest_file.write_text(_manifest_text(THEIRS), encoding="utf-8")
    outputs = tmp_path / "outputs"
    assert sign_module.main(["prepare", "--manifest", str(manifest_file), "--outputs", str(outputs)]) == 1
    assert capsys.readouterr().err.count("\n") == 1
    assert not outputs.exists()


# --- sign --------------------------------------------------------------------------------------------------------


def test_a_signed_manifest_is_reviewed_by_core_check_signature(db, tmp_path, monkeypatch):
    private, keys_path = _signer(tmp_path)
    signed = sign(_manifest_text(), _digest(), _pem(private), keys_path)
    key_id = _entry(private)["keyId"]
    assert set(signed.envelope) == {"form", "algorithm", "keyId", "signature"}
    assert signed.envelope["keyId"] == key_id
    assert signed.names == {"id": OURS, "version": "0.1.0", "digest": _digest()}
    monkeypatch.setattr(signature_verify, "KEYS_PATH", keys_path)
    manifest = parse_manifest(module_manifest(OURS))
    assert check_signature(db, manifest, signed.envelope) == SignatureVerdict(True, key_id)


def test_a_key_that_signs_themes_and_modules_signs(tmp_path):
    private, keys_path = _signer(tmp_path, signs=(THEMES, MODULES))
    assert sign(_manifest_text(), _digest(), _pem(private), keys_path).envelope["keyId"] == _entry(private)["keyId"]


def test_a_key_not_in_the_keys_file_is_refused(tmp_path):
    _, keys_path = _signer(tmp_path)
    stranger = Ed25519PrivateKey.generate()
    with pytest.raises(SigningRefused) as refused:
        sign(_manifest_text(), _digest(), _pem(stranger), keys_path)
    assert _entry(stranger)["keyId"] in str(refused.value) and "not in" in str(refused.value)


@pytest.mark.parametrize("signs", [(THEMES,), None], ids=["themes only", "no signs"])
def test_a_key_that_does_not_sign_modules_is_refused(tmp_path, signs):
    private, keys_path = _signer(tmp_path, signs=signs)
    with pytest.raises(SigningRefused) as refused:
        sign(_manifest_text(), _digest(), _pem(private), keys_path)
    assert "does not sign modules" in str(refused.value)


def test_a_retired_key_is_refused(tmp_path):
    private, keys_path = _signer(tmp_path, status="retired")
    with pytest.raises(SigningRefused) as refused:
        sign(_manifest_text(), _digest(), _pem(private), keys_path)
    assert "retired" in str(refused.value)


def test_a_digest_other_than_the_one_the_approver_saw_is_refused(tmp_path):
    private, keys_path = _signer(tmp_path)
    with pytest.raises(SigningRefused) as refused:
        sign(_manifest_text(), "0" * 64, _pem(private), keys_path)
    assert "approver saw" in str(refused.value)
    with pytest.raises(SigningRefused):
        sign(_manifest_text(), "not a digest", _pem(private), keys_path)


@pytest.mark.parametrize("pem", [None, "", "not a key"])
def test_no_key_or_a_key_that_is_not_one_is_refused(tmp_path, pem):
    _, keys_path = _signer(tmp_path)
    with pytest.raises(SigningRefused):
        sign(_manifest_text(), _digest(), pem, keys_path)


def test_a_namespace_automatos_does_not_sign_for_is_refused_before_the_key_is_read(tmp_path):
    private, keys_path = _signer(tmp_path)
    with pytest.raises(SigningRefused):
        sign(_manifest_text(THEIRS), _digest(THEIRS), _pem(private), keys_path)


def _run_sign(tmp_path: Path, monkeypatch, pem: str, keys_path: Path, digest: str) -> Tuple[int, Path, Path]:
    manifest_file, out, summary = tmp_path / "module.json", tmp_path / "out", tmp_path / "summary.md"
    manifest_file.write_text(_manifest_text(), encoding="utf-8")
    monkeypatch.setenv(sign_module.KEY_ENV, pem)
    monkeypatch.setattr(signature_verify, "KEYS_PATH", keys_path)
    code = sign_module.main(["sign", "--manifest", str(manifest_file), "--digest", digest, "--out", str(out),
                             "--summary", str(summary)])
    return code, out, summary


def _key_traces(private: Ed25519PrivateKey) -> Tuple[str, ...]:
    """The PEM's base64 body and the raw private bytes, as hex and base64: none may appear anywhere."""
    pem_body = "".join(line for line in _pem(private).splitlines() if not line.startswith("-----"))
    raw = private.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
    return pem_body, raw.hex(), base64.b64encode(raw).decode("ascii")


def test_the_sign_command_writes_the_envelope_and_names_and_never_the_key(tmp_path, monkeypatch, capsys):
    private, keys_path = _signer(tmp_path)
    code, out, summary = _run_sign(tmp_path, monkeypatch, _pem(private), keys_path, _digest())
    assert code == sign_module.EXIT_OK
    envelope = json.loads((out / sign_module.ENVELOPE_FILE).read_text(encoding="utf-8"))
    names = json.loads((out / sign_module.SIGNED_FILE).read_text(encoding="utf-8"))
    assert envelope["keyId"] == _entry(private)["keyId"] and names == {"id": OURS, "version": "0.1.0",
                                                                       "digest": _digest()}
    printed = capsys.readouterr()
    assert f"Key id: {envelope['keyId']}" in printed.out
    everything = printed.out + printed.err + summary.read_text(encoding="utf-8") + "".join(
        path.read_text(encoding="utf-8") for path in out.iterdir())
    assert all(trace not in everything for trace in _key_traces(private))


def test_a_refused_sign_writes_nothing_and_never_shows_the_key(tmp_path, monkeypatch, capsys):
    private, keys_path = _signer(tmp_path, signs=(THEMES,))
    code, out, summary = _run_sign(tmp_path, monkeypatch, _pem(private), keys_path, _digest())
    assert code == sign_module.EXIT_REFUSED
    assert not out.exists() and not summary.exists()
    printed = capsys.readouterr()
    assert all(trace not in printed.out + printed.err for trace in _key_traces(private))


# --- the workflow ------------------------------------------------------------------------------------------------

WORKFLOW = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
JOBS = WORKFLOW["jobs"]


def _strings(node: Any, path: Tuple[Any, ...] = ()) -> Iterator[Tuple[Tuple[Any, ...], str]]:
    """Every text in the workflow with the path that leads to it."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _strings(value, path + (key,))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _strings(value, path + (index,))
    elif isinstance(node, str):
        yield path, node


def test_the_workflow_is_run_by_hand_with_one_manifest_input():
    triggers = WORKFLOW.get("on", WORKFLOW.get(True))  # YAML 1.1 reads a bare `on` as true
    assert list(triggers) == ["workflow_dispatch"]
    assert list(triggers["workflow_dispatch"]["inputs"]) == ["manifest"]


def test_the_manifest_input_reaches_a_step_only_through_env():
    uses = [(path, text) for path, text in _strings(WORKFLOW) if "inputs." in text]
    assert uses, "the workflow reads its input somewhere"
    for path, text in uses:
        assert path[0] == "jobs" and path[2] == "steps" and path[4] == "env", path
        assert text.strip() == "${{ inputs.manifest }}"
    for path, text in _strings(WORKFLOW):
        if path[-1] == "run":
            assert "${{" not in text, path


def test_only_the_sign_step_of_the_sign_job_reads_the_secret():
    reads = [(path, text) for path, text in _strings(WORKFLOW) if "secrets." in text]
    assert len(reads) == 1
    path, text = reads[0]
    assert path[:3] == ("jobs", "sign", "steps") and path[4:] == ("env", "MODULE_SIGNING_KEY")
    assert JOBS["sign"]["steps"][path[3]]["name"] == "Sign"
    assert text.strip() == "${{ secrets.MODULE_SIGNING_KEY }}"


def test_the_sign_job_runs_on_main_only_in_the_module_signing_environment_after_prepare():
    job = JOBS["sign"]
    assert job["environment"] == "module-signing"
    assert job["if"] == "github.ref == 'refs/heads/main'"
    assert job["needs"] == "prepare"
    assert job["permissions"] == {"contents": "read"}
    assert "${{ needs.prepare.outputs.digest }}" in json.dumps(job["steps"])


def test_prepare_has_no_environment_no_secret_and_a_read_only_token():
    assert WORKFLOW["permissions"] == {}
    prepare_job = JOBS["prepare"]
    assert "environment" not in prepare_job
    assert prepare_job["permissions"] == {"contents": "read"}
    assert "secrets." not in yaml.safe_dump(prepare_job)
    assert set(JOBS) == {"prepare", "sign"}
