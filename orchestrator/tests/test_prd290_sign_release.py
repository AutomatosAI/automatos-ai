"""Signing a release's modules: ``scripts/sign_release.py`` (prepare, verify), ``scripts/release_request.py`` and
``scripts/module_signer.py --batch``.

Every key is made in the test (an RS256 key standing in for GitHub's OIDC keys, an Ed25519 module key); the keys
file is written to a temporary path; the registry is a fake or an unreachable one. Pinned:

* a good request goes end to end: the proof verifies, prepare reads every module, the batch signer signs every
  entry, verify takes every answer, and the files it writes for each module are byte for byte the files "Sign a
  module" writes for the same manifest;
* the request is refused, with one sentence, when it is off its shape in any way, when the run's request_id is off
  its form or not the request's id, when a module is at another version than the tag, outside the automatos
  namespace or named twice;
* the batch signer refuses the whole batch, and writes nothing, for one bad entry, an empty or too long batch, an id
  named twice or an entry whose id or version is not its text's; verify writes nothing when one answer fails.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from tests import helpers_sign_release as h  # first: it sets the environment and the path
from scripts import module_signer, release_request, sign_module, sign_release  # noqa: E402
from scripts.module_signer import SignerRefused  # noqa: E402
from scripts.release_proof import audience_for, verify_proof  # noqa: E402
from scripts.release_request import RequestRefused, parse_request  # noqa: E402
from scripts.sign_module import SigningRefused  # noqa: E402
from services.themes import signature_verify  # noqa: E402


def _prepared(document: Optional[Dict[str, Any]] = None, request_id: str = h.REQUEST_ID):
    raw = h.request_bytes(document)
    return sign_release.prepare_release(raw, request_id, h.claims_for(raw), h.ALLOWED_REPOSITORY, h.ALLOWED_WORKFLOW)


def _batch() -> str:
    return sign_release.batch_text(_prepared()[1])


# --- end to end --------------------------------------------------------------------------------------------------


def test_a_good_request_goes_end_to_end_and_writes_what_single_signing_writes(tmp_path, monkeypatch):
    issuer, private = h.Issuer(), Ed25519PrivateKey.generate()
    keys_path = h.keys_file(tmp_path, private)
    raw = h.request_bytes()
    claims = verify_proof(issuer.token(h.claims_for(raw)), audience_for(raw), issuer.key_for)
    request, prepared = sign_release.prepare_release(raw, h.REQUEST_ID, claims, h.ALLOWED_REPOSITORY,
                                                     h.ALLOWED_WORKFLOW)
    assert [item.manifest.id for item in prepared] == [h.FIRST, h.SECOND]
    batch = sign_release.batch_text(prepared)
    assert json.loads(batch) == [{**item.names(), "signed_text": item.signed_text} for item in prepared]
    answers = module_signer.sign_batch(batch, h.pem(private))
    signed = sign_release.verify_release(raw, batch, json.dumps(answers), keys_path)
    sign_release.write_release(signed, tmp_path / "release")

    monkeypatch.setattr(signature_verify, "KEYS_PATH", keys_path)
    for item, text in zip(prepared, request.manifests):
        (tmp_path / "module.json").write_text(text, encoding="utf-8")
        answer = module_signer.sign(item.signed_text, item.digest, h.pem(private))
        (tmp_path / "answer.json").write_text(json.dumps(answer), encoding="utf-8")
        single = tmp_path / "single" / item.manifest.id
        assert sign_module.main(["verify", "--manifest", str(tmp_path / "module.json"), "--digest", item.digest,
                                 "--signed-text", item.signed_text, "--answer", str(tmp_path / "answer.json"),
                                 "--out", str(single)]) == sign_module.EXIT_OK
        for name in (sign_module.ENVELOPE_FILE, sign_module.SIGNED_FILE):
            assert (tmp_path / "release" / item.manifest.id / name).read_bytes() == (single / name).read_bytes()


def _write_inputs(tmp_path: Path, raw: bytes) -> Dict[str, Path]:
    files = {"request": tmp_path / "request.json", "claims": tmp_path / "claims.json"}
    files["request"].write_bytes(raw)
    files["claims"].write_text(json.dumps(h.claims_for(raw)), encoding="utf-8")
    return files


def test_a_page_longer_than_github_shows_is_refused_and_nothing_is_handed_on(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sign_release, "urllib_fetch", h.unreachable)
    monkeypatch.setattr(sign_release, "SUMMARY_MAX_BYTES", 100)
    files = _write_inputs(tmp_path, h.request_bytes())
    assert sign_release.main(_prepare_args(files, tmp_path)) == sign_release.EXIT_REFUSED
    assert capsys.readouterr().err.strip() == sign_release.SUMMARY_TOO_LONG
    assert not (tmp_path / "outputs").exists() and not (tmp_path / "summary.md").exists()


def _prepare_args(files: Dict[str, Path], tmp_path: Path) -> List[str]:
    return ["prepare", "--request", str(files["request"]), "--request-id", h.REQUEST_ID,
            "--claims", str(files["claims"]), "--release-repository", h.ALLOWED_REPOSITORY,
            "--release-workflow", h.ALLOWED_WORKFLOW, "--registry", h.REGISTRY_HOST,
            "--package-prefix", h.PACKAGE_PREFIX, "--actor", "someone",
            "--summary", str(tmp_path / "summary.md"), "--outputs", str(tmp_path / "outputs")]


def test_the_commands_prepare_then_verify_and_write_the_artifact_layout(tmp_path, monkeypatch, capsys):
    private = Ed25519PrivateKey.generate()
    monkeypatch.setattr(signature_verify, "KEYS_PATH", h.keys_file(tmp_path, private))
    monkeypatch.setattr(sign_release, "urllib_fetch", h.unreachable)
    raw = h.request_bytes()
    files = _write_inputs(tmp_path, raw)
    assert sign_release.main(_prepare_args(files, tmp_path)) == sign_release.EXIT_OK
    outputs = (tmp_path / "outputs").read_text(encoding="utf-8").splitlines()
    assert len(outputs) == 1 and outputs[0].startswith("batch=")
    batch = outputs[0][len("batch="):]
    assert batch == _batch()
    shown = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "The registry could not be read" in shown and "asks for nothing new" not in shown

    (tmp_path / "batch.json").write_text(batch, encoding="ascii")
    monkeypatch.setenv(module_signer.KEY_ENV, h.pem(private))
    answers = tmp_path / "signer" / "answers.json"
    assert module_signer.main(["--batch", str(tmp_path / "batch.json"), "--out", str(answers)]) == 0
    out = tmp_path / "module-signatures"
    code = sign_release.main(["verify", "--request", str(files["request"]), "--batch", str(tmp_path / "batch.json"),
                              "--answers", str(answers), "--out", str(out), "--summary", str(tmp_path / "s.md")])
    assert code == sign_release.EXIT_OK
    assert sorted(path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file()) == sorted(
        f"{module}/{name}" for module in (h.FIRST, h.SECOND) for name in ("signature.json", "signed.json"))
    assert h.FIRST in (tmp_path / "s.md").read_text(encoding="utf-8")


# --- the request's shape -----------------------------------------------------------------------------------------


def _doc(**changes: Any) -> Dict[str, Any]:
    return {**h.request_document(), **changes}


def _release(**changes: str) -> Dict[str, Any]:
    return h.request_document(**changes)


REQUEST_REFUSALS = {
    "not json": b"not json",
    "not utf-8": b'{"form": "\xff"}',
    "too big": b" " * (release_request.REQUEST_MAX_BYTES + 1),
    "a list": b"[]",
    "a key twice": h.request_bytes()[:-1] + b', "id": "' + h.REQUEST_ID.encode() + b'"}',
    "an extra key": h.request_bytes(_doc(extra="x")),
    "a key missing": h.request_bytes({k: v for k, v in h.request_document().items() if k != "release"}),
    "another form": h.request_bytes(_doc(form="automatos-module-signing-request/v2")),
    "an id in upper case": h.request_bytes(_doc(id=h.REQUEST_ID.upper())),
    "an id too short": h.request_bytes(_doc(id="0" * 31)),
    "release with an extra key": h.request_bytes(_release(branch="main")),
    "release repository without owner": h.request_bytes(_release(repository="example-modules")),
    "release repository with a space": h.request_bytes(_release(repository="example org/x")),
    "tag without the prefix": h.request_bytes(_release(tag="v0.1.0")),
    "tag with two numbers": h.request_bytes(_release(tag="module-v0.1")),
    "tag with a leading zero": h.request_bytes(_release(tag="module-v0.01.0")),
    "tag with a pre-release": h.request_bytes(_release(tag="module-v0.1.0-rc.1")),
    "commit in upper case": h.request_bytes(_release(commit="C" * 40)),
    "commit too short": h.request_bytes(_release(commit="c" * 39)),
    "run not digits": h.request_bytes(_release(run="12a")),
    "no modules": h.request_bytes(_doc(modules=[])),
    "21 modules": h.request_bytes(_doc(modules=[{"manifest": "{}"}] * 21)),
    "a module with an extra key": h.request_bytes(_doc(modules=[{"manifest": "{}", "files": {}}])),
    "a manifest that is not text": h.request_bytes(_doc(modules=[{"manifest": {"bundle": 1}}])),
}


@pytest.mark.parametrize("case", sorted(REQUEST_REFUSALS))
def test_a_request_off_its_shape_is_refused(case):
    with pytest.raises(RequestRefused):
        parse_request(REQUEST_REFUSALS[case])


def test_a_good_request_reads_its_release():
    request = parse_request(h.request_bytes())
    assert (request.id, request.release.tag, request.release.version) == (h.REQUEST_ID, h.TAG, h.VERSION)
    assert request.release.ref == f"refs/tags/{h.TAG}"
    assert request.release.run_url == f"https://github.com/{h.ALLOWED_REPOSITORY}/actions/runs/{h.RUN}"


@pytest.mark.parametrize("request_id", ["", h.REQUEST_ID.upper(), h.REQUEST_ID + "0", "f" * 32],
                         ids=["empty", "upper case", "too long", "another id"])
def test_a_request_id_off_its_form_or_not_the_request_id_is_refused(request_id):
    with pytest.raises(RequestRefused):
        _prepared(request_id=request_id)


# --- the modules -------------------------------------------------------------------------------------------------


def test_a_module_at_another_version_than_the_tag_is_refused():
    document = h.request_document([h.manifest_text(h.FIRST), h.manifest_text(h.SECOND, version="0.2.0")])
    with pytest.raises(SigningRefused) as refused:
        _prepared(document)
    assert str(refused.value) == sign_release.WRONG_VERSION.format(number=2, version="0.2.0", tag_version=h.VERSION)


def test_a_module_named_twice_is_refused():
    document = h.request_document([h.manifest_text(h.FIRST), h.manifest_text(h.FIRST, name="Again")])
    with pytest.raises(SigningRefused) as refused:
        _prepared(document)
    assert str(refused.value) == sign_release.ID_TWICE.format(number=2, module=h.FIRST)


@pytest.mark.parametrize("text", [h.manifest_text("acme.example"), "not json", "{}"],
                         ids=["outside automatos", "not json", "not a manifest"])
def test_a_module_core_check_refuses_is_refused_with_its_number(text):
    with pytest.raises(SigningRefused) as refused:
        _prepared(h.request_document([h.manifest_text(h.FIRST), text]))
    assert str(refused.value).startswith("Module 2 of the request: ")


# --- the batch signer --------------------------------------------------------------------------------------------


def test_the_batch_signer_signs_every_entry_in_order_with_one_key():
    private = Ed25519PrivateKey.generate()
    entries = json.loads(_batch())
    answers = module_signer.sign_batch(_batch(), h.pem(private))
    spki = private.public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
    assert [answer["keyId"] for answer in answers] == [signature_verify.key_id_of(spki)] * 2
    for entry, answer in zip(entries, answers):
        assert set(answer) == {"keyId", "signature"}
        private.public_key().verify(base64.b64decode(answer["signature"]), entry["signed_text"].encode("ascii"))


def _batch_with(index: int, **changes: str) -> str:
    entries = json.loads(_batch())
    entries[index] = {**entries[index], **changes}
    return json.dumps(entries)


BATCH_REFUSALS = {
    "the second entry's digest": lambda: _batch_with(1, digest="0" * 64),
    "the second entry's text not canonical": lambda: _batch_with(
        1, signed_text=json.dumps(json.loads(json.loads(_batch())[1]["signed_text"]), indent=1)),
    "the second entry outside automatos": lambda: _batch_with(
        1, signed_text=json.loads(_batch())[1]["signed_text"].replace(h.SECOND, "acme.other"), id="acme.other"),
    "the second entry's id not its text's": lambda: _batch_with(1, id=h.FIRST),
    "the second entry's version not its text's": lambda: _batch_with(1, version="9.9.9"),
    "an id twice": lambda: json.dumps([json.loads(_batch())[0]] * 2),
    "an extra key": lambda: json.dumps([{**json.loads(_batch())[0], "x": "y"}]),
    "an entry that is no object": lambda: json.dumps(["text"]),
    "an empty batch": lambda: "[]",
    "21 entries": lambda: json.dumps([json.loads(_batch())[0]] * 21),
    "not json": lambda: "not json",
    "an object": lambda: "{}",
}


@pytest.mark.parametrize("case", sorted(BATCH_REFUSALS))
def test_the_batch_signer_refuses_the_whole_batch(case):
    with pytest.raises(SignerRefused):
        module_signer.sign_batch(BATCH_REFUSALS[case](), h.pem(Ed25519PrivateKey.generate()))


def test_a_refused_batch_writes_nothing_and_never_shows_the_key(tmp_path, monkeypatch, capsys):
    private = Ed25519PrivateKey.generate()
    batch = tmp_path / "batch.json"
    batch.write_text(_batch_with(1, digest="0" * 64), encoding="ascii")
    monkeypatch.setenv(module_signer.KEY_ENV, h.pem(private))
    out = tmp_path / "signer" / "answers.json"
    assert module_signer.main(["--batch", str(batch), "--out", str(out)]) == module_signer.EXIT_REFUSED
    assert not out.exists()
    printed = capsys.readouterr()
    assert printed.err.startswith("Entry 2 of the batch: ")
    body = "".join(line for line in h.pem(private).splitlines() if not line.startswith("-----"))
    assert body not in printed.out + printed.err


# --- verify ------------------------------------------------------------------------------------------------------


def _answers(private: Ed25519PrivateKey) -> List[Dict[str, str]]:
    return module_signer.sign_batch(_batch(), h.pem(private))


VERIFY_REFUSALS = {
    "answers swapped": lambda answers: list(reversed(answers)),
    "one answer missing": lambda answers: answers[:1],
    "an answer off its shape": lambda answers: [answers[0], {"keyId": answers[1]["keyId"]}],
    "an answer by another key": lambda answers: [answers[0], _answers(Ed25519PrivateKey.generate())[1]],
}


@pytest.mark.parametrize("case", sorted(VERIFY_REFUSALS))
def test_verify_refuses_and_writes_nothing_when_one_answer_fails(tmp_path, monkeypatch, case):
    private = Ed25519PrivateKey.generate()
    monkeypatch.setattr(signature_verify, "KEYS_PATH", h.keys_file(tmp_path, private))
    files = {"request": tmp_path / "request.json", "batch": tmp_path / "batch.json",
             "answers": tmp_path / "answers.json"}
    files["request"].write_bytes(h.request_bytes())
    files["batch"].write_text(_batch(), encoding="ascii")
    files["answers"].write_text(json.dumps(VERIFY_REFUSALS[case](_answers(private))), encoding="ascii")
    out = tmp_path / "module-signatures"
    code = sign_release.main(["verify", "--request", str(files["request"]), "--batch", str(files["batch"]),
                              "--answers", str(files["answers"]), "--out", str(out)])
    assert code == sign_release.EXIT_REFUSED
    assert not out.exists()
