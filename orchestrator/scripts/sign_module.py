"""PRD-290 — the keyless half of the "Sign a module" workflow: read a manifest before it is signed, check after.

``.github/workflows/sign-module.yml`` runs it in its prepare and verify jobs, never in the job that holds the key
(that job runs ``module_signer.py`` alone; docs/module-host/signing-a-module.md)::

    cd orchestrator
    python -m scripts.sign_module prepare --manifest module.json [--expect-digest HEX] [--actor LOGIN] \
        [--summary FILE] [--outputs FILE]
    python -m scripts.sign_module verify --manifest module.json --digest HEX --signed-text TEXT \
        --answer signer.json --out DIR [--summary FILE]

``prepare`` reads the manifest with core's own check (``manifest.parse_manifest``) and refuses, with one plain
sentence and exit 1, text that is not a module's manifest (a theme's ``theme.json``, any other bundle, anything
that is not JSON or not UTF-8) and a module outside the namespaces Automatos signs for (``ids.RESERVED_NAMESPACES``),
and, when ``--expect-digest`` is given, a manifest whose digest is another. Otherwise it prints the id, the version,
the digest (``manifest.manifest_digest``) and the exact text that is signed (``signed_bytes.signed_bytes``). The job
summary also shows who started the run and what the module asks for: its publisher, needs, permission keys, scopes
and every part with its files' paths and sha256. The step outputs carry the id, version, digest and signed text.

``verify`` reads the manifest again and refuses it unless its digest is the one the approver saw and its signed
text is exactly the text the signer signed. It builds the envelope ``{form, algorithm, keyId, signature}`` from the
signer's ``{keyId, signature}`` and checks it with core's own ``signature_verify.verify(..., kind=SIGNS_MODULES)``
against the keys file (``signature_verify.KEYS_PATH``). Only a verified verdict by the key the envelope names counts:
a key not in the file, not active, or not marked to sign modules is refused, and nothing is written. Then it writes
``signature.json`` (the envelope) and ``signed.json`` (``{id, version, digest}``) to ``--out``.

No key is ever read here.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

# Make orchestrator package imports work when run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.module_host.errors import ManifestRefused  # noqa: E402
from services.module_host.ids import RESERVED_NAMESPACES  # noqa: E402
from services.module_host.manifest import Manifest, manifest_digest, parse_manifest  # noqa: E402
from services.module_host.signed_bytes import (  # noqa: E402
    SIGNATURE_ALGORITHM, SIGNATURE_FORM, SIGNED_TEXT_ENCODING, signed_bytes, signed_payload,
)
from services.themes.signature_verify import (  # noqa: E402
    SIGNS_MODULES, STATUS_ACTIVE, SigningKey, SigningKeysError, load_keys, verify,
)

ENVELOPE_FILE = "signature.json"
SIGNED_FILE = "signed.json"
TEXT_ENCODING = "utf-8"
ANSWER_KEYS = frozenset({"keyId", "signature"})
EXIT_OK, EXIT_REFUSED = 0, 1
BACKTICK = "`"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_BACKTICK_RUN = re.compile(r"`+")

NOT_JSON = "The manifest isn't JSON, so it is not a module's manifest and nothing was signed."
NOT_A_MODULE = "This is not a module's manifest core takes, so nothing was signed: {reason}"
NOT_OURS = (
    "{module} is in the {namespace} namespace; Automatos signs only modules in {ours}, so nothing was signed."
)
BAD_DIGEST = "{which} must be 64 lower-case hex characters, so nothing was signed."
NOT_EXPECTED = "The manifest's digest is {actual}, not the {expected} expected, so nothing was signed."
DIGEST_DIFFERS = "The manifest's digest is {actual}, not the {expected} the approver saw, so nothing is published."
TEXT_DIFFERS = "The manifest's signed text is not the text the signer signed, so nothing is published."
NOT_AN_ANSWER = "The signer's answer must be exactly {\"keyId\": ..., \"signature\": ...}, so nothing is published."
KEYS_UNREADABLE = "Core's signing keys file can't be read ({reason}), so nothing is published."
KEY_NOT_LISTED = "The key {key_id} is not in core's signing keys file, so nothing is published."
KEY_NOT_ACTIVE = "The key {key_id} is {status} in core's signing keys file, so nothing is published."
KEY_NOT_FOR_MODULES = (
    'The key {key_id} does not sign modules (its entry in core\'s signing keys file needs "signs" with "modules"), '
    "so nothing is published."
)
NOT_VERIFIED = "Core's check does not verify the signature by {key_id}, so nothing is published."


class SigningRefused(ValueError):
    """Why nothing was prepared or published: one plain sentence."""


@dataclass(frozen=True)
class Prepared:
    """A manifest Automatos may sign: its id, version and digest, and the exact text a signature signs."""

    manifest: Manifest
    digest: str
    signed_text: str

    def names(self) -> Dict[str, str]:
        """``{id, version, digest}``: what the approver checks, and what ``signed.json`` holds."""
        return {"id": self.manifest.id, "version": self.manifest.version, "digest": self.digest}


@dataclass(frozen=True)
class Signed:
    """A signed manifest core's check took: the envelope that goes beside it, and its id, version and digest."""

    envelope: Dict[str, str]
    names: Dict[str, str]


def _checked_digest(value: Any, which: str) -> str:
    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        raise SigningRefused(BAD_DIGEST.format(which=which))
    return value


def prepare(manifest_text: str, expected_digest: Optional[str] = None) -> Prepared:
    """The manifest read by core's check, once it is a module Automatos signs for (and has ``expected_digest``,
    when one is given); ``SigningRefused`` otherwise."""
    try:
        document = json.loads(manifest_text)
    except (ValueError, RecursionError):
        raise SigningRefused(NOT_JSON) from None
    try:
        manifest = parse_manifest(document)
    except ManifestRefused as refused:
        raise SigningRefused(NOT_A_MODULE.format(reason=refused.message)) from None
    except RecursionError:
        raise SigningRefused(NOT_JSON) from None
    if manifest.namespace not in RESERVED_NAMESPACES:
        raise SigningRefused(NOT_OURS.format(module=manifest.id, namespace=manifest.namespace,
                                             ours=", ".join(RESERVED_NAMESPACES)))
    prepared = Prepared(manifest=manifest, digest=manifest_digest(manifest),
                        signed_text=signed_bytes(manifest).decode(SIGNED_TEXT_ENCODING))
    if expected_digest:
        expected = _checked_digest(expected_digest, "The expected digest")
        if prepared.digest != expected:
            raise SigningRefused(NOT_EXPECTED.format(actual=prepared.digest, expected=expected))
    return prepared


def asks(manifest: Manifest) -> Dict[str, Any]:
    """What the module asks for, as the approver reads it: publisher, needs, permission keys, scopes and parts."""
    parts = [{"socket": part.socket, "form": part.form,
              "files": [{"path": item.path, "sha256": item.sha256} for item in part.files],
              "chart": part.chart, "images": list(part.images), "needs": list(part.needs)}
             for part in manifest.parts]
    return {
        "name": manifest.name, "publisher": manifest.publisher,
        "needs": {"core": manifest.core_range, "modules": list(manifest.hard_needs),
                  "optional": list(manifest.optional_needs)},
        "permissions": list(manifest.permissions), "scopes": list(manifest.scopes), "parts": parts,
    }


def _answer(answer_text: str) -> Dict[str, str]:
    """The signer's ``{keyId, signature}``, both text; ``SigningRefused`` otherwise."""
    try:
        answer = json.loads(answer_text)
    except (ValueError, RecursionError):
        raise SigningRefused(NOT_AN_ANSWER) from None
    if not isinstance(answer, dict) or set(answer) != ANSWER_KEYS:
        raise SigningRefused(NOT_AN_ANSWER)
    if not all(isinstance(value, str) and value for value in answer.values()):
        raise SigningRefused(NOT_AN_ANSWER)
    return {"keyId": answer["keyId"], "signature": answer["signature"]}


def _why_untrusted(keys: Sequence[SigningKey], key_id: str) -> str:
    """Why core would not take a signature by ``key_id`` under ``keys``."""
    entry = next((key for key in keys if key.key_id == key_id), None)
    if entry is None:
        return KEY_NOT_LISTED.format(key_id=key_id)
    if entry.status != STATUS_ACTIVE:
        return KEY_NOT_ACTIVE.format(key_id=key_id, status=entry.status)
    if not entry.signs_kind(SIGNS_MODULES):
        return KEY_NOT_FOR_MODULES.format(key_id=key_id)
    return NOT_VERIFIED.format(key_id=key_id)


def _check_with_core(prepared: Prepared, envelope: Mapping[str, str], keys_path: Optional[Path]) -> None:
    """Core's own check of the envelope: a verified verdict by the key ``keyId`` names, or ``SigningRefused``."""
    try:
        keys = load_keys(keys_path)
    except SigningKeysError as unreadable:
        raise SigningRefused(KEYS_UNREADABLE.format(reason=str(unreadable))) from None
    verdict = verify(signed_payload(prepared.manifest), envelope["signature"], keys, kind=SIGNS_MODULES)
    if not verdict.verified or verdict.key_id != envelope["keyId"]:
        raise SigningRefused(_why_untrusted(keys, envelope["keyId"]))


def verify_signed(manifest_text: str, approved_digest: str, signed_text: str, answer_text: str,
                  keys_path: Optional[Path] = None) -> Signed:
    """The envelope for the signer's answer, once core's check takes it (module docstring); ``SigningRefused``
    otherwise. ``keys_path`` defaults to core's keys file (``signature_verify.KEYS_PATH``)."""
    approved = _checked_digest(approved_digest, "The digest the approver saw")
    prepared = prepare(manifest_text)
    if prepared.digest != approved:
        raise SigningRefused(DIGEST_DIFFERS.format(actual=prepared.digest, expected=approved))
    if prepared.signed_text != signed_text:
        raise SigningRefused(TEXT_DIFFERS)
    answer = _answer(answer_text)
    envelope = {"form": SIGNATURE_FORM, "algorithm": SIGNATURE_ALGORITHM, **answer}
    _check_with_core(prepared, envelope, keys_path)
    return Signed(envelope=envelope, names=prepared.names())


def _json_line(value: Mapping[str, Any]) -> str:
    return json.dumps(value, separators=(",", ":")) + "\n"


def _fenced(text: str, language: str = "") -> str:
    """``text`` in a code fence longer than any run of backticks inside it, so it can't close the fence."""
    longest = max((len(run) for run in _BACKTICK_RUN.findall(text)), default=0)
    fence = BACKTICK * max(3, longest + 1)
    return f"{fence}{language}\n{text}\n{fence}\n"


def _read(path: str) -> str:
    """A file's text; text that is not UTF-8 is refused as no manifest."""
    try:
        return Path(path).read_text(encoding=TEXT_ENCODING)
    except UnicodeError:
        raise SigningRefused(NOT_JSON) from None


def _append(path: Optional[str], text: str) -> None:
    """Append ``text`` to ``path`` (the job summary or the step outputs) when one is given."""
    if path:
        with open(path, "a", encoding=TEXT_ENCODING) as target:
            target.write(text)


def _prepared_report(prepared: Prepared, actor: Optional[str]) -> Tuple[str, str, str]:
    """What ``prepare`` prints, appends to the job summary, and appends to the step outputs."""
    names = prepared.names()
    lines = "".join(f"{key.capitalize()}: {value}\n" for key, value in names.items())
    lines += f"Signed text: {prepared.signed_text}\n"
    started = f"Started by: `{actor}`\n\n" if actor else ""
    summary = (
        "## Module to sign\n\n" + started +
        f"| | |\n|---|---|\n| Module | `{names['id']}` |\n| Version | `{names['version']}` |\n"
        f"| Digest | `{names['digest']}` |\n\n"
        "What it asks for (from its manifest):\n\n"
        + _fenced(json.dumps(asks(prepared.manifest), indent=2, ensure_ascii=True), "json")
        + "\nThe signature signs exactly this text:\n\n" + _fenced(prepared.signed_text) + "\n"
    )
    outputs = "".join(f"{key}={value}\n" for key, value in names.items())
    outputs += f"signed_text={prepared.signed_text}\n"
    return lines, summary, outputs


def _signed_report(signed: Signed) -> Tuple[str, str]:
    """What ``verify`` prints and appends to the job summary."""
    names = signed.names
    lines = (f"Signed: {names['id']} {names['version']}\nDigest: {names['digest']}\n"
             f"Key id: {signed.envelope['keyId']}\n")
    summary = (
        f"## Signed {names['id']} {names['version']}\n\nKey id: `{signed.envelope['keyId']}`\n\n"
        f"`{ENVELOPE_FILE}` (the signature core takes beside the manifest):\n\n"
        + _fenced(_json_line(signed.envelope).rstrip("\n"), "json")
        + f"\n`{SIGNED_FILE}`:\n\n" + _fenced(_json_line(names).rstrip("\n"), "json") + "\n"
    )
    return lines, summary


def _run_prepare(args: argparse.Namespace) -> None:
    prepared = prepare(_read(args.manifest), args.expect_digest)
    lines, summary, outputs = _prepared_report(prepared, args.actor)
    sys.stdout.write(lines)
    _append(args.summary, summary)
    _append(args.outputs, outputs)


def write_signed(signed: Signed, out: Path) -> None:
    """Write ``signature.json`` (the envelope) and ``signed.json`` (``{id, version, digest}``) into ``out``: the
    exact bytes both signing workflows publish."""
    out.mkdir(parents=True, exist_ok=True)
    (out / ENVELOPE_FILE).write_text(_json_line(signed.envelope), encoding=TEXT_ENCODING)
    (out / SIGNED_FILE).write_text(_json_line(signed.names), encoding=TEXT_ENCODING)


def _run_verify(args: argparse.Namespace) -> None:
    signed = verify_signed(_read(args.manifest), args.digest, args.signed_text, _read(args.answer))
    write_signed(signed, Path(args.out))
    lines, summary = _signed_report(signed)
    sys.stdout.write(lines)
    _append(args.summary, summary)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m scripts.sign_module", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="check a manifest and show what would be signed")
    prep.add_argument("--manifest", required=True, help="the module.json file")
    prep.add_argument("--expect-digest", help="refuse unless the manifest has this digest (empty: no check)")
    prep.add_argument("--actor", help="who started the run, for the summary")
    prep.add_argument("--summary", help="a Markdown file to append the summary to (the job summary)")
    prep.add_argument("--outputs", help="a file to append id=, version=, digest=, signed_text= lines to")
    prep.set_defaults(run=_run_prepare)
    ver = commands.add_parser("verify", help="check the signer's answer with core and write the envelope")
    ver.add_argument("--manifest", required=True, help="the module.json file")
    ver.add_argument("--digest", required=True, help="the digest the approver saw (prepare's)")
    ver.add_argument("--signed-text", required=True, help="the text the signer signed (prepare's)")
    ver.add_argument("--answer", required=True, help="the signer's {keyId, signature} file")
    ver.add_argument("--out", required=True, help=f"the folder to write {ENVELOPE_FILE} and {SIGNED_FILE} into")
    ver.add_argument("--summary", help="a Markdown file to append the summary to (the job summary)")
    ver.set_defaults(run=_run_verify)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run a subcommand: exit 0 when done, 1 with one plain sentence on stderr when refused, 2 for usage."""
    args = _parser().parse_args(argv)
    try:
        args.run(args)
    except SigningRefused as refused:
        sys.stderr.write(f"{refused}\n")
        return EXIT_REFUSED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
