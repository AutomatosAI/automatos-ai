"""PRD-290 — sign a module's manifest with Automatos's module key, for the "Sign a module" workflow.

``.github/workflows/sign-module.yml`` runs it in two jobs (docs/module-host/signing-a-module.md)::

    cd orchestrator
    python -m scripts.sign_module prepare --manifest module.json [--summary FILE] [--outputs FILE]
    MODULE_SIGNING_KEY=... python -m scripts.sign_module sign --manifest module.json --digest HEX --out DIR \
        [--summary FILE]

``prepare`` reads the manifest with core's own check (``manifest.parse_manifest``) and refuses, with one plain
sentence and exit 1, text that is not a module's manifest (a theme's ``theme.json``, any other bundle, anything
that is not JSON) and a module outside the namespaces Automatos signs for (``ids.RESERVED_NAMESPACES``). Otherwise
it prints the id, the version, the digest (``manifest.manifest_digest``) and the exact text that is signed
(``signed_bytes.signed_bytes``), and appends them to the job summary and the step outputs when asked.

``sign`` does the same, then refuses when the digest differs from the one the approver saw (``--digest``, the
first job's). It signs ``signed_bytes(manifest)`` with the Ed25519 key in ``MODULE_SIGNING_KEY`` (a PKCS#8 PEM),
builds the envelope ``{form, algorithm, keyId, signature}`` (``signature.py``) and checks it with core's own
``signature_verify.verify(..., kind=SIGNS_MODULES)`` against the keys file (``signature_verify.KEYS_PATH``). Only
a verified verdict by the key the envelope names counts: a key not in the file, not active, or not marked to sign
modules fails the run, and nothing is written. Then it writes ``signature.json`` (the envelope) and ``signed.json``
(``{id, version, digest}``) to ``--out``.

The key is read from the environment by ``sign`` alone and never printed, logged or written; its id is.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

# Make orchestrator package imports work when run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cryptography.exceptions import UnsupportedAlgorithm  # noqa: E402
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: E402
from cryptography.hazmat.primitives.serialization import (  # noqa: E402
    Encoding, PublicFormat, load_pem_private_key,
)

from services.module_host.errors import ManifestRefused  # noqa: E402
from services.module_host.ids import RESERVED_NAMESPACES  # noqa: E402
from services.module_host.manifest import Manifest, manifest_digest, parse_manifest  # noqa: E402
from services.module_host.signed_bytes import (  # noqa: E402
    SIGNATURE_FORM, SIGNED_TEXT_ENCODING, signed_bytes, signed_payload,
)
from services.themes.signature_verify import (  # noqa: E402
    SIGNS_MODULES, STATUS_ACTIVE, SigningKey, SigningKeysError, key_id_of, load_keys, verify,
)
from services.themes.signing import SIGNATURE_ALGORITHM  # noqa: E402

KEY_ENV = "MODULE_SIGNING_KEY"
ENVELOPE_FILE = "signature.json"
SIGNED_FILE = "signed.json"
TEXT_ENCODING = "utf-8"
ASCII = "ascii"
EXIT_OK, EXIT_REFUSED = 0, 1
_DIGEST = re.compile(r"[0-9a-f]{64}")

NOT_JSON = "The manifest isn't JSON, so it is not a module's manifest and nothing was signed."
NOT_A_MODULE = "This is not a module's manifest core takes, so nothing was signed: {reason}"
NOT_OURS = (
    "{module} is in the {namespace} namespace; Automatos signs only modules in {ours}, so nothing was signed."
)
BAD_DIGEST = "The digest the approver saw must be 64 lower-case hex characters, so nothing was signed."
DIGEST_DIFFERS = (
    "The manifest's digest is {actual}, not the {expected} the approver saw, so nothing was signed."
)
NO_KEY = (
    f"The {KEY_ENV} secret is not set for this run, so nothing was signed. A maintainer adds it to the "
    "module-signing environment (an Ed25519 private key, PKCS#8 PEM)."
)
BAD_KEY = f"{KEY_ENV} is not a readable unencrypted private key (PKCS#8 PEM expected), so nothing was signed."
NOT_ED25519 = f"{KEY_ENV} is not an Ed25519 key; module signatures are Ed25519, so nothing was signed."
KEYS_UNREADABLE = "Core's signing keys file can't be read ({reason}), so nothing was signed."
KEY_NOT_LISTED = "The key {key_id} is not in core's signing keys file, so nothing was signed."
KEY_NOT_ACTIVE = "The key {key_id} is {status} in core's signing keys file, so nothing was signed."
KEY_NOT_FOR_MODULES = (
    'The key {key_id} does not sign modules (its entry in core\'s signing keys file needs "signs" with "modules"), '
    "so nothing was signed."
)
NOT_VERIFIED = "Core's check does not verify the signature by {key_id}, so nothing was signed."


class SigningRefused(ValueError):
    """Why nothing was prepared or signed: one plain sentence that never holds the key."""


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
    """A signed manifest: the envelope core takes beside it, and its id, version and digest."""

    envelope: Dict[str, str]
    names: Dict[str, str]


def prepare(manifest_text: str) -> Prepared:
    """The manifest read by core's check, once it is a module Automatos signs for; ``SigningRefused`` otherwise."""
    try:
        document = json.loads(manifest_text)
    except ValueError:
        raise SigningRefused(NOT_JSON) from None
    try:
        manifest = parse_manifest(document)
    except ManifestRefused as refused:
        raise SigningRefused(NOT_A_MODULE.format(reason=refused.message)) from None
    if manifest.namespace not in RESERVED_NAMESPACES:
        raise SigningRefused(NOT_OURS.format(module=manifest.id, namespace=manifest.namespace,
                                             ours=", ".join(RESERVED_NAMESPACES)))
    text = signed_bytes(manifest).decode(SIGNED_TEXT_ENCODING)
    return Prepared(manifest=manifest, digest=manifest_digest(manifest), signed_text=text)


def _private_key(pem: Optional[str]) -> Ed25519PrivateKey:
    """The Ed25519 private key in ``pem``; the reason never quotes the key."""
    if pem is None or not pem.strip():
        raise SigningRefused(NO_KEY)
    try:
        key = load_pem_private_key(pem.encode(ASCII), password=None)
    except (ValueError, TypeError, UnsupportedAlgorithm):
        raise SigningRefused(BAD_KEY) from None
    if not isinstance(key, Ed25519PrivateKey):
        raise SigningRefused(NOT_ED25519)
    return key


def _envelope(prepared: Prepared, key: Ed25519PrivateKey) -> Dict[str, str]:
    """``{form, algorithm, keyId, signature}`` for the prepared manifest, signed by ``key``."""
    spki = key.public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
    signature = key.sign(signed_bytes(prepared.manifest))
    return {
        "form": SIGNATURE_FORM, "algorithm": SIGNATURE_ALGORITHM, "keyId": key_id_of(spki),
        "signature": base64.b64encode(signature).decode(ASCII),
    }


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


def sign(manifest_text: str, approved_digest: str, pem: Optional[str], keys_path: Optional[Path] = None) -> Signed:
    """The manifest signed with ``pem`` and checked by core (module docstring); ``SigningRefused`` otherwise.

    ``keys_path`` defaults to core's keys file (``signature_verify.KEYS_PATH``).
    """
    if not isinstance(approved_digest, str) or _DIGEST.fullmatch(approved_digest) is None:
        raise SigningRefused(BAD_DIGEST)
    prepared = prepare(manifest_text)
    if prepared.digest != approved_digest:
        raise SigningRefused(DIGEST_DIFFERS.format(actual=prepared.digest, expected=approved_digest))
    envelope = _envelope(prepared, _private_key(pem))
    _check_with_core(prepared, envelope, keys_path)
    return Signed(envelope=envelope, names=prepared.names())


def _json_line(value: Mapping[str, Any]) -> str:
    return json.dumps(value, separators=(",", ":")) + "\n"


def _append(path: Optional[str], text: str) -> None:
    """Append ``text`` to ``path`` (the job summary or the step outputs) when one is given."""
    if path:
        with open(path, "a", encoding=TEXT_ENCODING) as target:
            target.write(text)


def _prepared_report(prepared: Prepared) -> Tuple[str, str, str]:
    """What ``prepare`` prints, appends to the job summary, and appends to the step outputs."""
    names = prepared.names()
    lines = (f"Module: {names['id']}\nVersion: {names['version']}\nDigest: {names['digest']}\n"
             f"Signed text: {prepared.signed_text}\n")
    summary = (
        "## Module to sign\n\n"
        f"| | |\n|---|---|\n| Module | `{names['id']}` |\n| Version | `{names['version']}` |\n"
        f"| Digest | `{names['digest']}` |\n\n"
        f"The signature signs exactly this text:\n\n```\n{prepared.signed_text}\n```\n\n"
    )
    outputs = "".join(f"{name}={value}\n" for name, value in names.items())
    return lines, summary, outputs


def _signed_report(signed: Signed) -> Tuple[str, str]:
    """What ``sign`` prints and appends to the job summary: no key, ever."""
    names = signed.names
    lines = (f"Signed: {names['id']} {names['version']}\nDigest: {names['digest']}\n"
             f"Key id: {signed.envelope['keyId']}\n")
    summary = (
        f"## Signed {names['id']} {names['version']}\n\n"
        f"Key id: `{signed.envelope['keyId']}`\n\n"
        f"`{ENVELOPE_FILE}` (the signature core takes beside the manifest):\n\n"
        f"```json\n{_json_line(signed.envelope)}```\n\n"
        f"`{SIGNED_FILE}`:\n\n```json\n{_json_line(names)}```\n\n"
    )
    return lines, summary


def _run_prepare(args: argparse.Namespace) -> None:
    prepared = prepare(Path(args.manifest).read_text(encoding=TEXT_ENCODING))
    lines, summary, outputs = _prepared_report(prepared)
    sys.stdout.write(lines)
    _append(args.summary, summary)
    _append(args.outputs, outputs)


def _run_sign(args: argparse.Namespace) -> None:
    manifest_text = Path(args.manifest).read_text(encoding=TEXT_ENCODING)
    signed = sign(manifest_text, args.digest, os.environ.get(KEY_ENV))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / ENVELOPE_FILE).write_text(_json_line(signed.envelope), encoding=TEXT_ENCODING)
    (out / SIGNED_FILE).write_text(_json_line(signed.names), encoding=TEXT_ENCODING)
    lines, summary = _signed_report(signed)
    sys.stdout.write(lines)
    _append(args.summary, summary)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m scripts.sign_module", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="check a manifest and show what would be signed")
    prep.add_argument("--manifest", required=True, help="the module.json file")
    prep.add_argument("--summary", help="a Markdown file to append the summary to (the job summary)")
    prep.add_argument("--outputs", help="a file to append id=, version= and digest= lines to (the step outputs)")
    prep.set_defaults(run=_run_prepare)
    sig = commands.add_parser("sign", help=f"sign a manifest with the key in {KEY_ENV}")
    sig.add_argument("--manifest", required=True, help="the module.json file")
    sig.add_argument("--digest", required=True, help="the digest the approver saw (prepare's)")
    sig.add_argument("--out", required=True, help=f"the folder to write {ENVELOPE_FILE} and {SIGNED_FILE} into")
    sig.add_argument("--summary", help="a Markdown file to append the summary to (the job summary)")
    sig.set_defaults(run=_run_sign)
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
