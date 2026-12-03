"""PRD-290 — the one program that holds Automatos's module key: it signs the text the approver saw, nothing else.

The "Sign a module" workflow (``.github/workflows/sign-module.yml``) runs it in its sign job, with
``python -I`` and nothing installed but ``cryptography`` (``module-signer-requirements.txt``)::

    MODULE_SIGNING_KEY=... SIGNED_TEXT=... APPROVED_DIGEST=... python -I orchestrator/scripts/module_signer.py --out FILE

It imports the standard library and ``cryptography`` only: never core's services, models or settings, so the key is
never in a process that loaded the service stack. The tests hold it to that (an AST check of its imports).

``SIGNED_TEXT`` is the exact text a module's signature signs: the canonical JSON of ``{form, digest, id, version}``
(``services/module_host/signed_bytes.py``), as the workflow's first job printed it for the approver. It is taken only
when, with the standard library's ``json`` alone:

* it is canonical: dumping it again with sorted keys, no spaces and ASCII only gives the same text;
* it has exactly those four keys, the module signature's form, and an id in a namespace Automatos signs for
  (``SIGNED_NAMESPACES``, held equal to core's ``ids.RESERVED_NAMESPACES`` by a test);
* its digest is ``APPROVED_DIGEST``, the one the approver saw.

Then it signs those bytes with the Ed25519 key in ``MODULE_SIGNING_KEY`` (a PKCS#8 PEM) and writes
``{"keyId", "signature"}`` to ``--out``. The workflow's verify job, with no key, checks that answer with core's own
check before anything is published. A refusal is one sentence on stderr and exit 1, and nothing is written. The key
is never printed or written; its id is.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat, load_pem_private_key

KEY_ENV = "MODULE_SIGNING_KEY"
TEXT_ENV = "SIGNED_TEXT"
DIGEST_ENV = "APPROVED_DIGEST"
SIGNATURE_FORM = "automatos-module-signature/v1"  # signed_bytes.SIGNATURE_FORM (a test holds them equal)
SIGNED_NAMESPACES = ("automatos",)  # ids.RESERVED_NAMESPACES (a test holds them equal)
SIGNED_KEYS = frozenset({"form", "id", "version", "digest"})
CANONICAL_SEPARATORS = (",", ":")
KEY_ID_PREFIX = "ed25519:"
KEY_ID_HEX_CHARS = 16
ASCII = "ascii"
EXIT_OK, EXIT_REFUSED = 0, 1
_DIGEST = re.compile(r"[0-9a-f]{64}")
_NAMESPACE = re.compile(r"([a-z][a-z0-9]{0,19})\.")

BAD_DIGEST = "The digest the approver saw must be 64 lower-case hex characters, so nothing was signed."
NOT_JSON = "The text to sign isn't JSON, so nothing was signed."
NOT_PAYLOAD = "The text to sign must be exactly {form, id, version, digest}, so nothing was signed."
NOT_CANONICAL = "The text to sign isn't canonical JSON (sorted keys, no spaces, ASCII only), so nothing was signed."
WRONG_FORM = f'The text to sign must have the form "{SIGNATURE_FORM}", so nothing was signed.'
NOT_OURS = "The module is not in a namespace Automatos signs for ({ours}), so nothing was signed."
DIGEST_DIFFERS = "The text to sign names another digest than the one the approver saw, so nothing was signed."
NO_KEY = f"The {KEY_ENV} secret is not set for this run, so nothing was signed."
BAD_KEY = f"{KEY_ENV} is not a readable unencrypted private key (PKCS#8 PEM expected), so nothing was signed."
NOT_ED25519 = f"{KEY_ENV} is not an Ed25519 key; module signatures are Ed25519, so nothing was signed."


class SignerRefused(ValueError):
    """Why nothing was signed: one plain sentence that never holds the key."""


def _canonical(payload: Dict[str, object]) -> str:
    return json.dumps(payload, sort_keys=True, separators=CANONICAL_SEPARATORS, ensure_ascii=True)


def _in_signed_namespace(module_id: object) -> bool:
    match = _NAMESPACE.match(module_id) if isinstance(module_id, str) else None
    return match is not None and match.group(1) in SIGNED_NAMESPACES


def checked_text(text: Optional[str], approved_digest: Optional[str]) -> bytes:
    """The bytes to sign, once ``text`` passes every check in the module docstring; ``SignerRefused`` otherwise."""
    if not isinstance(approved_digest, str) or _DIGEST.fullmatch(approved_digest) is None:
        raise SignerRefused(BAD_DIGEST)
    try:
        payload = json.loads(text or "")
    except (ValueError, RecursionError):
        raise SignerRefused(NOT_JSON) from None
    if not isinstance(payload, dict) or set(payload) != SIGNED_KEYS:
        raise SignerRefused(NOT_PAYLOAD)
    if not all(isinstance(value, str) for value in payload.values()) or _canonical(payload) != text:
        raise SignerRefused(NOT_CANONICAL)
    if payload["form"] != SIGNATURE_FORM:
        raise SignerRefused(WRONG_FORM)
    if not _in_signed_namespace(payload["id"]):
        raise SignerRefused(NOT_OURS.format(ours=", ".join(SIGNED_NAMESPACES)))
    if payload["digest"] != approved_digest:
        raise SignerRefused(DIGEST_DIFFERS)
    return text.encode(ASCII)


def _private_key(pem: Optional[str]) -> Ed25519PrivateKey:
    """The Ed25519 private key in ``pem``; the reason never quotes the key."""
    if pem is None or not pem.strip():
        raise SignerRefused(NO_KEY)
    try:
        key = load_pem_private_key(pem.encode(ASCII), password=None)
    except (ValueError, TypeError, UnsupportedAlgorithm):
        raise SignerRefused(BAD_KEY) from None
    if not isinstance(key, Ed25519PrivateKey):
        raise SignerRefused(NOT_ED25519)
    return key


def key_id_of(spki_der: bytes) -> str:
    """``ed25519:`` and the first 16 hex of sha256(SPKI DER), as core's ``signature_verify.key_id_of`` gives it."""
    return KEY_ID_PREFIX + hashlib.sha256(spki_der).hexdigest()[:KEY_ID_HEX_CHARS]


def sign(text: Optional[str], approved_digest: Optional[str], pem: Optional[str]) -> Dict[str, str]:
    """``{keyId, signature}``: ``text`` signed with ``pem`` once it passes the checks; ``SignerRefused`` otherwise."""
    message = checked_text(text, approved_digest)
    key = _private_key(pem)
    spki = key.public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
    return {"keyId": key_id_of(spki), "signature": base64.b64encode(key.sign(message)).decode(ASCII)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Sign the environment's text and write the answer to ``--out``: exit 0, or 1 with one sentence on stderr."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="the file to write {keyId, signature} to")
    args = parser.parse_args(argv)
    try:
        answer = sign(os.environ.get(TEXT_ENV), os.environ.get(DIGEST_ENV), os.environ.get(KEY_ENV))
    except SignerRefused as refused:
        sys.stderr.write(f"{refused}\n")
        return EXIT_REFUSED
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(answer, separators=CANONICAL_SEPARATORS) + "\n", encoding=ASCII)
    sys.stdout.write(f"Signed with key {answer['keyId']}\n")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
