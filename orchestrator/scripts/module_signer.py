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

**Batch mode** (the "Sign a release's modules" workflow, ``.github/workflows/sign-release.yml``)::

    MODULE_SIGNING_KEY=... python -I orchestrator/scripts/module_signer.py --batch FILE --out FILE

``FILE`` is the batch the workflow's first job printed for the approver, written to a file by a step with no key:
canonical JSON of a list of 1 to ``BATCH_MAX`` entries, each exactly ``{"id", "version", "digest", "signed_text"}``.
Each entry's ``signed_text`` is held to exactly the checks above, with the entry's ``digest`` as the approved one,
and must name the entry's id and version; no id appears twice. If any entry fails, nothing is signed and nothing is
written. Otherwise ``--out`` gets a JSON list of ``{"keyId", "signature"}``, in the batch's order.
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
from typing import Dict, List, Optional, Sequence, Tuple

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

BATCH_MAX = 20
BATCH_MAX_BYTES = 1024 * 1024
BATCH_ENTRY_KEYS = frozenset({"id", "version", "digest", "signed_text"})
BATCH_UNREADABLE = "The batch file can't be read as ASCII text of at most 1 MiB, so nothing was signed."
BATCH_NOT_A_LIST = f"The batch must be a JSON list of 1 to {BATCH_MAX} entries, so nothing was signed."
BATCH_ENTRY_SHAPE = (
    "Entry {number} of the batch must be exactly {{id, version, digest, signed_text}}, all text, so nothing was "
    "signed."
)
BATCH_ENTRY_REFUSED = "Entry {number} of the batch: {reason}"
BATCH_NAMES_DIFFER = "Entry {number} of the batch names another id or version than its text, so nothing was signed."
BATCH_ID_TWICE = "Entry {number} of the batch names a module an earlier entry names, so nothing was signed."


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


def _batch_entries(batch_text: Optional[str]) -> List[Dict[str, str]]:
    """The batch's entries: a list of 1 to ``BATCH_MAX``, each exactly the four keys, all text."""
    try:
        entries = json.loads(batch_text or "")
    except (ValueError, RecursionError):
        raise SignerRefused(BATCH_NOT_A_LIST) from None
    if not isinstance(entries, list) or not 1 <= len(entries) <= BATCH_MAX:
        raise SignerRefused(BATCH_NOT_A_LIST)
    for number, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict) or set(entry) != BATCH_ENTRY_KEYS:
            raise SignerRefused(BATCH_ENTRY_SHAPE.format(number=number))
        if not all(isinstance(value, str) for value in entry.values()):
            raise SignerRefused(BATCH_ENTRY_SHAPE.format(number=number))
    return entries


def _checked_entry(number: int, entry: Dict[str, str]) -> Tuple[bytes, str]:
    """The bytes to sign for one entry and the id they name: the single mode's checks, with the entry's digest."""
    try:
        message = checked_text(entry["signed_text"], entry["digest"])
    except SignerRefused as refused:
        raise SignerRefused(BATCH_ENTRY_REFUSED.format(number=number, reason=refused)) from None
    payload = json.loads(message)
    if payload["id"] != entry["id"] or payload["version"] != entry["version"]:
        raise SignerRefused(BATCH_NAMES_DIFFER.format(number=number))
    return message, payload["id"]


def checked_batch(batch_text: Optional[str]) -> List[bytes]:
    """The bytes to sign for every entry, in order, once every entry passes and no id is named twice;
    ``SignerRefused`` for the first that does not (and then nothing is signed)."""
    messages: List[bytes] = []
    seen: List[str] = []
    for number, entry in enumerate(_batch_entries(batch_text), start=1):
        message, module_id = _checked_entry(number, entry)
        if module_id in seen:
            raise SignerRefused(BATCH_ID_TWICE.format(number=number))
        messages.append(message)
        seen.append(module_id)
    return messages


def sign_batch(batch_text: Optional[str], pem: Optional[str]) -> List[Dict[str, str]]:
    """``[{keyId, signature}, ...]`` in the batch's order, once every entry passes; ``SignerRefused`` otherwise."""
    messages = checked_batch(batch_text)
    key = _private_key(pem)
    spki = key.public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
    key_id = key_id_of(spki)
    return [{"keyId": key_id, "signature": base64.b64encode(key.sign(message)).decode(ASCII)}
            for message in messages]


def _read_batch(path: str) -> str:
    """The batch file's text: ASCII (canonical JSON is), at most ``BATCH_MAX_BYTES``."""
    try:
        raw = Path(path).read_bytes()
        if len(raw) > BATCH_MAX_BYTES:
            raise SignerRefused(BATCH_UNREADABLE)
        return raw.decode(ASCII)
    except (OSError, UnicodeError):
        raise SignerRefused(BATCH_UNREADABLE) from None


def _write(out: str, answer: object) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(answer, separators=CANONICAL_SEPARATORS) + "\n", encoding=ASCII)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Sign the environment's text (or, with ``--batch``, every entry of the batch file) and write the answer to
    ``--out``: exit 0, or 1 with one sentence on stderr and nothing written."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="the file to write {keyId, signature} (or a list of them) to")
    parser.add_argument("--batch", help="a batch file: sign every entry, or none")
    args = parser.parse_args(argv)
    try:
        if args.batch:
            answer: object = sign_batch(_read_batch(args.batch), os.environ.get(KEY_ENV))
        else:
            answer = sign(os.environ.get(TEXT_ENV), os.environ.get(DIGEST_ENV), os.environ.get(KEY_ENV))
    except SignerRefused as refused:
        sys.stderr.write(f"{refused}\n")
        return EXIT_REFUSED
    _write(args.out, answer)
    key_id = answer[0]["keyId"] if isinstance(answer, list) else answer["keyId"]
    sys.stdout.write(f"Signed with key {key_id}\n")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
