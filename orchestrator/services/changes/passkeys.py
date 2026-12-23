"""PRD-316 §4.2, §11.4: checking a signature a passkey made.

A passkey signs what the authenticator says (``authenticator_data``) followed by the SHA-256 of what the browser
says (``client_data_json``), and the browser's part carries our challenge. ``signature_problem`` checks every one
of those, in the order the Executor does. It holds no key and signs nothing.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional
from urllib.parse import urlsplit

from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

ASSERTION = "webauthn.get"
USER_PRESENT, USER_VERIFIED, BACKUP_ELIGIBLE = 0x01, 0x04, 0x08
HOST_HASH_BYTES = 32
FLAGS_AT = HOST_HASH_BYTES
MIN_AUTHENTICATOR_BYTES = 37  # the host's hash, the flags and the counter
MAX_PART_CHARS = 8_192
KEYID_PREFIX, KEYID_DIGITS = "pk-", 32

NOT_VERIFIED = "The passkey's signature does not check out. Nothing was approved."
WRONG_SITE = "The passkey was used on a different site, so its signature does not count here."
NOT_THE_PERSON = "The passkey did not confirm who was using it. Try again with a fingerprint, a face or its PIN."
UNREADABLE = "The passkey's answer could not be read."


class PasskeyError(ValueError):
    """The key or the signature is malformed. Its message says why."""


@dataclass(frozen=True)
class PasskeySignature:
    """One signature, and the two records it covers."""

    sig: bytes
    authenticator_data: bytes
    client_data_json: bytes

    @property
    def synced(self) -> bool:
        """Whether this passkey may be copied between its owner's devices."""
        return bool(self.authenticator_data[FLAGS_AT] & BACKUP_ELIGIBLE)

    def entry(self, keyid: str) -> Dict[str, str]:
        """The signature as the envelope carries it."""
        return {"keyid": keyid, **{name: base64.b64encode(getattr(self, name)).decode("ascii")
                                   for name in ("sig", "authenticator_data", "client_data_json")}}


def _bytes(text: Any, what: str) -> bytes:
    if not isinstance(text, str) or not text or len(text) > MAX_PART_CHARS:
        raise PasskeyError(f"{what} must be base64 text")
    try:
        return base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise PasskeyError(f"{what} is not valid base64") from exc


def read_signature(parts: Mapping[str, Any]) -> PasskeySignature:
    """The signature the browser sent, decoded. Nothing is verified here."""
    read = {name: _bytes(parts.get(name), name) for name in ("sig", "authenticator_data", "client_data_json")}
    if len(read["authenticator_data"]) < MIN_AUTHENTICATOR_BYTES:
        raise PasskeyError("authenticator_data is too short")
    return PasskeySignature(**read)


def load_public_key(text: Any) -> ec.EllipticCurvePublicKey:
    """A passkey's public half: a P-256 key as DER SubjectPublicKeyInfo, in base64."""
    try:
        key = serialization.load_der_public_key(_bytes(text, "public_key"))
    except (ValueError, TypeError, UnsupportedAlgorithm) as exc:
        raise PasskeyError("public_key is not a key this can read") from exc
    if not isinstance(key, ec.EllipticCurvePublicKey) or not isinstance(key.curve, ec.SECP256R1):
        raise PasskeyError("public_key must be a P-256 key, the kind every passkey can make")
    return key


def key_id(public_key: str) -> str:
    """The key's id, worked out from the key itself."""
    return KEYID_PREFIX + hashlib.sha256(_bytes(public_key, "public_key")).hexdigest()[:KEYID_DIGITS]


def site_of(address: str) -> str:
    """The origin of the web app at ``address``: its scheme, host and port."""
    parts = urlsplit(address)
    return f"{parts.scheme}://{parts.netloc}".lower()


def host_of(site: str) -> str:
    """The host name passkeys for ``site`` belong to."""
    return (urlsplit(site).hostname or "").lower()


def _client_data(raw: bytes) -> Dict[str, Any]:
    try:
        value = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def _base64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def signature_problem(signature: PasskeySignature, *, public_key: str, challenge: bytes, site: str) -> Optional[str]:
    """Why this signature does not count, or None when it does."""
    said, authenticator = _client_data(signature.client_data_json), signature.authenticator_data
    if said.get("type") != ASSERTION or said.get("challenge") != _base64url(challenge):
        return NOT_VERIFIED
    at_home = authenticator[:HOST_HASH_BYTES] == hashlib.sha256(host_of(site).encode("utf-8")).digest()
    if said.get("origin") != site or said.get("crossOrigin", False) is not False or not at_home:
        return WRONG_SITE
    if authenticator[FLAGS_AT] & (USER_PRESENT | USER_VERIFIED) != USER_PRESENT | USER_VERIFIED:
        return NOT_THE_PERSON
    message = authenticator + hashlib.sha256(signature.client_data_json).digest()
    try:
        load_public_key(public_key).verify(signature.sig, message, ec.ECDSA(hashes.SHA256()))
    except InvalidSignature:
        return NOT_VERIFIED
    return None
