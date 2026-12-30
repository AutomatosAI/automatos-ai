"""X25519 + HKDF-SHA256 + AES-256-GCM sealed-box secret encryption & decryption.

Aligned byte-for-byte with Control Plane ``cluster_job_signer.seal_secret_for_agent``.
Always decrypts into a mutable ``bytearray`` and zeroes intermediate shared/AES keys
in ``finally`` blocks.
"""
from __future__ import annotations

import base64
import os
from typing import Any, Mapping, Optional

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

SEALED_SECRET_ALG = "X25519-HKDF-SHA256-AES256GCM"
SEALED_BOX_INFO_PREFIX = "automatos-cluster-secret-v1:"
AES_KEY_LEN = 32
AES_GCM_IV_LEN = 12
HKDF_SALT_LEN = 16


def zero_bytearray(buf: bytearray) -> None:
    """Overwrite every byte of a mutable bytearray in place with zeros."""
    for idx in range(len(buf)):
        buf[idx] = 0


def decode_b64(value: str) -> bytes:
    """Decode standard or URL-safe base64 with flexible padding."""
    cleaned = value.strip()
    padded = cleaned + ("=" * ((-len(cleaned)) % 4))
    try:
        return base64.b64decode(padded, validate=True)
    except ValueError:
        return base64.urlsafe_b64decode(padded)


def load_x25519_public_key(
    encoded: str | X25519PublicKey,
    error_cls: type[Exception] = ValueError,
) -> X25519PublicKey:
    """Load an X25519 public key from PEM or base64 raw 32-byte encoding."""
    if isinstance(encoded, X25519PublicKey):
        return encoded
    text = encoded.strip()
    if text.startswith("-----BEGIN"):
        loaded = serialization.load_pem_public_key(text.encode("ascii"))
        if not isinstance(loaded, X25519PublicKey):
            raise error_cls("PEM key is not an X25519 public key")
        return loaded
    return X25519PublicKey.from_public_bytes(decode_b64(text))


def _derive_sealed_box_key(shared_secret: bytes, salt: bytes, kid: str) -> bytearray:
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=AES_KEY_LEN,
        salt=salt,
        info=f"{SEALED_BOX_INFO_PREFIX}{kid}".encode("utf-8"),
    )
    return bytearray(hkdf.derive(shared_secret))


def _validate_sealed_aad(
    aad_text: str,
    kid: str,
    expected_namespace: Optional[str],
    expected_secret_name: Optional[str],
    error_cls: type[Exception],
) -> bytes:
    if not aad_text.startswith(f"{kid}:"):
        raise error_cls("sealed_secret aad does not bind expected kid")
    if expected_namespace and expected_secret_name:
        suffix = f":{expected_namespace}:{expected_secret_name}"
        if not aad_text.endswith(suffix):
            raise error_cls(
                f"sealed_secret aad does not bind target {expected_namespace}/{expected_secret_name}"
            )
    return aad_text.encode("utf-8")


def seal_secret_box(
    recipient_public_key: str | X25519PublicKey,
    plaintext: bytes,
    *,
    kid: str,
    aad_context: str = "",
) -> dict[str, str]:
    """Encrypt secret bytes matching Control Plane ``seal_secret_for_agent`` byte-for-byte."""
    recipient_pub = load_x25519_public_key(recipient_public_key)
    ephemeral_priv = X25519PrivateKey.generate()
    ephemeral_pub_raw = ephemeral_priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    shared = bytearray(ephemeral_priv.exchange(recipient_pub))
    aes_key = bytearray()
    try:
        salt = os.urandom(HKDF_SALT_LEN)
        iv = os.urandom(AES_GCM_IV_LEN)
        aad = f"{kid}:{aad_context}".encode("utf-8")
        aes_key = _derive_sealed_box_key(bytes(shared), salt, kid)
        ciphertext = AESGCM(bytes(aes_key)).encrypt(iv, plaintext, aad)
        return {
            "alg": SEALED_SECRET_ALG,
            "kid": kid,
            "ephemeral_public_key": base64.b64encode(ephemeral_pub_raw).decode("ascii"),
            "salt": base64.b64encode(salt).decode("ascii"),
            "iv": base64.b64encode(iv).decode("ascii"),
            "aad": aad.decode("utf-8"),
            "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
        }
    finally:
        zero_bytearray(shared)
        zero_bytearray(aes_key)


def unseal_secret_box_raw(
    private_keys_by_kid: Mapping[str, X25519PrivateKey],
    sealed_box: Mapping[str, Any],
    *,
    expected_namespace: Optional[str],
    expected_secret_name: Optional[str],
    crypto_error_cls: type[Exception],
    unknown_kid_cls: type[Exception],
) -> bytearray:
    """Decrypt a Control Plane sealed secret box into a mutable bytearray."""
    alg = str(sealed_box.get("alg") or "").strip().lower()
    if alg != SEALED_SECRET_ALG.lower():
        raise crypto_error_cls(f"Unsupported sealed_secret alg: {sealed_box.get('alg')!r}")
    kid = str(sealed_box.get("kid") or "").strip()
    if not kid or kid not in private_keys_by_kid:
        raise unknown_kid_cls(f"Unknown secret-encryption key id: {kid!r}")
    aad_bytes = _validate_sealed_aad(
        str(sealed_box.get("aad") or ""),
        kid,
        expected_namespace,
        expected_secret_name,
        crypto_error_cls,
    )
    try:
        eph_pub = load_x25519_public_key(str(sealed_box["ephemeral_public_key"]), crypto_error_cls)
        salt = decode_b64(str(sealed_box["salt"]))
        iv = decode_b64(str(sealed_box["iv"]))
        ciphertext = decode_b64(str(sealed_box["ciphertext"]))
    except (KeyError, ValueError) as exc:
        raise crypto_error_cls("Malformed sealed_secret payload") from exc

    shared = bytearray(private_keys_by_kid[kid].exchange(eph_pub))
    aes_key = bytearray()
    try:
        aes_key = _derive_sealed_box_key(bytes(shared), salt, kid)
        plaintext = AESGCM(bytes(aes_key)).decrypt(iv, ciphertext, aad_bytes)
        return bytearray(plaintext)
    except InvalidTag as exc:
        raise crypto_error_cls("Failed to authenticate sealed_secret ciphertext") from exc
    finally:
        zero_bytearray(shared)
        zero_bytearray(aes_key)
