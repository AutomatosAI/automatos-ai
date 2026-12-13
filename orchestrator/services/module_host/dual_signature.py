"""EXP-020 (IDEA-032): Algorithm-agile dual-signature envelopes (Ed25519 + ML-DSA-65 / FIPS 204).

Uses Automatos's already-shipped ``cryptography`` (OpenSSL 4.x backend with native ``mldsa``) with
zero new dependencies. Supports both legacy ``automatos-module-signature/v1`` (single Ed25519) and
algorithm-agile ``automatos-module-signature/v2`` carrying multiple independent signature families
(e.g., classical ``ed25519`` + post-quantum ``ml-dsa-65``) so replacing either algorithm is a key-list
change rather than a format break.
"""
from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Mapping, Sequence, Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, mldsa

FORM_V1 = "automatos-module-signature/v1"
FORM_V2 = "automatos-module-signature/v2"
ALG_ED25519 = "ed25519"
ALG_ML_DSA_65 = "ml-dsa-65"
MAX_SIGNATURE_B64_CHARS = 8192  # Ed25519 is 88 chars; ML-DSA-65 (3309 B) is 4412 chars; leaves room for ML-DSA-87.


class DualSignatureError(ValueError):
    """Raised fail-closed whenever a dual-signature envelope fails structure, policy, or crypto checks."""


@dataclass(frozen=True)
class AgilePublicKey:
    key_id: str
    algorithm: str
    spki_der: bytes
    trust_root: str = "automatos"
    revoked: bool = False


@dataclass(frozen=True)
class DualVerdict:
    verified: bool
    form: str
    verified_algorithms: Tuple[str, ...]
    verified_key_ids: Tuple[str, ...]
    trust_roots: Tuple[str, ...]


def key_id_for_spki(algorithm: str, spki_der: bytes) -> str:
    """Derive canonical ``<algorithm>:<sha256[:16]>`` key identifier from SPKI DER bytes."""
    digest = hashlib.sha256(spki_der).hexdigest()[:16]
    return f"{algorithm}:{digest}"


def canonical_payload_bytes(payload: Mapping[str, Any]) -> bytes:
    """Deterministic ASCII canonical JSON bytes covered by every signature in an envelope."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _verify_ed25519(spki_der: bytes, sig: bytes, data: bytes) -> None:
    pub = serialization.load_der_public_key(spki_der)
    if not isinstance(pub, ed25519.Ed25519PublicKey):
        raise DualSignatureError("Public key SPKI does not match ed25519.")
    pub.verify(sig, data)


def _verify_ml_dsa_65(spki_der: bytes, sig: bytes, data: bytes) -> None:
    pub = serialization.load_der_public_key(spki_der)
    if not isinstance(pub, mldsa.MLDSA65PublicKey):
        raise DualSignatureError("Public key SPKI does not match ml-dsa-65.")
    pub.verify(sig, data)


_VERIFIERS: Dict[str, Callable[[bytes, bytes, bytes], None]] = {
    ALG_ED25519: _verify_ed25519,
    ALG_ML_DSA_65: _verify_ml_dsa_65,
}


def generate_keypair(algorithm: str, *, trust_root: str = "automatos") -> Tuple[Any, AgilePublicKey]:
    """Generate a private key and its corresponding ``AgilePublicKey`` metadata for ``algorithm``."""
    if algorithm == ALG_ED25519:
        priv: Any = ed25519.Ed25519PrivateKey.generate()
    elif algorithm == ALG_ML_DSA_65:
        priv = mldsa.MLDSA65PrivateKey.generate()
    else:
        raise DualSignatureError(f"Unsupported signing algorithm: {algorithm!r}")
    spki = priv.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return priv, AgilePublicKey(key_id=key_id_for_spki(algorithm, spki), algorithm=algorithm, spki_der=spki, trust_root=trust_root)


def sign_dual_envelope(
    payload: Mapping[str, Any],
    signers: Sequence[Tuple[Any, AgilePublicKey]],
) -> Dict[str, Any]:
    """Produce a ``automatos-module-signature/v2`` envelope signed by every signer in ``signers``."""
    if not signers:
        raise DualSignatureError("At least one signer is required.")
    data = canonical_payload_bytes(payload)
    entries = []
    for priv, pub in signers:
        if pub.algorithm not in _VERIFIERS:
            raise DualSignatureError(f"Unsupported signing algorithm: {pub.algorithm!r}")
        raw_sig = priv.sign(data)
        entries.append({
            "algorithm": pub.algorithm,
            "keyId": pub.key_id,
            "signature": base64.b64encode(raw_sig).decode("ascii"),
        })
    return {"form": FORM_V2, "signatures": entries}


def _extract_entries(envelope: Mapping[str, Any]) -> Tuple[str, Sequence[Mapping[str, Any]]]:
    form = envelope.get("form")
    if form == FORM_V1:
        return FORM_V1, ({"algorithm": envelope.get("algorithm"), "keyId": envelope.get("keyId"),
                          "signature": envelope.get("signature")},)
    if form == FORM_V2:
        sigs = envelope.get("signatures")
        if not isinstance(sigs, list) or not sigs:
            raise DualSignatureError("v2 envelope must carry a non-empty 'signatures' list.")
        return FORM_V2, sigs
    raise DualSignatureError(f"Unknown signature envelope form: {form!r}")


def _verify_one_entry(
    entry: Mapping[str, Any],
    data: bytes,
    key_index: Mapping[str, AgilePublicKey],
) -> AgilePublicKey:
    alg = entry.get("algorithm")
    key_id = entry.get("keyId")
    sig_b64 = entry.get("signature")
    if alg not in _VERIFIERS:
        raise DualSignatureError(f"Unsupported or unknown signature algorithm: {alg!r}")
    if not isinstance(key_id, str) or not isinstance(sig_b64, str) or not sig_b64 or len(sig_b64) > MAX_SIGNATURE_B64_CHARS:
        raise DualSignatureError("Malformed keyId or signature string in envelope entry.")
    key = key_index.get(key_id)
    if key is None or key.revoked:
        raise DualSignatureError(f"Key {key_id!r} is unknown or revoked.")
    if key.algorithm != alg:
        raise DualSignatureError(f"Key {key_id!r} algorithm mismatch: key is {key.algorithm!r}, envelope claims {alg!r}.")
    try:
        raw_sig = base64.b64decode(sig_b64, validate=True)
        _VERIFIERS[alg](key.spki_der, raw_sig, data)
    except (ValueError, InvalidSignature) as exc:
        raise DualSignatureError(f"Cryptographic verification failed for {alg} key {key_id!r}.") from exc
    return key


def verify_dual_envelope(
    payload: Mapping[str, Any],
    envelope: Mapping[str, Any],
    trusted_keys: Iterable[AgilePublicKey],
    *,
    required_algorithms: Sequence[str] = (ALG_ED25519, ALG_ML_DSA_65),
) -> DualVerdict:
    """Verify every signature in ``envelope`` and require all ``required_algorithms`` to pass independently."""
    form, entries = _extract_entries(envelope)
    data = canonical_payload_bytes(payload)
    key_index = {k.key_id: k for k in trusted_keys}

    verified_algs: list[str] = []
    verified_ids: list[str] = []
    trust_roots: list[str] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise DualSignatureError("Every signature entry must be an object.")
        key = _verify_one_entry(entry, data, key_index)
        if key.algorithm in verified_algs:
            raise DualSignatureError(f"Duplicate signature for algorithm {key.algorithm!r} in one envelope.")
        verified_algs.append(key.algorithm)
        verified_ids.append(key.key_id)
        if key.trust_root not in trust_roots:
            trust_roots.append(key.trust_root)

    missing = [alg for alg in required_algorithms if alg not in verified_algs]
    if missing:
        raise DualSignatureError(f"Missing required signature algorithm(s): {', '.join(missing)}.")
    return DualVerdict(
        verified=True,
        form=form,
        verified_algorithms=tuple(verified_algs),
        verified_key_ids=tuple(verified_ids),
        trust_roots=tuple(trust_roots),
    )
