"""EXP-020 (IDEA-032): Real Ed25519 + ML-DSA-65 (FIPS 204) dual-signature envelope tests."""
from __future__ import annotations

import base64

import pytest

from services.module_host.dual_signature import (
    ALG_ED25519,
    ALG_ML_DSA_65,
    FORM_V1,
    FORM_V2,
    AgilePublicKey,
    DualSignatureError,
    canonical_payload_bytes,
    generate_keypair,
    sign_dual_envelope,
    verify_dual_envelope,
)


def test_real_ed25519_and_ml_dsa_65_dual_signature_roundtrip_and_tamper_resistance():
    payload = {"form": FORM_V2, "id": "automatos.war-room", "version": "0.3.0", "digest": "a" * 64}
    ed_priv, ed_pub = generate_keypair(ALG_ED25519, trust_root="automatos")
    pq_priv, pq_pub = generate_keypair(ALG_ML_DSA_65, trust_root="automatos")

    envelope = sign_dual_envelope(payload, [(ed_priv, ed_pub), (pq_priv, pq_pub)])
    assert envelope["form"] == FORM_V2 and len(envelope["signatures"]) == 2
    assert len(base64.b64decode(envelope["signatures"][0]["signature"])) == 64
    assert len(base64.b64decode(envelope["signatures"][1]["signature"])) == 3309

    verdict = verify_dual_envelope(payload, envelope, [ed_pub, pq_pub])
    assert verdict.verified and verdict.verified_algorithms == (ALG_ED25519, ALG_ML_DSA_65)
    assert verdict.trust_roots == ("automatos",)

    # Tampered payload fails closed
    with pytest.raises(DualSignatureError):
        verify_dual_envelope({**payload, "version": "0.3.1"}, envelope, [ed_pub, pq_pub])

    # Tampered ML-DSA-65 signature fails closed even when Ed25519 is valid
    bad_pq = {
        "form": FORM_V2,
        "signatures": [
            envelope["signatures"][0],
            {**envelope["signatures"][1], "signature": base64.b64encode(b"\x00" * 3309).decode("ascii")},
        ],
    }
    with pytest.raises(DualSignatureError):
        verify_dual_envelope(payload, bad_pq, [ed_pub, pq_pub])

    # Revoked PQC key fails closed
    revoked_pq = AgilePublicKey(pq_pub.key_id, pq_pub.algorithm, pq_pub.spki_der, pq_pub.trust_root, revoked=True)
    with pytest.raises(DualSignatureError, match="unknown or revoked"):
        verify_dual_envelope(payload, envelope, [ed_pub, revoked_pq])


def test_v1_compat_org_trust_root_and_missing_algorithm_refusal():
    payload = {"form": FORM_V1, "id": "acme.vendor-review", "version": "0.1.0", "digest": "b" * 64}
    ed_priv, ed_pub = generate_keypair(ALG_ED25519, trust_root="org:acme")
    v1_sig = base64.b64encode(ed_priv.sign(canonical_payload_bytes(payload))).decode("ascii")
    v1_env = {"form": FORM_V1, "algorithm": ALG_ED25519, "keyId": ed_pub.key_id, "signature": v1_sig}

    # Accepted when policy only requires Ed25519 (Stage A transition)
    ok = verify_dual_envelope(payload, v1_env, [ed_pub], required_algorithms=(ALG_ED25519,))
    assert ok.verified and ok.form == FORM_V1 and ok.trust_roots == ("org:acme",)

    # Refused when policy requires both Ed25519 + ML-DSA-65 (Stage C enforcement)
    with pytest.raises(DualSignatureError, match="Missing required signature algorithm"):
        verify_dual_envelope(payload, v1_env, [ed_pub], required_algorithms=(ALG_ED25519, ALG_ML_DSA_65))

    # Unknown algorithm fails closed
    with pytest.raises(DualSignatureError, match="Unsupported or unknown"):
        verify_dual_envelope(payload, {**v1_env, "algorithm": "rsa-sha1"}, [ed_pub], required_algorithms=("rsa-sha1",))
