"""PRD-321 Wave 3A (US-301): Cryptographic build provenance verification and GitHub attestations tests."""

from __future__ import annotations

import asyncio
import base64
import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from core.models.pdlc_apps import (
    PROVENANCE_MODE_BOTH,
    PROVENANCE_MODE_COSIGN_KEY,
    PROVENANCE_MODE_GITHUB_ATTESTATIONS,
    PdlcApp,
)
from core.models.workspaces import Workspace
from services.native_github import GitHubAppError, NativeGitHubExecutor
from services.pdlc import build_provenance as bp_mod
from services.pdlc.build_provenance import (
    GITHUB_OIDC_ISSUER,
    OID_FULCIO_BUILD_SIGNER_URI,
    OID_FULCIO_ISSUER_V1,
    OID_FULCIO_ISSUER_V2,
    OID_FULCIO_SOURCE_REPO_URI,
    ProvenanceVerificationError,
    dsse_pae,
    normalize_cosign_public_key_pem,
    validate_cosign_public_key_pem,
    validate_digest,
    verify_app_build_provenance,
    verify_dsse_with_public_key,
    verify_in_toto_provenance,
    verify_sigstore_bundle,
)
from services.pdlc.fulcio_roots import DEFAULT_FULCIO_INTERMEDIATE_PEMS, DEFAULT_FULCIO_ROOT_PEMS
from services.workflow_engine.checks import CATALOGUE
from services.workflow_engine.checks.base import Call

COMMIT_SHA = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
OTHER_SHA = "f" * 40
DIGEST_HEX = "0123456789abcdef" * 4
DIGEST = f"sha256:{DIGEST_HEX}"
OTHER_DIGEST = "sha256:" + ("9" * 64)
REPO = "acme/billing"
WORKFLOW_PATH = ".github/workflows/release.yml"
WORKFLOW_URI = f"https://github.com/{REPO}/{WORKFLOW_PATH}@refs/heads/main"


def _der_utf8(value: str) -> bytes:
    raw = value.encode("utf-8")
    if len(raw) < 128:
        return bytes([0x0C, len(raw)]) + raw
    len_bytes = len(raw).to_bytes((len(raw).bit_length() + 7) // 8, "big")
    return bytes([0x0C, 0x80 | len(len_bytes)]) + len_bytes + raw


def _make_slsa_v1_payload(
    *,
    digest_hex: str = DIGEST_HEX,
    repo: str = REPO,
    commit: str = COMMIT_SHA,
    workflow_path: str = WORKFLOW_PATH,
    workflow_ref: str = "refs/heads/main",
) -> bytes:
    stmt = {
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [{"name": f"ghcr.io/{repo}", "digest": {"sha256": digest_hex}}],
        "predicateType": "https://slsa.dev/provenance/v1",
        "predicate": {
            "buildDefinition": {
                "buildType": "https://actions.github.io/buildtypes/workflow/v1",
                "externalParameters": {
                    "workflow": {
                        "repository": f"https://github.com/{repo}",
                        "path": workflow_path,
                        "ref": workflow_ref,
                    }
                },
                "resolvedDependencies": [
                    {
                        "uri": f"git+https://github.com/{repo}@{workflow_ref}",
                        "digest": {"gitCommit": commit},
                    }
                ],
            }
        },
    }
    return json.dumps(stmt).encode("utf-8")


def _sign_dsse(
    payload: bytes,
    private_key: Any,
    *,
    payload_type: str = "application/vnd.in-toto+json",
    rsa_pss: bool = False,
) -> Dict[str, Any]:
    pae = dsse_pae(payload_type, payload)
    if isinstance(private_key, ec.EllipticCurvePrivateKey):
        alg = hashes.SHA384() if isinstance(private_key.curve, ec.SECP384R1) else hashes.SHA256()
        sig = private_key.sign(pae, ec.ECDSA(alg))
    elif isinstance(private_key, ed25519.Ed25519PrivateKey):
        sig = private_key.sign(pae)
    elif isinstance(private_key, rsa.RSAPrivateKey):
        pad = (
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH)
            if rsa_pss
            else padding.PKCS1v15()
        )
        sig = private_key.sign(pae, pad, hashes.SHA256())
    else:
        raise TypeError("Unsupported test key")
    return {
        "payloadType": payload_type,
        "payload": base64.b64encode(payload).decode("ascii"),
        "signatures": [{"sig": base64.b64encode(sig).decode("ascii")}],
    }


def _build_test_pki(
    *,
    issuer_url: str = GITHUB_OIDC_ISSUER,
    source_repo_uri: Optional[str] = f"https://github.com/{REPO}",
    signer_uri: Optional[str] = WORKFLOW_URI,
    san_uri: str = WORKFLOW_URI,
    use_v1_issuer: bool = False,
    also_add_v1_issuer: Optional[str] = None,
    raw_v2_issuer_bytes: Optional[bytes] = None,
    self_signed_leaf: bool = False,
    leaf_is_ca: bool = False,
    leaf_lifetime: timedelta = timedelta(minutes=10),
    include_code_signing_eku: bool = True,
    leaf_digital_signature: bool = True,
    ca_key_cert_sign: bool = True,
    root_path_length: Optional[int] = 2,
    inter_path_length: Optional[int] = 0,
    extra_critical_oid: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Tuple[bytes, bytes, x509.Certificate, ec.EllipticCurvePrivateKey]:
    t0 = now or datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)
    ca_ku = x509.KeyUsage(
        digital_signature=False, content_commitment=False, key_encipherment=False,
        data_encipherment=False, key_agreement=False, key_cert_sign=ca_key_cert_sign,
        crl_sign=True, encipher_only=False, decipher_only=False,
    )
    root_key = ec.generate_private_key(ec.SECP256R1())
    root_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test-fulcio-root")])
    root_cert = (
        x509.CertificateBuilder()
        .subject_name(root_name)
        .issuer_name(root_name)
        .public_key(root_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(t0 - timedelta(days=365))
        .not_valid_after(t0 + timedelta(days=3650))
        .add_extension(x509.BasicConstraints(ca=True, path_length=root_path_length), critical=True)
        .add_extension(ca_ku, critical=True)
        .sign(root_key, hashes.SHA256())
    )

    inter_key = ec.generate_private_key(ec.SECP256R1())
    inter_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test-fulcio-intermediate")])
    inter_cert = (
        x509.CertificateBuilder()
        .subject_name(inter_name)
        .issuer_name(root_name)
        .public_key(inter_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(t0 - timedelta(days=30))
        .not_valid_after(t0 + timedelta(days=365))
        .add_extension(x509.BasicConstraints(ca=True, path_length=inter_path_length), critical=True)
        .add_extension(ca_ku, critical=True)
        .sign(root_key, hashes.SHA256())
    )

    leaf_key = ec.generate_private_key(ec.SECP256R1())
    leaf_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "github-actions-leaf")])
    leaf_ku = x509.KeyUsage(
        digital_signature=leaf_digital_signature, content_commitment=False, key_encipherment=False,
        data_encipherment=False, key_agreement=False, key_cert_sign=False,
        crl_sign=False, encipher_only=False, decipher_only=False,
    )
    builder = (
        x509.CertificateBuilder()
        .subject_name(leaf_name)
        .issuer_name(leaf_name if self_signed_leaf else inter_name)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(t0)
        .not_valid_after(t0 + leaf_lifetime)
        .add_extension(x509.BasicConstraints(ca=leaf_is_ca, path_length=None), critical=True)
        .add_extension(leaf_ku, critical=True)
        .add_extension(x509.SubjectAlternativeName([x509.UniformResourceIdentifier(san_uri)]), critical=False)
    )
    if include_code_signing_eku:
        builder = builder.add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CODE_SIGNING]), critical=False,
        )
    if extra_critical_oid:
        builder = builder.add_extension(
            x509.UnrecognizedExtension(x509.ObjectIdentifier(extra_critical_oid), b"\x05\x00"), critical=True,
        )
    if use_v1_issuer:
        builder = builder.add_extension(
            x509.UnrecognizedExtension(OID_FULCIO_ISSUER_V1, issuer_url.encode("utf-8")), critical=False,
        )
    else:
        val = raw_v2_issuer_bytes if raw_v2_issuer_bytes is not None else _der_utf8(issuer_url)
        builder = builder.add_extension(
            x509.UnrecognizedExtension(OID_FULCIO_ISSUER_V2, val), critical=False,
        )
        if also_add_v1_issuer is not None:
            builder = builder.add_extension(
                x509.UnrecognizedExtension(OID_FULCIO_ISSUER_V1, also_add_v1_issuer.encode("utf-8")), critical=False,
            )
    if source_repo_uri is not None:
        builder = builder.add_extension(
            x509.UnrecognizedExtension(OID_FULCIO_SOURCE_REPO_URI, _der_utf8(source_repo_uri)), critical=False,
        )
    if signer_uri:
        builder = builder.add_extension(
            x509.UnrecognizedExtension(OID_FULCIO_BUILD_SIGNER_URI, _der_utf8(signer_uri)), critical=False,
        )
    leaf_cert = builder.sign(leaf_key if self_signed_leaf else inter_key, hashes.SHA256())
    return (
        root_cert.public_bytes(serialization.Encoding.PEM),
        inter_cert.public_bytes(serialization.Encoding.PEM),
        leaf_cert,
        leaf_key,
    )


def _make_sigstore_bundle(
    payload: bytes,
    leaf_cert: x509.Certificate,
    leaf_key: Any,
    *,
    integrated_time: Optional[int] = None,
    chain_certs: Optional[List[x509.Certificate]] = None,
) -> Dict[str, Any]:
    env = _sign_dsse(payload, leaf_key)
    material: Dict[str, Any] = {}
    if chain_certs is not None:
        material["x509CertificateChain"] = {
            "certificates": [
                {"rawBytes": base64.b64encode(c.public_bytes(serialization.Encoding.DER)).decode("ascii")}
                for c in chain_certs
            ]
        }
    else:
        material["certificate"] = {
            "rawBytes": base64.b64encode(leaf_cert.public_bytes(serialization.Encoding.DER)).decode("ascii")
        }
    if integrated_time is not None:
        material["tlogEntries"] = [{"integratedTime": str(integrated_time)}]
    return {"verificationMaterial": material, "dsseEnvelope": env}


# ---------------------------------------------------------------------------
# 1. Digest, PAE, Cosign PEM validation, and DSSE signature tests
# ---------------------------------------------------------------------------


def test_dsse_pae_and_digest_validation():
    assert dsse_pae("text/plain", b"hello") == b"DSSEv1 10 text/plain 5 hello"
    assert validate_digest("SHA256:" + DIGEST_HEX.upper()) == DIGEST
    for bad in ("", "sha256:short", "md5:" + DIGEST_HEX, "sha256:" + "z" * 64, "../sha256:" + DIGEST_HEX, 123):
        with pytest.raises(ProvenanceVerificationError):
            validate_digest(bad)


def test_cosign_public_key_validation_accepts_public_and_rejects_private_keys():
    for priv in (
        ec.generate_private_key(ec.SECP256R1()),
        ed25519.Ed25519PrivateKey.generate(),
        rsa.generate_private_key(public_exponent=65537, key_size=2048),
    ):
        pub_pem = priv.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo,
        ).decode("utf-8")
        priv_pem = priv.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
        ).decode("utf-8")
        assert validate_cosign_public_key_pem(pub_pem) is not None
        assert normalize_cosign_public_key_pem(pub_pem) == pub_pem.strip()
        with pytest.raises(ProvenanceVerificationError, match="Private keys are forbidden"):
            validate_cosign_public_key_pem(priv_pem)
    with pytest.raises(ProvenanceVerificationError):
        validate_cosign_public_key_pem("not a pem key")
    assert normalize_cosign_public_key_pem("   ") is None


@pytest.mark.parametrize(
    "key_factory, rsa_pss",
    [
        (lambda: ec.generate_private_key(ec.SECP256R1()), False),
        (lambda: ec.generate_private_key(ec.SECP384R1()), False),
        (ed25519.Ed25519PrivateKey.generate, False),
        (lambda: rsa.generate_private_key(public_exponent=65537, key_size=2048), False),
        (lambda: rsa.generate_private_key(public_exponent=65537, key_size=2048), True),
    ],
)
def test_verify_dsse_with_public_key_valid_and_tampered(key_factory, rsa_pss):
    priv = key_factory()
    payload = _make_slsa_v1_payload()
    env = _sign_dsse(payload, priv, rsa_pss=rsa_pss)
    assert verify_dsse_with_public_key(env, priv.public_key()) == payload

    # Tampered payload fails closed
    tampered = dict(env, payload=base64.b64encode(payload + b" ").decode("ascii"))
    with pytest.raises(ProvenanceVerificationError, match="signature verification failed"):
        verify_dsse_with_public_key(tampered, priv.public_key())

    # Wrong key fails closed
    other = ec.generate_private_key(ec.SECP256R1()).public_key()
    with pytest.raises(ProvenanceVerificationError, match="signature verification failed"):
        verify_dsse_with_public_key(env, other)

    # Empty signatures fails closed
    with pytest.raises(ProvenanceVerificationError, match="no signatures"):
        verify_dsse_with_public_key({**env, "signatures": []}, priv.public_key())


# ---------------------------------------------------------------------------
# 2. Sigstore Fulcio X.509 chain, OIDC extensions, and in-toto SLSA checks
# ---------------------------------------------------------------------------


def test_sigstore_bundle_valid_chain_and_default_bundled_fulcio_roots():
    # Default bundled Fulcio public-good root + intermediate parse cleanly
    assert len(DEFAULT_FULCIO_ROOT_PEMS) >= 1
    assert len(DEFAULT_FULCIO_INTERMEDIATE_PEMS) >= 1
    root = x509.load_pem_x509_certificate(DEFAULT_FULCIO_ROOT_PEMS[0])
    inter = x509.load_pem_x509_certificate(DEFAULT_FULCIO_INTERMEDIATE_PEMS[0])
    inter.verify_directly_issued_by(root)

    t0 = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)
    root_pem, inter_pem, leaf_cert, leaf_key = _build_test_pki(now=t0)
    payload = _make_slsa_v1_payload()
    bundle = _make_sigstore_bundle(
        payload, leaf_cert, leaf_key, integrated_time=int((t0 + timedelta(minutes=2)).timestamp()),
    )

    out_payload, info = verify_sigstore_bundle(
        bundle,
        expected_repo=REPO,
        expected_workflow_ref=WORKFLOW_PATH,
        trusted_root_pems=[root_pem],
        intermediate_pems=[inter_pem],
    )
    assert out_payload == payload
    assert info["issuer"] == GITHUB_OIDC_ISSUER
    assert info["timestamp_source"] == "tlog_integrated_time"

    # Bundled real Fulcio roots reject our test CA chain
    with pytest.raises(ProvenanceVerificationError, match="trusted Fulcio root"):
        verify_sigstore_bundle(bundle, expected_repo=REPO)

    # V1 issuer OID + SAN-only repo match also works when chain is trusted
    root_v1, inter_v1, leaf_v1, key_v1 = _build_test_pki(
        source_repo_uri=None, use_v1_issuer=True, now=t0,
    )
    inter_cert_v1 = x509.load_pem_x509_certificate(inter_v1)
    bundle_v1 = _make_sigstore_bundle(payload, leaf_v1, key_v1, chain_certs=[leaf_v1, inter_cert_v1])
    out_v1, info_v1 = verify_sigstore_bundle(
        bundle_v1, expected_repo=REPO, trusted_root_pems=[root_v1],
    )
    assert out_v1 == payload and info_v1["timestamp_source"] == "cert_not_before"


def test_sigstore_bundle_rejects_untrusted_self_signed_wrong_identity_and_bad_timestamp():
    t0 = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)
    payload = _make_slsa_v1_payload()

    # Self-signed leaf rejected
    root_pem, inter_pem, ss_leaf, ss_key = _build_test_pki(self_signed_leaf=True, now=t0)
    ss_bundle = _make_sigstore_bundle(payload, ss_leaf, ss_key)
    with pytest.raises(ProvenanceVerificationError, match="non-CA leaf"):
        verify_sigstore_bundle(ss_bundle, expected_repo=REPO, trusted_root_pems=[root_pem], intermediate_pems=[inter_pem])

    # CA-flagged leaf rejected
    root_pem, inter_pem, ca_leaf, ca_key = _build_test_pki(leaf_is_ca=True, now=t0)
    with pytest.raises(ProvenanceVerificationError, match="non-CA leaf"):
        verify_sigstore_bundle(
            _make_sigstore_bundle(payload, ca_leaf, ca_key),
            expected_repo=REPO, trusted_root_pems=[root_pem], intermediate_pems=[inter_pem],
        )

    # Wrong OIDC issuer rejected
    root_pem, inter_pem, bad_iss, key_iss = _build_test_pki(issuer_url="https://evil.oidc.example", now=t0)
    with pytest.raises(ProvenanceVerificationError, match="Untrusted OIDC issuer"):
        verify_sigstore_bundle(
            _make_sigstore_bundle(payload, bad_iss, key_iss),
            expected_repo=REPO, trusted_root_pems=[root_pem], intermediate_pems=[inter_pem],
        )

    # Wrong repository rejected
    root_pem, inter_pem, bad_repo, key_repo = _build_test_pki(
        source_repo_uri="https://github.com/evil/repo", now=t0,
    )
    with pytest.raises(ProvenanceVerificationError, match="source repository"):
        verify_sigstore_bundle(
            _make_sigstore_bundle(payload, bad_repo, key_repo),
            expected_repo=REPO, trusted_root_pems=[root_pem], intermediate_pems=[inter_pem],
        )

    # Wrong workflow ref rejected
    root_pem, inter_pem, leaf_ok, key_ok = _build_test_pki(now=t0)
    ok_bundle = _make_sigstore_bundle(payload, leaf_ok, key_ok)
    with pytest.raises(ProvenanceVerificationError, match="trusted workflow"):
        verify_sigstore_bundle(
            ok_bundle,
            expected_repo=REPO,
            expected_workflow_ref=".github/workflows/other.yml",
            trusted_root_pems=[root_pem],
            intermediate_pems=[inter_pem],
        )

    # Out-of-window tlog integratedTime rejected
    expired_bundle = _make_sigstore_bundle(
        payload, leaf_ok, key_ok, integrated_time=int((t0 + timedelta(hours=2)).timestamp()),
    )
    with pytest.raises(ProvenanceVerificationError, match="outside its validity period"):
        verify_sigstore_bundle(
            expired_bundle, expected_repo=REPO, trusted_root_pems=[root_pem], intermediate_pems=[inter_pem],
        )


def test_in_toto_provenance_slsa_v1_v02_and_mismatches():
    payload_v1 = _make_slsa_v1_payload()
    ok = verify_in_toto_provenance(
        payload_v1,
        expected_digest=DIGEST,
        expected_repo=REPO,
        expected_commit=COMMIT_SHA,
        expected_workflow_ref=WORKFLOW_PATH,
    )
    assert ok["commit"] == COMMIT_SHA and ok["digest"] == DIGEST

    # SLSA v0.2 materials
    v02 = json.dumps({
        "_type": "https://in-toto.io/Statement/v0.1",
        "subject": [{"name": "app", "digest": {"sha256": DIGEST_HEX}}],
        "predicateType": "https://slsa.dev/provenance/v0.2",
        "predicate": {
            "invocation": {
                "configSource": {
                    "uri": f"git+https://github.com/{REPO}@refs/heads/main",
                    "entryPoint": WORKFLOW_PATH,
                }
            },
            "materials": [
                {"uri": f"git+https://github.com/{REPO}@refs/heads/main", "digest": {"sha1": COMMIT_SHA}}
            ],
        },
    }).encode("utf-8")
    ok_v02 = verify_in_toto_provenance(
        v02, expected_digest=DIGEST, expected_repo=REPO, expected_commit=COMMIT_SHA, expected_workflow_ref=WORKFLOW_PATH,
    )
    assert ok_v02["commit"] == COMMIT_SHA

    # Wrong digest / wrong commit / wrong repo / wrong workflow ref all fail closed
    with pytest.raises(ProvenanceVerificationError, match="subject digest"):
        verify_in_toto_provenance(payload_v1, expected_digest=OTHER_DIGEST, expected_repo=REPO, expected_commit=COMMIT_SHA)
    with pytest.raises(ProvenanceVerificationError, match="provenance source"):
        verify_in_toto_provenance(payload_v1, expected_digest=DIGEST, expected_repo=REPO, expected_commit=OTHER_SHA)
    with pytest.raises(ProvenanceVerificationError, match="workflow repository"):
        verify_in_toto_provenance(payload_v1, expected_digest=DIGEST, expected_repo="acme/other", expected_commit=COMMIT_SHA)
    with pytest.raises(ProvenanceVerificationError, match="trusted workflow"):
        verify_in_toto_provenance(
            payload_v1,
            expected_digest=DIGEST,
            expected_repo=REPO,
            expected_commit=COMMIT_SHA,
            expected_workflow_ref=".github/workflows/deploy.yml",
        )


# ---------------------------------------------------------------------------
# 3. End-to-end verify_app_build_provenance + app.verified-build + NativeGitHubExecutor
# ---------------------------------------------------------------------------


def _seed_provenance_app(
    db_session,
    *,
    mode: str,
    cosign_pub_pem: Optional[str] = None,
    trusted_workflow_ref: Optional[str] = WORKFLOW_PATH,
) -> Tuple[Workspace, PdlcApp]:
    ws = Workspace(id=uuid4(), name="Prov WS", slug=f"prov-{uuid4().hex[:8]}")
    db_session.add(ws)
    db_session.flush()
    app = PdlcApp(
        workspace_id=ws.id,
        name="Billing",
        repository=REPO,
        image_repository=f"ghcr.io/{REPO}",
        provenance_mode=mode,
        cosign_public_key_pem=cosign_pub_pem,
        trusted_workflow_ref=trusted_workflow_ref,
    )
    db_session.add(app)
    db_session.commit()
    db_session.refresh(app)
    return ws, app


def test_verify_app_build_provenance_modes_and_workflow_check(db_session, monkeypatch):
    monkeypatch.setattr(bp_mod, "SessionLocal", lambda: db_session)
    monkeypatch.setattr(db_session, "close", lambda: None)

    t0 = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)
    root_pem, inter_pem, leaf_cert, leaf_key = _build_test_pki(now=t0)
    cosign_priv = ed25519.Ed25519PrivateKey.generate()
    cosign_pub_pem = cosign_priv.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")
    payload = _make_slsa_v1_payload()
    sigstore_bundle = _make_sigstore_bundle(payload, leaf_cert, leaf_key)
    cosign_env = _sign_dsse(payload, cosign_priv)

    # Mode 1: github_attestations fetched via GITHUB_LIST_ARTIFACT_ATTESTATIONS
    ws1, app1 = _seed_provenance_app(db_session, mode=PROVENANCE_MODE_GITHUB_ATTESTATIONS)
    seen_actions: List[Tuple[str, Dict[str, Any]]] = []

    @asynccontextmanager
    async def fake_reading(_ws_id):
        async def ask(action: str, params: dict):
            seen_actions.append((action, dict(params)))
            return {"attestations": [{"bundle": sigstore_bundle}]}

        yield ask

    monkeypatch.setattr(bp_mod.github, "reading", fake_reading)
    res1 = asyncio.run(
        verify_app_build_provenance(
            ws1.id,
            app_ref=str(app1.id),
            commit=COMMIT_SHA,
            digest=DIGEST,
            trusted_root_pems=[root_pem],
            intermediate_pems=[inter_pem],
        )
    )
    assert res1["verified"] is True
    assert res1["image_ref"] == f"ghcr.io/{REPO}@{DIGEST}"
    assert seen_actions == [("GITHUB_LIST_ARTIFACT_ATTESTATIONS", {"owner": "acme", "repo": "billing", "subject_digest": DIGEST})]

    # Mode 2: cosign_key via app.verified-build workflow check!
    ws2, app2 = _seed_provenance_app(db_session, mode=PROVENANCE_MODE_COSIGN_KEY, cosign_pub_pem=cosign_pub_pem)

    @asynccontextmanager
    async def fake_reading_cosign(_ws_id):
        async def ask(_action: str, _params: dict):
            return {"attestations": [{"bundle": cosign_env}]}

        yield ask

    monkeypatch.setattr(bp_mod.github, "reading", fake_reading_cosign)
    check = CATALOGUE["app.verified-build"]
    assert check.spec.changes is False and check.looks is True
    ok_call = Call(ws2.id, uuid4(), "verify-build", {"app": str(app2.id), "commit": COMMIT_SHA, "digest": DIGEST}, None)
    ok_ans = asyncio.run(check.do(ok_call))
    assert ok_ans["verified"] is True and ok_ans["mode"] == PROVENANCE_MODE_COSIGN_KEY

    bad_call = Call(ws2.id, uuid4(), "verify-build", {"app": str(app2.id), "commit": OTHER_SHA, "digest": DIGEST}, None)
    bad_ans = asyncio.run(check.do(bad_call))
    assert bad_ans["verified"] is False and "provenance source" in bad_ans["why"]

    # Mode 3: both requires BOTH Sigstore AND Cosign to verify
    ws3, app3 = _seed_provenance_app(db_session, mode=PROVENANCE_MODE_BOTH, cosign_pub_pem=cosign_pub_pem)
    both_ok = asyncio.run(
        verify_app_build_provenance(
            ws3.id,
            app_ref=str(app3.id),
            commit=COMMIT_SHA,
            digest=DIGEST,
            attestation_bundle={"sigstore_bundle": sigstore_bundle, "cosign_envelope": cosign_env},
            trusted_root_pems=[root_pem],
            intermediate_pems=[inter_pem],
        )
    )
    assert both_ok["verified"] is True

    # Missing Cosign signature fails closed in 'both' mode
    with pytest.raises(ProvenanceVerificationError):
        asyncio.run(
            verify_app_build_provenance(
                ws3.id,
                app_ref=str(app3.id),
                commit=COMMIT_SHA,
                digest=DIGEST,
                attestation_bundle=sigstore_bundle,
                trusted_root_pems=[root_pem],
                intermediate_pems=[inter_pem],
            )
        )


def test_native_github_executor_plans_artifact_attestations_and_validates_digest():
    exe = NativeGitHubExecutor(None, None, {})
    method, path, perms, body = exe._plan_action(
        "GITHUB_LIST_ARTIFACT_ATTESTATIONS",
        {"subject_digest": DIGEST},
        "acme",
        "billing",
    )
    assert method == "GET"
    assert path == f"/repos/acme/billing/attestations/{DIGEST}?per_page=100"
    assert perms == {"attestations": "read"}
    assert body is None

    for bad_digest in ("", "sha256:1234", "../pulls", "sha256:" + "g" * 64):
        with pytest.raises(GitHubAppError, match="subject_digest"):
            exe._plan_action(
                "GITHUB_LIST_ARTIFACT_ATTESTATIONS",
                {"subject_digest": bad_digest},
                "acme",
                "billing",
            )
