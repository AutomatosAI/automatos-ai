"""PRD-321 US-301: Cryptographic build provenance verification (Sigstore/Fulcio + Cosign DSSE + in-toto/SLSA).

Uses only Python stdlib + ``cryptography`` (zero external sigstore/cosign CLI dependencies).
Fails closed on any missing attestation, invalid signature, untrusted certificate chain,
wrong OIDC issuer, wrong repository, wrong commit SHA, wrong workflow ref, or wrong digest.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa

from core.database.database import SessionLocal
from core.models.pdlc_apps import (
    PROVENANCE_MODE_BOTH,
    PROVENANCE_MODE_COSIGN_KEY,
    PROVENANCE_MODE_GITHUB_ATTESTATIONS,
)
from services.pdlc.app_check import find_pdlc_app
from services.pdlc.fulcio_roots import (
    DEFAULT_FULCIO_INTERMEDIATE_PEMS,
    DEFAULT_FULCIO_ROOT_PEMS,
)
from services.sandbox.protocol import SandboxError, validate_commit_sha
from services.workflow_engine.checks import github
from services.workflow_engine.checks.base import CheckFailed

DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
MAX_PEM_BYTES = 16 * 1024
MAX_CHAIN_DEPTH = 5
GITHUB_OIDC_ISSUER = "https://token.actions.githubusercontent.com"

OID_FULCIO_ISSUER_V1 = x509.ObjectIdentifier("1.3.6.1.4.1.57264.1.1")
OID_FULCIO_ISSUER_V2 = x509.ObjectIdentifier("1.3.6.1.4.1.57264.1.8")
OID_FULCIO_BUILD_SIGNER_URI = x509.ObjectIdentifier("1.3.6.1.4.1.57264.1.9")
OID_FULCIO_SOURCE_REPO_URI = x509.ObjectIdentifier("1.3.6.1.4.1.57264.1.12")

IN_TOTO_STATEMENT_TYPES = frozenset({
    "https://in-toto.io/Statement/v1",
    "https://in-toto.io/Statement/v0.1",
})
_LIST_ATTESTATIONS_ACTION = "GITHUB_LIST_ARTIFACT_ATTESTATIONS"
_GITHUB_URI_PREFIX_RE = re.compile(r"^(?:git\+)?https://github\.com/([^/@#?]+/[^/@#?]+?)(?:\.git)?(?:[@/#?].*)?$", re.I)


class ProvenanceVerificationError(ValueError):
    """Raised whenever build provenance verification fails closed."""


@dataclass(frozen=True)
class _AppProvenanceConfig:
    app_id: UUID
    repository: str
    image_repository: Optional[str]
    provenance_mode: str
    cosign_public_key_pem: Optional[str]
    trusted_workflow_ref: Optional[str]


def validate_digest(raw: Any) -> str:
    """Validate and normalize an artifact digest strictly matching ``sha256:<64-lowercase-hex>``."""
    if not isinstance(raw, str):
        raise ProvenanceVerificationError("Artifact digest must be a sha256:<64-hex> string.")
    cleaned = raw.strip().lower()
    if not DIGEST_RE.match(cleaned):
        raise ProvenanceVerificationError(f"Invalid artifact digest '{cleaned[:80]}'; expected sha256:<64-hex>.")
    return cleaned


def validate_cosign_public_key_pem(pem: Any) -> Any:
    """Reject private key markers and parse a Cosign PEM public key (ECDSA, Ed25519, or RSA)."""
    if not isinstance(pem, str) or not pem.strip():
        raise ProvenanceVerificationError("Cosign public key PEM must be a non-empty string.")
    cleaned = pem.strip()
    if len(cleaned.encode("utf-8")) > MAX_PEM_BYTES:
        raise ProvenanceVerificationError("Cosign public key PEM exceeds maximum allowed size.")
    if "PRIVATE KEY" in cleaned.upper():
        raise ProvenanceVerificationError("Private keys are forbidden; supply a PEM-encoded public key only.")
    try:
        key = serialization.load_pem_public_key(cleaned.encode("utf-8"))
    except (ValueError, TypeError) as exc:
        raise ProvenanceVerificationError(f"Invalid PEM public key: {exc}") from None
    if not isinstance(key, (ec.EllipticCurvePublicKey, ed25519.Ed25519PublicKey, rsa.RSAPublicKey)):
        raise ProvenanceVerificationError("Unsupported Cosign public key type; expected ECDSA, Ed25519, or RSA.")
    return key


def normalize_cosign_public_key_pem(pem: Any) -> Optional[str]:
    """Validate optional PEM public key string and return trimmed PEM (or None if blank)."""
    if pem is None:
        return None
    if not isinstance(pem, str):
        raise ProvenanceVerificationError("cosign_public_key_pem must be a string.")
    cleaned = pem.strip()
    if not cleaned:
        return None
    validate_cosign_public_key_pem(cleaned)
    return cleaned


def dsse_pae(payload_type: str, payload: bytes) -> bytes:
    """Compute exact DSSE v1 Pre-Authentication Encoding (PAE)."""
    pt_bytes = payload_type.encode("utf-8")
    return (
        f"DSSEv1 {len(pt_bytes)} ".encode("ascii")
        + pt_bytes
        + f" {len(payload)} ".encode("ascii")
        + payload
    )


def _b64decode_strict(raw: Any, label: str) -> bytes:
    if not isinstance(raw, str) or not raw.strip():
        raise ProvenanceVerificationError(f"{label} must be a non-empty base64 string.")
    try:
        return base64.b64decode(raw.strip(), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ProvenanceVerificationError(f"Invalid base64 in {label}: {exc}") from None


def _ecdsa_hash_for_curve(curve: ec.EllipticCurve) -> hashes.HashAlgorithm:
    if isinstance(curve, ec.SECP384R1):
        return hashes.SHA384()
    if isinstance(curve, ec.SECP521R1):
        return hashes.SHA512()
    return hashes.SHA256()


def _verify_single_signature(public_key: Any, sig_bytes: bytes, message: bytes) -> bool:
    try:
        if isinstance(public_key, ec.EllipticCurvePublicKey):
            public_key.verify(sig_bytes, message, ec.ECDSA(_ecdsa_hash_for_curve(public_key.curve)))
            return True
        if isinstance(public_key, ed25519.Ed25519PublicKey):
            public_key.verify(sig_bytes, message)
            return True
        if isinstance(public_key, rsa.RSAPublicKey):
            return _verify_rsa_signature(public_key, sig_bytes, message)
    except (InvalidSignature, ValueError):
        return False
    return False


def _verify_rsa_signature(public_key: rsa.RSAPublicKey, sig_bytes: bytes, message: bytes) -> bool:
    for pad in (
        padding.PKCS1v15(),
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.AUTO),
    ):
        try:
            public_key.verify(sig_bytes, message, pad, hashes.SHA256())
            return True
        except InvalidSignature:
            continue
    return False


def verify_dsse_with_public_key(envelope: Mapping[str, Any], public_key: Any) -> bytes:
    """Verify at least one DSSE envelope signature over ``dsse_pae`` with ``public_key``."""
    if not isinstance(envelope, Mapping):
        raise ProvenanceVerificationError("DSSE envelope must be a JSON object.")
    payload_type = envelope.get("payloadType")
    if not isinstance(payload_type, str) or not payload_type.strip():
        raise ProvenanceVerificationError("DSSE envelope missing payloadType.")
    payload_bytes = _b64decode_strict(envelope.get("payload"), "DSSE payload")
    sigs = envelope.get("signatures")
    if not isinstance(sigs, list) or not sigs:
        raise ProvenanceVerificationError("DSSE envelope has no signatures.")

    pae = dsse_pae(payload_type, payload_bytes)
    for entry in sigs:
        if not isinstance(entry, Mapping):
            continue
        raw_sig = entry.get("sig")
        if not isinstance(raw_sig, str) or not raw_sig.strip():
            continue
        try:
            sig_bytes = _b64decode_strict(raw_sig, "DSSE signature")
        except ProvenanceVerificationError:
            continue
        if _verify_single_signature(public_key, sig_bytes, pae):
            return payload_bytes
    raise ProvenanceVerificationError("DSSE cryptographic signature verification failed.")


def _load_der_cert(raw_b64: Any, label: str) -> x509.Certificate:
    der = _b64decode_strict(raw_b64, label)
    try:
        return x509.load_der_x509_certificate(der)
    except ValueError as exc:
        raise ProvenanceVerificationError(f"Invalid DER X.509 certificate in {label}: {exc}") from None


def _extract_bundle_certs(material: Mapping[str, Any]) -> Tuple[x509.Certificate, List[x509.Certificate]]:
    cert_obj = material.get("certificate")
    if isinstance(cert_obj, Mapping) and cert_obj.get("rawBytes"):
        return _load_der_cert(cert_obj["rawBytes"], "verificationMaterial.certificate"), []
    chain_obj = material.get("x509CertificateChain")
    raw_list = chain_obj.get("certificates") if isinstance(chain_obj, Mapping) else None
    if isinstance(raw_list, list) and raw_list:
        certs = [
            _load_der_cert(item.get("rawBytes"), f"x509CertificateChain[{idx}]")
            for idx, item in enumerate(raw_list)
            if isinstance(item, Mapping) and item.get("rawBytes")
        ]
        if certs:
            return certs[0], certs[1:]
    raise ProvenanceVerificationError("Sigstore bundle missing X.509 signing certificate.")


def _extract_verification_time(material: Mapping[str, Any], leaf: x509.Certificate) -> Tuple[datetime, str]:
    """Use bundle tlog integratedTime when present, else leaf not_valid_before_utc (verified-chain only)."""
    entries = material.get("tlogEntries")
    if isinstance(entries, list):
        for entry in entries:
            raw_ts = entry.get("integratedTime") if isinstance(entry, Mapping) else None
            if raw_ts is None:
                continue
            try:
                ts_int = int(str(raw_ts).strip())
                return datetime.fromtimestamp(ts_int, tz=timezone.utc), "tlog_integrated_time"
            except (ValueError, OverflowError, OSError):
                raise ProvenanceVerificationError("Invalid tlogEntries.integratedTime timestamp.") from None
    # Fulcio leaf certs are short-lived (~10 min) and only trusted after full X.509 chain verification.
    return leaf.not_valid_before_utc, "cert_not_before"


def _is_ca_cert(cert: x509.Certificate) -> bool:
    try:
        bc = cert.extensions.get_extension_for_class(x509.BasicConstraints).value
        return bool(bc.ca)
    except x509.ExtensionNotFound:
        return False


def _within_validity(cert: x509.Certificate, at: datetime) -> bool:
    return cert.not_valid_before_utc <= at <= cert.not_valid_after_utc


def _verify_cert_chain(
    leaf: x509.Certificate,
    intermediates: Sequence[x509.Certificate],
    roots: Sequence[x509.Certificate],
    verify_time: datetime,
) -> x509.Certificate:
    """Verify ``leaf`` chains cryptographically to one of ``roots`` at ``verify_time``."""
    if not roots:
        raise ProvenanceVerificationError("No trusted Fulcio root CA certificates configured.")
    if _is_ca_cert(leaf) or leaf.issuer == leaf.subject:
        raise ProvenanceVerificationError("Signing certificate must be a non-CA leaf issued by a trusted CA.")
    if not _within_validity(leaf, verify_time):
        raise ProvenanceVerificationError("Signing certificate is outside its validity period at verification time.")

    current = leaf
    used_intermediates: set[bytes] = set()
    for _ in range(MAX_CHAIN_DEPTH):
        matched_root = _find_direct_issuer(current, roots, verify_time)
        if matched_root is not None:
            return matched_root
        matched_inter = _find_direct_issuer(current, intermediates, verify_time, exclude=used_intermediates)
        if matched_inter is None:
            break
        used_intermediates.add(matched_inter.fingerprint(hashes.SHA256()))
        current = matched_inter
    raise ProvenanceVerificationError("Signing certificate chain does not verify to a trusted Fulcio root CA.")


def _find_direct_issuer(
    cert: x509.Certificate,
    candidates: Sequence[x509.Certificate],
    verify_time: datetime,
    *,
    exclude: Optional[set[bytes]] = None,
) -> Optional[x509.Certificate]:
    for cand in candidates:
        if exclude is not None and cand.fingerprint(hashes.SHA256()) in exclude:
            continue
        if not _is_ca_cert(cand) or not _within_validity(cand, verify_time):
            continue
        try:
            cert.verify_directly_issued_by(cand)
            return cand
        except (ValueError, TypeError, InvalidSignature):
            continue
    return None


def _decode_fulcio_string(raw: bytes) -> str:
    """Decode Fulcio extension value (either DER UTF8String or raw UTF-8 bytes for v1 OID)."""
    if len(raw) >= 2 and raw[0] == 0x0C:
        length = raw[1]
        offset = 2
        if length & 0x80:
            num_len_bytes = length & 0x7F
            if len(raw) < 2 + num_len_bytes:
                return raw.decode("utf-8", errors="replace").strip()
            length = int.from_bytes(raw[2 : 2 + num_len_bytes], "big")
            offset = 2 + num_len_bytes
        if len(raw) == offset + length:
            return raw[offset : offset + length].decode("utf-8", errors="strict").strip()
    return raw.decode("utf-8", errors="strict").strip()


def _get_oid_text(cert: x509.Certificate, oid: x509.ObjectIdentifier) -> Optional[str]:
    try:
        ext = cert.extensions.get_extension_for_oid(oid).value
    except x509.ExtensionNotFound:
        return None
    raw = getattr(ext, "value", None)
    if not isinstance(raw, bytes):
        return None
    try:
        return _decode_fulcio_string(raw)
    except UnicodeDecodeError:
        return None


def _san_uris(cert: x509.Certificate) -> List[str]:
    try:
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        return [str(u).strip() for u in san.get_values_for_type(x509.UniformResourceIdentifier) if str(u).strip()]
    except x509.ExtensionNotFound:
        return []


def _matches_workflow_ref(candidate_uri: str, expected_repo: str, expected_workflow_ref: str) -> bool:
    """Strict workflow ref match supporting full GitHub URI or repo-relative workflow path[@ref]."""
    exp = expected_workflow_ref.strip()
    cand = candidate_uri.strip()
    if not exp or not cand:
        return False
    if exp.lower().startswith("https://"):
        expected_full = exp
    else:
        rel = exp.lstrip("/")
        expected_full = f"https://github.com/{expected_repo}/{rel}"
    if "@" in expected_full:
        return cand.lower() == expected_full.lower()
    cand_base = cand.split("@", 1)[0]
    return cand_base.lower() == expected_full.lower()


def _check_fulcio_identity(
    leaf: x509.Certificate,
    *,
    expected_repo: str,
    expected_workflow_ref: Optional[str],
) -> Dict[str, Any]:
    issuer = _get_oid_text(leaf, OID_FULCIO_ISSUER_V2) or _get_oid_text(leaf, OID_FULCIO_ISSUER_V1)
    if issuer != GITHUB_OIDC_ISSUER:
        raise ProvenanceVerificationError(
            f"Untrusted OIDC issuer {issuer!r}; expected {GITHUB_OIDC_ISSUER!r}."
        )
    source_repo_uri = _get_oid_text(leaf, OID_FULCIO_SOURCE_REPO_URI)
    san_uris = _san_uris(leaf)
    expected_repo_uri = f"https://github.com/{expected_repo}"
    if source_repo_uri is not None:
        if source_repo_uri.lower() != expected_repo_uri.lower():
            raise ProvenanceVerificationError(
                f"Certificate source repository {source_repo_uri!r} does not match '{expected_repo}'."
            )
    else:
        prefix = f"{expected_repo_uri}/".lower()
        if not any(uri.lower().startswith(prefix) for uri in san_uris):
            raise ProvenanceVerificationError(
                f"Certificate SAN URI does not match repository '{expected_repo}'."
            )

    signer_uri = _get_oid_text(leaf, OID_FULCIO_BUILD_SIGNER_URI) or (san_uris[0] if san_uris else "")
    if expected_workflow_ref:
        candidates = [u for u in (signer_uri, *san_uris) if u]
        if not any(_matches_workflow_ref(c, expected_repo, expected_workflow_ref) for c in candidates):
            raise ProvenanceVerificationError(
                f"Certificate workflow signer {signer_uri!r} does not match trusted workflow '{expected_workflow_ref}'."
            )
    return {
        "issuer": issuer,
        "source_repo_uri": source_repo_uri or expected_repo_uri,
        "signer_uri": signer_uri,
        "san_uris": san_uris,
    }


def _load_pem_certs(pems: Sequence[bytes], label: str) -> List[x509.Certificate]:
    certs: List[x509.Certificate] = []
    for raw in pems:
        try:
            certs.append(x509.load_pem_x509_certificate(raw))
        except ValueError as exc:
            raise ProvenanceVerificationError(f"Invalid PEM certificate in {label}: {exc}") from None
    return certs


def verify_sigstore_bundle(
    bundle: Mapping[str, Any],
    *,
    expected_repo: str,
    expected_workflow_ref: Optional[str] = None,
    trusted_root_pems: Optional[Sequence[bytes]] = None,
    intermediate_pems: Optional[Sequence[bytes]] = None,
) -> Tuple[bytes, Dict[str, Any]]:
    """Cryptographically verify a Sigstore bundle (Fulcio X.509 chain + OIDC identity + DSSE signature)."""
    if not isinstance(bundle, Mapping):
        raise ProvenanceVerificationError("Sigstore bundle must be a JSON object.")
    material = bundle.get("verificationMaterial")
    envelope = bundle.get("dsseEnvelope")
    if not isinstance(material, Mapping) or not isinstance(envelope, Mapping):
        raise ProvenanceVerificationError("Sigstore bundle missing verificationMaterial or dsseEnvelope.")

    leaf, bundled_inters = _extract_bundle_certs(material)
    verify_time, ts_source = _extract_verification_time(material, leaf)
    use_default_roots = trusted_root_pems is None
    root_pems = DEFAULT_FULCIO_ROOT_PEMS if use_default_roots else trusted_root_pems
    inter_pems = (
        DEFAULT_FULCIO_INTERMEDIATE_PEMS
        if (intermediate_pems is None and use_default_roots)
        else (intermediate_pems or ())
    )
    roots = _load_pem_certs(root_pems, "trusted_root_pems")
    intermediates = [*bundled_inters, *_load_pem_certs(inter_pems, "intermediate_pems")]

    matched_root = _verify_cert_chain(leaf, intermediates, roots, verify_time)
    identity = _check_fulcio_identity(
        leaf, expected_repo=expected_repo, expected_workflow_ref=expected_workflow_ref,
    )
    payload_bytes = verify_dsse_with_public_key(envelope, leaf.public_key())
    return payload_bytes, {
        **identity,
        "timestamp_source": ts_source,
        "verified_at": verify_time.isoformat(),
        "root_subject": matched_root.subject.rfc4514_string(),
    }


def _repo_slug_from_uri(uri: Any) -> Optional[str]:
    if not isinstance(uri, str):
        return None
    match = _GITHUB_URI_PREFIX_RE.match(uri.strip())
    return match.group(1).lower() if match else None


def _extract_source_dependencies(predicate: Mapping[str, Any]) -> List[Tuple[str, str]]:
    """Extract ``(repo_slug, commit_sha)`` pairs from SLSA v1.0 resolvedDependencies or SLSA v0.2 materials."""
    entries: List[Any] = []
    build_def = predicate.get("buildDefinition")
    if isinstance(build_def, Mapping) and isinstance(build_def.get("resolvedDependencies"), list):
        entries.extend(build_def["resolvedDependencies"])
    if isinstance(predicate.get("materials"), list):
        entries.extend(predicate["materials"])
    found: List[Tuple[str, str]] = []
    for item in entries:
        if not isinstance(item, Mapping):
            continue
        slug = _repo_slug_from_uri(item.get("uri"))
        dig = item.get("digest") if isinstance(item.get("digest"), Mapping) else {}
        commit = str(dig.get("gitCommit") or dig.get("sha1") or "").strip().lower()
        if slug and commit:
            found.append((slug, commit))
    return found


def _extract_predicate_workflow_uri(predicate: Mapping[str, Any]) -> Optional[str]:
    build_def = predicate.get("buildDefinition")
    ext = build_def.get("externalParameters") if isinstance(build_def, Mapping) else None
    wf = ext.get("workflow") if isinstance(ext, Mapping) else None
    if isinstance(wf, Mapping):
        repo_uri = str(wf.get("repository") or "").strip().rstrip("/")
        path = str(wf.get("path") or "").strip().lstrip("/")
        ref = str(wf.get("ref") or "").strip()
        if repo_uri and path:
            return f"{repo_uri}/{path}@{ref}" if ref else f"{repo_uri}/{path}"
    inv = predicate.get("invocation")
    cfg = inv.get("configSource") if isinstance(inv, Mapping) else None
    if isinstance(cfg, Mapping):
        uri = str(cfg.get("uri") or "").strip()
        ep = str(cfg.get("entryPoint") or "").strip().lstrip("/")
        slug = _repo_slug_from_uri(uri)
        if slug and ep:
            ref = uri.split("@", 1)[1] if "@" in uri else ""
            return f"https://github.com/{slug}/{ep}@{ref}" if ref else f"https://github.com/{slug}/{ep}"
    return None


def verify_in_toto_provenance(
    payload_bytes: bytes,
    *,
    expected_digest: str,
    expected_repo: str,
    expected_commit: str,
    expected_workflow_ref: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify in-toto SLSA statement binds exact artifact digest, GitHub repository, commit SHA, and optional workflow."""
    clean_digest = validate_digest(expected_digest)
    try:
        clean_commit = validate_commit_sha(expected_commit)
    except SandboxError as exc:
        raise ProvenanceVerificationError(str(exc)) from None
    expected_hex = clean_digest.split(":", 1)[1]

    try:
        stmt = json.loads(payload_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ProvenanceVerificationError(f"in-toto payload is not valid UTF-8 JSON: {exc}") from None
    if not isinstance(stmt, Mapping):
        raise ProvenanceVerificationError("in-toto statement must be a JSON object.")
    stmt_type = stmt.get("_type")
    if stmt_type not in IN_TOTO_STATEMENT_TYPES:
        raise ProvenanceVerificationError(f"Unsupported in-toto statement type {stmt_type!r}.")

    subjects = stmt.get("subject")
    if not isinstance(subjects, list) or not subjects:
        raise ProvenanceVerificationError("in-toto statement has no subjects.")
    matched_subject = _match_subject_digest(subjects, expected_hex)
    if matched_subject is None:
        raise ProvenanceVerificationError(f"in-toto statement subject digest does not match {clean_digest}.")

    predicate = stmt.get("predicate")
    if not isinstance(predicate, Mapping):
        raise ProvenanceVerificationError("in-toto statement missing predicate object.")
    deps = _extract_source_dependencies(predicate)
    target_slug = expected_repo.strip().lower()
    if not any(slug == target_slug and sha == clean_commit.lower() for slug, sha in deps):
        raise ProvenanceVerificationError(
            f"in-toto provenance source does not match {expected_repo}@{clean_commit}."
        )

    wf_uri = _extract_predicate_workflow_uri(predicate)
    if expected_workflow_ref:
        if not wf_uri or not _matches_workflow_ref(wf_uri, expected_repo, expected_workflow_ref):
            raise ProvenanceVerificationError(
                f"in-toto provenance workflow {wf_uri!r} does not match trusted workflow '{expected_workflow_ref}'."
            )

    return {
        "statement_type": stmt_type,
        "predicate_type": str(stmt.get("predicateType") or ""),
        "subject_name": str(matched_subject.get("name") or ""),
        "digest": clean_digest,
        "repository": expected_repo,
        "commit": clean_commit,
        "workflow_ref": wf_uri or "",
    }


def _match_subject_digest(subjects: Sequence[Any], expected_hex: str) -> Optional[Mapping[str, Any]]:
    for subj in subjects:
        if not isinstance(subj, Mapping):
            continue
        dig = subj.get("digest")
        if isinstance(dig, Mapping) and str(dig.get("sha256") or "").strip().lower() == expected_hex:
            return subj
    return None


def _load_app_provenance_config_sync(workspace_id: UUID, app_ref: str) -> Optional[_AppProvenanceConfig]:
    db = SessionLocal()
    try:
        app = find_pdlc_app(db, workspace_id, app_ref)
        if app is None:
            return None
        return _AppProvenanceConfig(
            app_id=app.id,
            repository=str(app.repository),
            image_repository=app.image_repository,
            provenance_mode=str(app.provenance_mode or PROVENANCE_MODE_GITHUB_ATTESTATIONS),
            cosign_public_key_pem=app.cosign_public_key_pem,
            trusted_workflow_ref=app.trusted_workflow_ref,
        )
    finally:
        db.close()


async def _fetch_github_attestations(
    workspace_id: UUID, repository: str, digest: str,
) -> List[Mapping[str, Any]]:
    owner, repo_name = repository.split("/", 1)
    try:
        async with github.reading(workspace_id) as ask:
            resp = await ask(
                _LIST_ATTESTATIONS_ACTION,
                {"owner": owner, "repo": repo_name, "subject_digest": digest},
            )
    except CheckFailed as exc:
        raise ProvenanceVerificationError(f"Could not fetch GitHub attestations: {exc}") from None
    raw_items = resp.get("attestations") if isinstance(resp, Mapping) else None
    if not isinstance(raw_items, list) or not raw_items:
        raise ProvenanceVerificationError(f"No GitHub artifact attestations found for {digest}.")
    bundles: List[Mapping[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        b = item.get("bundle") if isinstance(item.get("bundle"), Mapping) else item
        if isinstance(b, Mapping):
            bundles.append(b)
    if not bundles:
        raise ProvenanceVerificationError(f"GitHub attestations response for {digest} contained no bundles.")
    return bundles


def _extract_candidate_bundles(raw_bundle: Mapping[str, Any]) -> Tuple[List[Mapping[str, Any]], List[Mapping[str, Any]]]:
    """Return ``(sigstore_bundles, dsse_envelopes)`` from a bundle, DSSE envelope, or attestations response."""
    sigstore_list: List[Mapping[str, Any]] = []
    dsse_list: List[Mapping[str, Any]] = []

    def _collect(item: Any) -> None:
        if not isinstance(item, Mapping):
            return
        if isinstance(item.get("attestations"), list):
            for entry in item["attestations"]:
                _collect(entry.get("bundle") if isinstance(entry, Mapping) and "bundle" in entry else entry)
            return
        if isinstance(item.get("sigstore_bundle"), Mapping):
            _collect(item["sigstore_bundle"])
        if isinstance(item.get("cosign_envelope"), Mapping):
            _collect(item["cosign_envelope"])
        if isinstance(item.get("verificationMaterial"), Mapping) and isinstance(item.get("dsseEnvelope"), Mapping):
            sigstore_list.append(item)
            dsse_list.append(item["dsseEnvelope"])
        elif "payloadType" in item and "payload" in item and "signatures" in item:
            dsse_list.append(item)

    _collect(raw_bundle)
    return sigstore_list, dsse_list


def _verify_any_sigstore(
    bundles: Sequence[Mapping[str, Any]],
    *,
    cfg: _AppProvenanceConfig,
    commit: str,
    digest: str,
    trusted_root_pems: Optional[Sequence[bytes]],
    intermediate_pems: Optional[Sequence[bytes]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    last_err: Optional[str] = None
    for bundle in bundles:
        try:
            payload, cert_info = verify_sigstore_bundle(
                bundle,
                expected_repo=cfg.repository,
                expected_workflow_ref=cfg.trusted_workflow_ref,
                trusted_root_pems=trusted_root_pems,
                intermediate_pems=intermediate_pems,
            )
            prov = verify_in_toto_provenance(
                payload,
                expected_digest=digest,
                expected_repo=cfg.repository,
                expected_commit=commit,
                expected_workflow_ref=cfg.trusted_workflow_ref,
            )
            return prov, cert_info
        except ProvenanceVerificationError as exc:
            last_err = str(exc)
    raise ProvenanceVerificationError(last_err or "No valid Sigstore attestation bundle found.")


def _verify_any_cosign(
    envelopes: Sequence[Mapping[str, Any]],
    *,
    cfg: _AppProvenanceConfig,
    commit: str,
    digest: str,
) -> Dict[str, Any]:
    if not cfg.cosign_public_key_pem:
        raise ProvenanceVerificationError("App provenance_mode requires cosign_public_key_pem, which is not configured.")
    public_key = validate_cosign_public_key_pem(cfg.cosign_public_key_pem)
    last_err: Optional[str] = None
    for env in envelopes:
        try:
            payload = verify_dsse_with_public_key(env, public_key)
            return verify_in_toto_provenance(
                payload,
                expected_digest=digest,
                expected_repo=cfg.repository,
                expected_commit=commit,
                expected_workflow_ref=cfg.trusted_workflow_ref,
            )
        except ProvenanceVerificationError as exc:
            last_err = str(exc)
    raise ProvenanceVerificationError(last_err or "No valid Cosign-signed DSSE attestation found.")


async def verify_app_build_provenance(
    workspace_id: UUID,
    *,
    app_ref: str,
    commit: str,
    digest: str,
    attestation_bundle: Optional[Mapping[str, Any]] = None,
    trusted_root_pems: Optional[Sequence[bytes]] = None,
    intermediate_pems: Optional[Sequence[bytes]] = None,
) -> Dict[str, Any]:
    """Verify build provenance for ``(app_ref, commit, digest)`` according to ``app.provenance_mode``."""
    clean_digest = validate_digest(digest)
    try:
        clean_commit = validate_commit_sha(str(commit or "").strip())
    except SandboxError as exc:
        raise ProvenanceVerificationError(str(exc)) from None

    cfg = await asyncio.to_thread(_load_app_provenance_config_sync, workspace_id, app_ref)
    if cfg is None:
        raise ProvenanceVerificationError(f"PDLC app '{app_ref}' not found in this workspace.")

    if attestation_bundle is not None:
        sigstore_bundles, dsse_envelopes = _extract_candidate_bundles(attestation_bundle)
    else:
        fetched = await _fetch_github_attestations(workspace_id, cfg.repository, clean_digest)
        sigstore_bundles, dsse_envelopes = _extract_candidate_bundles({"attestations": fetched})

    prov_summary: Dict[str, Any] = {}
    cert_info: Dict[str, Any] = {}
    if cfg.provenance_mode in (PROVENANCE_MODE_GITHUB_ATTESTATIONS, PROVENANCE_MODE_BOTH):
        prov_summary, cert_info = _verify_any_sigstore(
            sigstore_bundles,
            cfg=cfg,
            commit=clean_commit,
            digest=clean_digest,
            trusted_root_pems=trusted_root_pems,
            intermediate_pems=intermediate_pems,
        )
    if cfg.provenance_mode in (PROVENANCE_MODE_COSIGN_KEY, PROVENANCE_MODE_BOTH):
        cosign_prov = _verify_any_cosign(dsse_envelopes, cfg=cfg, commit=clean_commit, digest=clean_digest)
        prov_summary = prov_summary or cosign_prov

    image_ref = f"{cfg.image_repository}@{clean_digest}" if cfg.image_repository else ""
    return {
        "verified": True,
        "mode": cfg.provenance_mode,
        "repository": cfg.repository,
        "commit": clean_commit,
        "digest": clean_digest,
        "image_ref": image_ref,
        "workflow_ref": str(cert_info.get("signer_uri") or prov_summary.get("workflow_ref") or ""),
        "issuer": str(cert_info.get("issuer") or ""),
        "summary": {**prov_summary, **({"certificate": cert_info} if cert_info else {})},
        "why": "",
    }
