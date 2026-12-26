"""PRD-321 US-301: Cryptographic build provenance verification (Sigstore/Fulcio + Cosign DSSE + in-toto/SLSA).

Uses only Python stdlib + ``cryptography`` (zero external sigstore/cosign CLI dependencies).
Fails closed on any missing attestation, invalid signature, untrusted certificate chain,
wrong OIDC issuer, wrong repository, wrong commit SHA, wrong workflow ref, or wrong digest.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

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
from services.pdlc.fulcio_verify import (
    GITHUB_OIDC_ISSUER,
    OID_FULCIO_BUILD_SIGNER_URI,
    OID_FULCIO_ISSUER_V1,
    OID_FULCIO_ISSUER_V2,
    OID_FULCIO_SOURCE_REPO_URI,
    ProvenanceVerificationError,
    b64decode_strict,
    matches_workflow_ref,
    verify_fulcio_material,
)
from services.sandbox.protocol import SandboxError, validate_commit_sha
from services.workflow_engine.checks import github
from services.workflow_engine.checks.base import CheckFailed, NoAnswer

DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
MAX_PEM_BYTES = 16 * 1024
MIN_RSA_KEY_BITS = 2048
MAX_DSSE_PAYLOAD_BYTES = 1024 * 1024
MAX_DSSE_SIGNATURES = 16
MAX_ATTESTATION_BUNDLES = 50
ALLOWED_EC_CURVES = (ec.SECP256R1, ec.SECP384R1, ec.SECP521R1)

IN_TOTO_PAYLOAD_TYPE = "application/vnd.in-toto+json"
IN_TOTO_STATEMENT_TYPES = frozenset({
    "https://in-toto.io/Statement/v1",
    "https://in-toto.io/Statement/v0.1",
})
SLSA_V1_PREDICATE_TYPE = "https://slsa.dev/provenance/v1"
SLSA_V02_PREDICATE_TYPE = "https://slsa.dev/provenance/v0.2"
ALLOWED_SLSA_PREDICATE_TYPES = frozenset({SLSA_V1_PREDICATE_TYPE, SLSA_V02_PREDICATE_TYPE})

_LIST_ATTESTATIONS_ACTION = "GITHUB_LIST_ARTIFACT_ATTESTATIONS"
_GITHUB_URI_PREFIX_RE = re.compile(
    r"^(?:git\+)?https://github\.com/([A-Za-z0-9][A-Za-z0-9._-]*)/([A-Za-z0-9][A-Za-z0-9._-]*?)(?:\.git)?(?:[@/#?].*)?$",
    re.I,
)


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
    """Reject private keys and weak/unsupported keys; parse a Cosign PEM public key."""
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
    if isinstance(key, rsa.RSAPublicKey):
        if key.key_size < MIN_RSA_KEY_BITS:
            raise ProvenanceVerificationError(f"RSA public key must be at least {MIN_RSA_KEY_BITS} bits.")
        return key
    if isinstance(key, ec.EllipticCurvePublicKey):
        if not isinstance(key.curve, ALLOWED_EC_CURVES):
            raise ProvenanceVerificationError("Unsupported EC curve; only NIST P-256, P-384, and P-521 are allowed.")
        return key
    if isinstance(key, ed25519.Ed25519PublicKey):
        return key
    raise ProvenanceVerificationError("Unsupported Cosign public key type; expected ECDSA, Ed25519, or RSA.")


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


def _ecdsa_hash_for_curve(curve: ec.EllipticCurve) -> hashes.HashAlgorithm:
    if isinstance(curve, ec.SECP384R1):
        return hashes.SHA384()
    if isinstance(curve, ec.SECP521R1):
        return hashes.SHA512()
    return hashes.SHA256()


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


def verify_dsse_with_public_key(envelope: Mapping[str, Any], public_key: Any) -> bytes:
    """Verify DSSE in-toto envelope signature over ``dsse_pae`` with bounded payload & signature counts."""
    if not isinstance(envelope, Mapping):
        raise ProvenanceVerificationError("DSSE envelope must be a JSON object.")
    payload_type = envelope.get("payloadType")
    if payload_type != IN_TOTO_PAYLOAD_TYPE:
        raise ProvenanceVerificationError(
            f"Unsupported DSSE payloadType {payload_type!r}; expected {IN_TOTO_PAYLOAD_TYPE!r}."
        )
    payload_bytes = b64decode_strict(
        envelope.get("payload"), "DSSE payload", max_decoded_bytes=MAX_DSSE_PAYLOAD_BYTES,
    )
    sigs = envelope.get("signatures")
    if not isinstance(sigs, list) or not sigs:
        raise ProvenanceVerificationError("DSSE envelope has no signatures.")
    if len(sigs) > MAX_DSSE_SIGNATURES:
        raise ProvenanceVerificationError(f"DSSE envelope exceeds maximum signature count ({MAX_DSSE_SIGNATURES}).")

    pae = dsse_pae(payload_type, payload_bytes)
    for entry in sigs:
        if not isinstance(entry, Mapping):
            continue
        raw_sig = entry.get("sig")
        if not isinstance(raw_sig, str) or not raw_sig.strip():
            continue
        try:
            sig_bytes = b64decode_strict(raw_sig, "DSSE signature", max_decoded_bytes=4096)
        except ProvenanceVerificationError:
            continue
        if _verify_single_signature(public_key, sig_bytes, pae):
            return payload_bytes
    raise ProvenanceVerificationError("DSSE cryptographic signature verification failed.")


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

    leaf, cert_info = verify_fulcio_material(
        material,
        expected_repo=expected_repo,
        expected_workflow_ref=expected_workflow_ref,
        trusted_root_pems=trusted_root_pems,
        intermediate_pems=intermediate_pems,
    )
    payload_bytes = verify_dsse_with_public_key(envelope, leaf.public_key())
    return payload_bytes, cert_info


def _repo_slug_from_uri(uri: Any) -> Optional[str]:
    if not isinstance(uri, str):
        return None
    cleaned = uri.strip()
    if ".." in cleaned or "\\" in cleaned:
        return None
    match = _GITHUB_URI_PREFIX_RE.match(cleaned)
    if not match:
        return None
    owner, repo = match.group(1), match.group(2)
    if owner in (".", "..") or repo in (".", ".."):
        return None
    return f"{owner}/{repo}".lower()


def _extract_github_entries(raw_entries: Any) -> List[Tuple[str, str]]:
    if not isinstance(raw_entries, list):
        return []
    found: List[Tuple[str, str]] = []
    for item in raw_entries:
        if not isinstance(item, Mapping):
            continue
        slug = _repo_slug_from_uri(item.get("uri"))
        dig = item.get("digest") if isinstance(item.get("digest"), Mapping) else {}
        commit = str(dig.get("gitCommit") or dig.get("sha1") or "").strip().lower()
        if slug and commit:
            found.append((slug, commit))
    return found


def _verify_primary_source_entries(
    entries: Sequence[Tuple[str, str]],
    *,
    expected_repo: str,
    expected_commit: str,
    context_repo_uri: Optional[str],
) -> None:
    target_slug = expected_repo.strip().lower()
    target_commit = expected_commit.lower()
    if context_repo_uri is not None:
        ctx_slug = _repo_slug_from_uri(context_repo_uri)
        if ctx_slug != target_slug:
            raise ProvenanceVerificationError(
                f"in-toto provenance workflow repository {context_repo_uri!r} does not match '{expected_repo}'."
            )
    if not entries:
        raise ProvenanceVerificationError(f"in-toto provenance missing source dependency for {expected_repo}@{expected_commit}.")
    primary_slug, primary_commit = entries[0]
    if primary_slug != target_slug or primary_commit != target_commit:
        raise ProvenanceVerificationError(
            f"in-toto primary provenance source ({primary_slug}@{primary_commit[:12]}) "
            f"does not match {expected_repo}@{expected_commit[:12]}."
        )
    conflicting = [sha for slug, sha in entries if slug == target_slug and sha != target_commit]
    if conflicting:
        raise ProvenanceVerificationError(
            f"in-toto provenance contains conflicting commit SHA(s) for '{expected_repo}'."
        )


def _verify_slsa_v1_predicate(
    predicate: Mapping[str, Any], *, expected_repo: str, expected_commit: str,
) -> Optional[str]:
    build_def = predicate.get("buildDefinition")
    if not isinstance(build_def, Mapping):
        raise ProvenanceVerificationError("SLSA v1 predicate missing buildDefinition.")
    ext = build_def.get("externalParameters")
    wf = ext.get("workflow") if isinstance(ext, Mapping) else None
    repo_uri: Optional[str] = None
    wf_uri: Optional[str] = None
    if isinstance(wf, Mapping):
        raw_repo = wf.get("repository")
        if raw_repo is not None:
            repo_uri = str(raw_repo).strip().rstrip("/")
        path = str(wf.get("path") or "").strip().lstrip("/")
        ref = str(wf.get("ref") or "").strip()
        if repo_uri and path:
            wf_uri = f"{repo_uri}/{path}@{ref}" if ref else f"{repo_uri}/{path}"
    entries = _extract_github_entries(build_def.get("resolvedDependencies"))
    _verify_primary_source_entries(
        entries, expected_repo=expected_repo, expected_commit=expected_commit, context_repo_uri=repo_uri,
    )
    return wf_uri


def _verify_slsa_v02_predicate(
    predicate: Mapping[str, Any], *, expected_repo: str, expected_commit: str,
) -> Optional[str]:
    inv = predicate.get("invocation")
    cfg = inv.get("configSource") if isinstance(inv, Mapping) else None
    cfg_uri: Optional[str] = None
    wf_uri: Optional[str] = None
    if isinstance(cfg, Mapping) and cfg.get("uri") is not None:
        cfg_uri = str(cfg["uri"]).strip()
        ep = str(cfg.get("entryPoint") or "").strip().lstrip("/")
        slug = _repo_slug_from_uri(cfg_uri)
        if slug and ep:
            ref = cfg_uri.split("@", 1)[1] if "@" in cfg_uri else ""
            wf_uri = f"https://github.com/{slug}/{ep}@{ref}" if ref else f"https://github.com/{slug}/{ep}"
    entries = _extract_github_entries(predicate.get("materials"))
    _verify_primary_source_entries(
        entries, expected_repo=expected_repo, expected_commit=expected_commit, context_repo_uri=cfg_uri,
    )
    return wf_uri


def _match_subject_digest(subjects: Sequence[Any], expected_hex: str) -> Optional[Mapping[str, Any]]:
    for subj in subjects:
        if not isinstance(subj, Mapping):
            continue
        dig = subj.get("digest")
        if isinstance(dig, Mapping) and str(dig.get("sha256") or "").strip().lower() == expected_hex:
            return subj
    return None


def _parse_in_toto_statement(payload_bytes: bytes) -> Tuple[str, str, Sequence[Any], Mapping[str, Any]]:
    try:
        stmt = json.loads(payload_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ProvenanceVerificationError(f"in-toto payload is not valid UTF-8 JSON: {exc}") from None
    if not isinstance(stmt, Mapping):
        raise ProvenanceVerificationError("in-toto statement must be a JSON object.")
    stmt_type = stmt.get("_type")
    if stmt_type not in IN_TOTO_STATEMENT_TYPES:
        raise ProvenanceVerificationError(f"Unsupported in-toto statement type {stmt_type!r}.")
    pred_type = str(stmt.get("predicateType") or "")
    if pred_type not in ALLOWED_SLSA_PREDICATE_TYPES:
        raise ProvenanceVerificationError(f"Unsupported SLSA predicateType {pred_type!r}.")
    subjects = stmt.get("subject")
    if not isinstance(subjects, list) or not subjects:
        raise ProvenanceVerificationError("in-toto statement has no subjects.")
    predicate = stmt.get("predicate")
    if not isinstance(predicate, Mapping):
        raise ProvenanceVerificationError("in-toto statement missing predicate object.")
    return str(stmt_type), pred_type, subjects, predicate


def verify_in_toto_provenance(
    payload_bytes: bytes,
    *,
    expected_digest: str,
    expected_repo: str,
    expected_commit: str,
    expected_workflow_ref: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify in-toto SLSA v1/v0.2 statement binds exact artifact digest, repo, commit, and optional workflow."""
    clean_digest = validate_digest(expected_digest)
    try:
        clean_commit = validate_commit_sha(expected_commit)
    except SandboxError as exc:
        raise ProvenanceVerificationError(str(exc)) from None
    expected_hex = clean_digest.split(":", 1)[1]

    stmt_type, pred_type, subjects, predicate = _parse_in_toto_statement(payload_bytes)
    matched_subject = _match_subject_digest(subjects, expected_hex)
    if matched_subject is None:
        raise ProvenanceVerificationError(f"in-toto statement subject digest does not match {clean_digest}.")

    if pred_type == SLSA_V1_PREDICATE_TYPE:
        wf_uri = _verify_slsa_v1_predicate(predicate, expected_repo=expected_repo, expected_commit=clean_commit)
    else:
        wf_uri = _verify_slsa_v02_predicate(predicate, expected_repo=expected_repo, expected_commit=clean_commit)

    if expected_workflow_ref:
        if not wf_uri or not matches_workflow_ref(wf_uri, expected_repo, expected_workflow_ref):
            raise ProvenanceVerificationError(
                f"in-toto provenance workflow {wf_uri!r} does not match trusted workflow '{expected_workflow_ref}'."
            )

    return {
        "statement_type": stmt_type,
        "predicate_type": pred_type,
        "subject_name": str(matched_subject.get("name") or ""),
        "digest": clean_digest,
        "repository": expected_repo,
        "commit": clean_commit,
        "workflow_ref": wf_uri or "",
    }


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
    except (CheckFailed, NoAnswer) as exc:
        raise ProvenanceVerificationError(f"Could not fetch GitHub attestations: {exc}") from None
    raw_items = resp.get("attestations") if isinstance(resp, Mapping) else None
    if not isinstance(raw_items, list) or not raw_items:
        raise ProvenanceVerificationError(f"No GitHub artifact attestations found for {digest}.")
    if len(raw_items) > MAX_ATTESTATION_BUNDLES:
        raise ProvenanceVerificationError(
            f"GitHub attestations response exceeds maximum allowed bundle count ({MAX_ATTESTATION_BUNDLES})."
        )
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


def _bundle_from_attestation_entry(entry: Any) -> Any:
    if isinstance(entry, Mapping) and "bundle" in entry:
        return entry["bundle"]
    return entry


def _collect_bundle_item(
    item: Any, sigstore_list: List[Mapping[str, Any]], dsse_list: List[Mapping[str, Any]],
) -> None:
    if not isinstance(item, Mapping):
        return
    if isinstance(item.get("attestations"), list):
        if len(item["attestations"]) > MAX_ATTESTATION_BUNDLES:
            raise ProvenanceVerificationError(
                f"Attestations bundle count exceeds maximum allowed ({MAX_ATTESTATION_BUNDLES})."
            )
        for entry in item["attestations"]:
            _collect_bundle_item(_bundle_from_attestation_entry(entry), sigstore_list, dsse_list)
        return
    for wrapper_key in ("sigstore_bundle", "cosign_envelope"):
        if isinstance(item.get(wrapper_key), Mapping):
            _collect_bundle_item(item[wrapper_key], sigstore_list, dsse_list)
    if isinstance(item.get("verificationMaterial"), Mapping) and isinstance(item.get("dsseEnvelope"), Mapping):
        sigstore_list.append(item)
        dsse_list.append(item["dsseEnvelope"])
    elif "payloadType" in item and "payload" in item and "signatures" in item:
        dsse_list.append(item)


def _extract_candidate_bundles(raw_bundle: Mapping[str, Any]) -> Tuple[List[Mapping[str, Any]], List[Mapping[str, Any]]]:
    """Return bounded ``(sigstore_bundles, dsse_envelopes)`` from a bundle, envelope, or attestations list."""
    sigstore_list: List[Mapping[str, Any]] = []
    dsse_list: List[Mapping[str, Any]] = []
    _collect_bundle_item(raw_bundle, sigstore_list, dsse_list)
    if len(sigstore_list) > MAX_ATTESTATION_BUNDLES or len(dsse_list) > MAX_ATTESTATION_BUNDLES:
        raise ProvenanceVerificationError(f"Attestations bundle count exceeds maximum allowed ({MAX_ATTESTATION_BUNDLES}).")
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


__all__ = [
    "ALLOWED_EC_CURVES",
    "ALLOWED_SLSA_PREDICATE_TYPES",
    "DIGEST_RE",
    "GITHUB_OIDC_ISSUER",
    "IN_TOTO_PAYLOAD_TYPE",
    "IN_TOTO_STATEMENT_TYPES",
    "MAX_ATTESTATION_BUNDLES",
    "MAX_DSSE_PAYLOAD_BYTES",
    "MAX_DSSE_SIGNATURES",
    "MAX_PEM_BYTES",
    "MIN_RSA_KEY_BITS",
    "OID_FULCIO_BUILD_SIGNER_URI",
    "OID_FULCIO_ISSUER_V1",
    "OID_FULCIO_ISSUER_V2",
    "OID_FULCIO_SOURCE_REPO_URI",
    "ProvenanceVerificationError",
    "SLSA_V02_PREDICATE_TYPE",
    "SLSA_V1_PREDICATE_TYPE",
    "dsse_pae",
    "normalize_cosign_public_key_pem",
    "validate_cosign_public_key_pem",
    "validate_digest",
    "verify_app_build_provenance",
    "verify_dsse_with_public_key",
    "verify_in_toto_provenance",
    "verify_sigstore_bundle",
]
