"""PRD-321 US-301: Strict RFC 5280 & Fulcio X.509 certificate chain and OIDC identity verification."""

from __future__ import annotations

import base64
import binascii
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.x509.oid import ExtendedKeyUsageOID, ExtensionOID

from services.pdlc.fulcio_roots import (
    DEFAULT_FULCIO_INTERMEDIATE_PEMS,
    DEFAULT_FULCIO_ROOT_PEMS,
)

MAX_CHAIN_DEPTH = 5
MAX_UNTIMESTAMPED_LEAF_LIFETIME = timedelta(hours=1)
GITHUB_OIDC_ISSUER = "https://token.actions.githubusercontent.com"

OID_FULCIO_ISSUER_V1 = x509.ObjectIdentifier("1.3.6.1.4.1.57264.1.1")
OID_FULCIO_ISSUER_V2 = x509.ObjectIdentifier("1.3.6.1.4.1.57264.1.8")
OID_FULCIO_BUILD_SIGNER_URI = x509.ObjectIdentifier("1.3.6.1.4.1.57264.1.9")
OID_FULCIO_SOURCE_REPO_URI = x509.ObjectIdentifier("1.3.6.1.4.1.57264.1.12")

ALLOWED_CRITICAL_OIDS = frozenset({
    ExtensionOID.BASIC_CONSTRAINTS,
    ExtensionOID.KEY_USAGE,
    ExtensionOID.EXTENDED_KEY_USAGE,
    ExtensionOID.SUBJECT_ALTERNATIVE_NAME,
    ExtensionOID.SUBJECT_KEY_IDENTIFIER,
    ExtensionOID.AUTHORITY_KEY_IDENTIFIER,
    ExtensionOID.NAME_CONSTRAINTS,
})


class ProvenanceVerificationError(ValueError):
    """Raised whenever build provenance verification fails closed."""


def b64decode_strict(raw: Any, label: str, *, max_decoded_bytes: Optional[int] = None) -> bytes:
    """Strictly decode base64 with optional decoded-size bound before allocation."""
    if not isinstance(raw, str) or not raw.strip():
        raise ProvenanceVerificationError(f"{label} must be a non-empty base64 string.")
    cleaned = raw.strip()
    if max_decoded_bytes is not None and len(cleaned) > ((max_decoded_bytes * 4) // 3) + 8:
        raise ProvenanceVerificationError(f"{label} exceeds maximum allowed size ({max_decoded_bytes} bytes).")
    try:
        decoded = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ProvenanceVerificationError(f"Invalid base64 in {label}: {exc}") from None
    if max_decoded_bytes is not None and len(decoded) > max_decoded_bytes:
        raise ProvenanceVerificationError(f"{label} exceeds maximum allowed size ({max_decoded_bytes} bytes).")
    return decoded


def _load_der_cert(raw_b64: Any, label: str) -> x509.Certificate:
    der = b64decode_strict(raw_b64, label, max_decoded_bytes=64 * 1024)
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
        if len(raw_list) > MAX_CHAIN_DEPTH + 2:
            raise ProvenanceVerificationError("Sigstore certificate chain exceeds maximum depth.")
        certs = [
            _load_der_cert(item.get("rawBytes"), f"x509CertificateChain[{idx}]")
            for idx, item in enumerate(raw_list)
            if isinstance(item, Mapping) and item.get("rawBytes")
        ]
        if certs:
            return certs[0], certs[1:]
    raise ProvenanceVerificationError("Sigstore bundle missing X.509 signing certificate.")


def _parse_tlog_timestamp(entry: Any) -> datetime:
    if not isinstance(entry, Mapping):
        raise ProvenanceVerificationError("Malformed entry in verificationMaterial.tlogEntries.")
    raw_ts = entry.get("integratedTime")
    if raw_ts is None or isinstance(raw_ts, bool):
        raise ProvenanceVerificationError("tlogEntries item missing integratedTime.")
    try:
        ts_int = int(str(raw_ts).strip())
    except ValueError:
        raise ProvenanceVerificationError("Invalid tlogEntries.integratedTime timestamp.") from None
    if ts_int <= 0:
        raise ProvenanceVerificationError("tlogEntries.integratedTime must be a positive Unix timestamp.")
    try:
        return datetime.fromtimestamp(ts_int, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        raise ProvenanceVerificationError("Out-of-range tlogEntries.integratedTime timestamp.") from None


def _extract_verification_time(material: Mapping[str, Any], leaf: x509.Certificate) -> Tuple[datetime, str]:
    """Use verified tlog integratedTime when present, else short-lived leaf not_valid_before_utc."""
    if leaf.not_valid_after_utc <= leaf.not_valid_before_utc:
        raise ProvenanceVerificationError("Signing certificate has invalid validity window (notAfter <= notBefore).")
    if "tlogEntries" in material and material["tlogEntries"] is not None:
        entries = material["tlogEntries"]
        if not isinstance(entries, list):
            raise ProvenanceVerificationError("verificationMaterial.tlogEntries must be a list.")
        if entries:
            timestamps = [_parse_tlog_timestamp(e) for e in entries]
            for ts in timestamps:
                if not _within_validity(leaf, ts):
                    raise ProvenanceVerificationError("Signing certificate is outside its validity period at tlog time.")
            return timestamps[0], "tlog_integrated_time"
    if (leaf.not_valid_after_utc - leaf.not_valid_before_utc) > MAX_UNTIMESTAMPED_LEAF_LIFETIME:
        raise ProvenanceVerificationError(
            "Untimestamped signing certificate validity exceeds 1 hour Fulcio short-lived limit."
        )
    return leaf.not_valid_before_utc, "cert_not_before"


def _check_critical_extensions(cert: x509.Certificate, label: str) -> None:
    for ext in cert.extensions:
        if ext.critical and ext.oid not in ALLOWED_CRITICAL_OIDS:
            raise ProvenanceVerificationError(f"{label} contains unrecognized critical X.509 extension {ext.oid.dotted_string}.")


def _get_basic_constraints(cert: x509.Certificate) -> Tuple[bool, Optional[int]]:
    try:
        bc = cert.extensions.get_extension_for_class(x509.BasicConstraints).value
        return bool(bc.ca), bc.path_length
    except x509.ExtensionNotFound:
        return False, None


def _has_key_usage_flag(cert: x509.Certificate, attr: str) -> bool:
    try:
        ku = cert.extensions.get_extension_for_class(x509.KeyUsage).value
        return bool(getattr(ku, attr))
    except x509.ExtensionNotFound:
        return True


def _check_leaf_cert_constraints(leaf: x509.Certificate, verify_time: datetime) -> None:
    _check_critical_extensions(leaf, "Signing leaf certificate")
    is_ca, _ = _get_basic_constraints(leaf)
    if is_ca or leaf.issuer == leaf.subject:
        raise ProvenanceVerificationError("Signing certificate must be a non-CA leaf issued by a trusted CA.")
    if not _within_validity(leaf, verify_time):
        raise ProvenanceVerificationError("Signing certificate is outside its validity period at verification time.")
    if not _has_key_usage_flag(leaf, "digital_signature"):
        raise ProvenanceVerificationError("Signing leaf certificate KeyUsage does not allow digitalSignature.")
    try:
        eku = leaf.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
    except x509.ExtensionNotFound:
        raise ProvenanceVerificationError("Signing leaf certificate missing Code Signing ExtendedKeyUsage.") from None
    if ExtendedKeyUsageOID.CODE_SIGNING not in eku:
        raise ProvenanceVerificationError("Signing leaf certificate ExtendedKeyUsage does not include codeSigning.")


def _within_validity(cert: x509.Certificate, at: datetime) -> bool:
    if cert.not_valid_after_utc <= cert.not_valid_before_utc:
        return False
    return cert.not_valid_before_utc <= at <= cert.not_valid_after_utc


def _ca_constraints_ok(cand: x509.Certificate, verify_time: datetime, intermediates_below: int) -> bool:
    is_ca, path_len = _get_basic_constraints(cand)
    if not is_ca or not _within_validity(cand, verify_time):
        return False
    if path_len is not None and intermediates_below > path_len:
        return False
    if not _has_key_usage_flag(cand, "key_cert_sign"):
        return False
    try:
        _check_critical_extensions(cand, "CA certificate")
    except ProvenanceVerificationError:
        return False
    return True


def _find_direct_issuer(
    cert: x509.Certificate,
    candidates: Sequence[x509.Certificate],
    verify_time: datetime,
    intermediates_below: int,
    *,
    exclude: Optional[set[bytes]] = None,
) -> Optional[x509.Certificate]:
    for cand in candidates:
        if exclude is not None and cand.fingerprint(hashes.SHA256()) in exclude:
            continue
        if not _ca_constraints_ok(cand, verify_time, intermediates_below):
            continue
        try:
            cert.verify_directly_issued_by(cand)
            return cand
        except (ValueError, TypeError, InvalidSignature):
            continue
    return None


def _verify_cert_chain(
    leaf: x509.Certificate,
    intermediates: Sequence[x509.Certificate],
    roots: Sequence[x509.Certificate],
    verify_time: datetime,
) -> x509.Certificate:
    """Verify ``leaf`` chains cryptographically to one of ``roots`` enforcing RFC 5280 constraints."""
    if not roots:
        raise ProvenanceVerificationError("No trusted Fulcio root CA certificates configured.")
    _check_leaf_cert_constraints(leaf, verify_time)

    current = leaf
    used_intermediates: set[bytes] = set()
    for depth in range(MAX_CHAIN_DEPTH):
        matched_root = _find_direct_issuer(current, roots, verify_time, depth)
        if matched_root is not None:
            return matched_root
        matched_inter = _find_direct_issuer(
            current, intermediates, verify_time, depth, exclude=used_intermediates,
        )
        if matched_inter is None:
            break
        used_intermediates.add(matched_inter.fingerprint(hashes.SHA256()))
        current = matched_inter
    raise ProvenanceVerificationError("Signing certificate chain does not verify to a trusted Fulcio root CA.")


def _decode_der_utf8_strict(raw: bytes, label: str) -> str:
    """Decode strict minimal-length DER UTF8String (tag 0x0C) with exact byte consumption."""
    if len(raw) < 2 or raw[0] != 0x0C:
        raise ProvenanceVerificationError(f"Malformed DER UTF8String in {label}.")
    first_len = raw[1]
    if first_len < 0x80:
        length, offset = first_len, 2
    else:
        num_len = first_len & 0x7F
        if num_len == 0 or num_len > 4 or len(raw) < 2 + num_len or raw[2] == 0:
            raise ProvenanceVerificationError(f"Non-canonical DER length in {label}.")
        length = int.from_bytes(raw[2 : 2 + num_len], "big")
        if length < 128:
            raise ProvenanceVerificationError(f"Non-minimal DER length in {label}.")
        offset = 2 + num_len
    if len(raw) != offset + length:
        raise ProvenanceVerificationError(f"Trailing or truncated bytes in DER UTF8String {label}.")
    try:
        return raw[offset : offset + length].decode("utf-8", errors="strict").strip()
    except UnicodeDecodeError as exc:
        raise ProvenanceVerificationError(f"Invalid UTF-8 in {label}: {exc}") from None


def _get_oid_extension_text(
    cert: x509.Certificate, oid: x509.ObjectIdentifier, *, der_utf8: bool, label: str,
) -> Tuple[bool, Optional[str]]:
    try:
        ext = cert.extensions.get_extension_for_oid(oid).value
    except x509.ExtensionNotFound:
        return False, None
    raw = getattr(ext, "value", None)
    if not isinstance(raw, bytes):
        raise ProvenanceVerificationError(f"Invalid raw extension value for {label}.")
    if der_utf8:
        return True, _decode_der_utf8_strict(raw, label)
    try:
        return True, raw.decode("utf-8", errors="strict").strip()
    except UnicodeDecodeError as exc:
        raise ProvenanceVerificationError(f"Invalid UTF-8 in {label}: {exc}") from None


def _san_uris(cert: x509.Certificate) -> List[str]:
    try:
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        return [str(u).strip() for u in san.get_values_for_type(x509.UniformResourceIdentifier) if str(u).strip()]
    except x509.ExtensionNotFound:
        return []


def _split_github_workflow_uri(uri: str) -> Optional[Tuple[str, str, Optional[str]]]:
    """Parse ``https://github.com/<owner>/<repo>/<path>[@<ref>]`` keeping path and ref case-sensitive."""
    cleaned = uri.strip()
    prefix = "https://github.com/"
    if not cleaned.lower().startswith(prefix):
        return None
    rest = cleaned[len(prefix) :]
    if "@" in rest:
        path_part, ref_part = rest.split("@", 1)
    else:
        path_part, ref_part = rest, None
    parts = path_part.split("/", 2)
    if len(parts) < 3 or not parts[0] or not parts[1] or not parts[2]:
        return None
    owner_repo_lower = f"{parts[0]}/{parts[1]}".lower()
    return owner_repo_lower, parts[2], ref_part


def matches_workflow_ref(candidate_uri: str, expected_repo: str, expected_workflow_ref: str) -> bool:
    """Strict workflow ref match: host+owner/repo case-insensitive, workflow path and Git ref case-sensitive."""
    exp = expected_workflow_ref.strip()
    cand = candidate_uri.strip()
    if not exp or not cand:
        return False
    expected_full = exp if exp.lower().startswith("https://") else f"https://github.com/{expected_repo}/{exp.lstrip('/')}"
    parsed_exp = _split_github_workflow_uri(expected_full)
    parsed_cand = _split_github_workflow_uri(cand)
    if parsed_exp is None or parsed_cand is None:
        return False
    exp_repo, exp_path, exp_ref = parsed_exp
    cand_repo, cand_path, cand_ref = parsed_cand
    if cand_repo != exp_repo or cand_path != exp_path:
        return False
    return True if exp_ref is None else (cand_ref == exp_ref)


def _check_fulcio_issuer(leaf: x509.Certificate) -> str:
    has_v2_issuer, v2_issuer = _get_oid_extension_text(
        leaf, OID_FULCIO_ISSUER_V2, der_utf8=True, label="OID_FULCIO_ISSUER_V2",
    )
    if has_v2_issuer:
        issuer = v2_issuer
    else:
        _, issuer = _get_oid_extension_text(
            leaf, OID_FULCIO_ISSUER_V1, der_utf8=False, label="OID_FULCIO_ISSUER_V1",
        )
    if issuer != GITHUB_OIDC_ISSUER:
        raise ProvenanceVerificationError(f"Untrusted OIDC issuer {issuer!r}; expected {GITHUB_OIDC_ISSUER!r}.")
    return issuer


def _check_fulcio_repo(leaf: x509.Certificate, expected_repo: str, san_uris: Sequence[str]) -> str:
    has_repo_uri, source_repo_uri = _get_oid_extension_text(
        leaf, OID_FULCIO_SOURCE_REPO_URI, der_utf8=True, label="OID_FULCIO_SOURCE_REPO_URI",
    )
    expected_repo_uri = f"https://github.com/{expected_repo}"
    if has_repo_uri:
        if (source_repo_uri or "").lower() != expected_repo_uri.lower():
            raise ProvenanceVerificationError(
                f"Certificate source repository {source_repo_uri!r} does not match '{expected_repo}'."
            )
        return source_repo_uri or expected_repo_uri
    if not any(uri.lower().startswith(f"{expected_repo_uri}/".lower()) for uri in san_uris):
        raise ProvenanceVerificationError(f"Certificate SAN URI does not match repository '{expected_repo}'.")
    return expected_repo_uri


def _check_fulcio_workflow_signer(
    leaf: x509.Certificate,
    expected_repo: str,
    expected_workflow_ref: Optional[str],
    san_uris: Sequence[str],
) -> str:
    has_signer_oid, signer_oid_uri = _get_oid_extension_text(
        leaf, OID_FULCIO_BUILD_SIGNER_URI, der_utf8=True, label="OID_FULCIO_BUILD_SIGNER_URI",
    )
    signer_uri = signer_oid_uri if has_signer_oid else (san_uris[0] if san_uris else "")
    if expected_workflow_ref:
        candidates = [signer_oid_uri or ""] if has_signer_oid else list(san_uris)
        if not any(matches_workflow_ref(c, expected_repo, expected_workflow_ref) for c in candidates if c):
            raise ProvenanceVerificationError(
                f"Certificate workflow signer {signer_uri!r} does not match trusted workflow '{expected_workflow_ref}'."
            )
    return signer_uri or ""


def _check_fulcio_identity(
    leaf: x509.Certificate,
    *,
    expected_repo: str,
    expected_workflow_ref: Optional[str],
) -> Dict[str, Any]:
    issuer = _check_fulcio_issuer(leaf)
    san_uris = _san_uris(leaf)
    source_repo_uri = _check_fulcio_repo(leaf, expected_repo, san_uris)
    signer_uri = _check_fulcio_workflow_signer(leaf, expected_repo, expected_workflow_ref, san_uris)
    return {
        "issuer": issuer,
        "source_repo_uri": source_repo_uri,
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


def verify_fulcio_material(
    material: Mapping[str, Any],
    *,
    expected_repo: str,
    expected_workflow_ref: Optional[str] = None,
    trusted_root_pems: Optional[Sequence[bytes]] = None,
    intermediate_pems: Optional[Sequence[bytes]] = None,
) -> Tuple[x509.Certificate, Dict[str, Any]]:
    """Verify Sigstore ``verificationMaterial`` X.509 chain, constraints, timestamp, and Fulcio OIDC claims."""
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
    return leaf, {
        **identity,
        "timestamp_source": ts_source,
        "verified_at": verify_time.isoformat(),
        "root_subject": matched_root.subject.rfc4514_string(),
    }
