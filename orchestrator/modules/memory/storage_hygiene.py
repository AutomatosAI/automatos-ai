"""EXP-015 spike: storage-boundary secret/PII scrubbing (Hermes pattern) and write-path provenance gating (OpenClaw).

Enforced directly at memory persistence boundaries so secrets, signed URLs, and raw PII never land
in Qdrant embeddings or shared workspace memory, and untrusted external tool/web/PR content cannot
auto-promote into shared L3 memory without explicit human verification.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

_SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("bearer_token", re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}")),
    ("api_key_prefix", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9]{12,}|AKIA[0-9A-Z]{16}|atm_[A-Za-z0-9_-]{12,})\b")),
    ("url_userinfo", re.compile(r"(https?://)([^/\s:@]+):([^/\s@]+)@")),
    ("url_secret_param", re.compile(r"(?i)([?&](?:api_key|apikey|token|access_token|secret|sig|x-amz-signature|x-amz-security-token)=)([^&#\s]+)")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("iban", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")),
)

UNTRUSTED_SOURCES = frozenset({
    "web_fetch",
    "web_search",
    "external_email",
    "webhook",
    "mcp_tool_output",
    "pr_comment",
    "issue_body",
    "untrusted_tool",
})

TRUSTED_SOURCES = frozenset({
    "direct_user",
    "human_approved",
    "workspace_admin",
    "verified_internal_doc",
})


@dataclass(frozen=True)
class ScrubResult:
    text: str
    redacted_kinds: Tuple[str, ...]


def scrub_before_memory_write(text: str) -> ScrubResult:
    """Redact credentials, signed URL params, and common PII before any memory write or embedding."""
    cleaned = str(text or "")
    hit: list[str] = []
    for kind, pattern in _SECRET_PATTERNS:
        if kind == "bearer_token":
            new_text, count = pattern.subn(r"\1[REDACTED]", cleaned)
        elif kind == "url_userinfo":
            new_text, count = pattern.subn(r"\1[REDACTED]@", cleaned)
        elif kind == "url_secret_param":
            new_text, count = pattern.subn(r"\1[REDACTED]", cleaned)
        else:
            new_text, count = pattern.subn(f"[REDACTED:{kind}]", cleaned)
        if count:
            hit.append(kind)
            cleaned = new_text
    return ScrubResult(text=cleaned, redacted_kinds=tuple(hit))


def can_promote_to_shared_memory(provenance: Optional[Mapping[str, Any]]) -> Tuple[bool, str]:
    """Fail-closed write-path provenance gate (OpenClaw pattern + DPO audit Finding #16).

    Missing/empty provenance and untrusted external sources are denied auto-promotion into shared
    workspace L3 memory unless explicitly marked ``human_verified=True``.
    """
    if not isinstance(provenance, Mapping) or not provenance:
        return False, "missing_provenance"
    if provenance.get("human_verified") is True:
        return True, "human_verified"
    source = str(provenance.get("source_type") or "").strip().lower()
    if not source:
        return False, "missing_source_type"
    if source in UNTRUSTED_SOURCES or provenance.get("tainted") is True:
        return False, f"untrusted_source:{source or 'tainted'}"
    if source in TRUSTED_SOURCES:
        return True, f"trusted_source:{source}"
    return False, f"unrecognised_source:{source}"
