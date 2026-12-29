"""IDEA-070 Wave 2 — OKF v0.3 bundle detector, YAML 1.2 parser, and data-source projection.

Implements strict YAML 1.2 Core Schema boolean resolution (preventing PyYAML 1.1's
"Norway Problem" where ``NO``, ``yes``, ``on``, ``off`` coerce to booleans), UTC-aware
trust-tier evaluation, auxiliary-file skipping, ``x-*`` vendor extension preservation,
and lexical + symlink-jailed ``superseded_by`` path resolution.
"""
from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Mapping, Optional, Tuple

import yaml

AUXILIARY_FILES: frozenset[str] = frozenset({"README.md", "AGENTS.md", "SKILL.md"})
INDEX_FILE = "index.md"
LOG_FILE = "log.md"
_BOOL_TAG = "tag:yaml.org,2002:bool"
_YAML12_BOOL_RE = re.compile(r"^(?:true|false)$")
_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)

TRUST_VERIFIED = "verified"
TRUST_DOWNGRADED_POST_EDIT = "downgraded_post_edit"
TRUST_UNVERIFIED = "unverified"


class _Yaml12CoreLoader(yaml.SafeLoader):
    """YAML SafeLoader enforcing YAML 1.2 Core Schema booleans (``true``/``false`` only)."""


def _build_yaml12_resolvers() -> Dict[Optional[str], List[Tuple[str, Any]]]:
    copied: Dict[Optional[str], List[Tuple[str, Any]]] = {}
    for first_char, entries in yaml.SafeLoader.yaml_implicit_resolvers.items():
        filtered = [(tag, regexp) for tag, regexp in entries if tag != _BOOL_TAG]
        if filtered:
            copied[first_char] = filtered
    return copied


_Yaml12CoreLoader.yaml_implicit_resolvers = _build_yaml12_resolvers()
_Yaml12CoreLoader.add_implicit_resolver(_BOOL_TAG, _YAML12_BOOL_RE, list("tf"))


@dataclass(frozen=True)
class OkfConcept:
    """One parsed concept markdown file inside an OKF bundle."""

    rel_path: str
    concept_type: str
    title: str
    trust_tier: str
    verified_at: Optional[datetime] = None
    generated_at: Optional[datetime] = None
    deprecated: bool = False
    superseded_by: Optional[str] = None
    superseded_by_resolved: Optional[str] = None
    superseded_by_valid: Optional[bool] = None
    vendor_extensions: Dict[str, Any] = field(default_factory=dict)
    frontmatter: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OkfBundle:
    """Parsed summary of an OKF v0.3 repository bundle."""

    root: Path
    okf_version: str
    log_present: bool
    concepts: Tuple[OkfConcept, ...] = ()
    warnings: Tuple[str, ...] = ()
    index_frontmatter: Dict[str, Any] = field(default_factory=dict)


def normalize_okf_version(raw: Any) -> Optional[str]:
    """Normalize ``okf_version`` (including unquoted float ``0.3``) to a non-empty string."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return str(raw).strip() or None
    if isinstance(raw, str):
        cleaned = raw.strip()
        return cleaned or None
    return None


def parse_utc_timestamp(raw: Any) -> Optional[datetime]:
    """Normalize a naive or aware ISO-8601 timestamp (or ``date``/``datetime``) to UTC-aware."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, datetime):
        return raw.replace(tzinfo=timezone.utc) if raw.tzinfo is None else raw.astimezone(timezone.utc)
    if isinstance(raw, date):
        return datetime(raw.year, raw.month, raw.day, tzinfo=timezone.utc)
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def _nested_at(mapping: Mapping[str, Any], key: str) -> Optional[datetime]:
    section = mapping.get(key)
    if isinstance(section, Mapping):
        return parse_utc_timestamp(section.get("at"))
    return parse_utc_timestamp(mapping.get(f"{key}_at"))


def evaluate_trust_tier(frontmatter: Mapping[str, Any]) -> Tuple[str, Optional[datetime], Optional[datetime]]:
    """Return ``(trust_tier, verified_at, generated_at)`` using UTC-aware comparison."""
    verified_at = _nested_at(frontmatter, "verified")
    generated_at = _nested_at(frontmatter, "generated")
    if verified_at is None:
        return TRUST_UNVERIFIED, None, generated_at
    if generated_at is not None and generated_at > verified_at:
        return TRUST_DOWNGRADED_POST_EDIT, verified_at, generated_at
    return TRUST_VERIFIED, verified_at, generated_at


def parse_okf_frontmatter(text: str) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Parse leading YAML frontmatter with YAML 1.2 booleans.

    Returns ``(data_dict_or_None, had_frontmatter_fence)``.
    """
    if not isinstance(text, str) or not text.startswith("---"):
        return None, False
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return None, True
    try:
        # _Yaml12CoreLoader subclasses yaml.SafeLoader (only restricts bool resolvers).
        loaded = yaml.load(match.group(1), Loader=_Yaml12CoreLoader)  # noqa: S506
    except yaml.YAMLError:
        return None, True
    if not isinstance(loaded, dict):
        return None, True
    return loaded, True


def _is_within_root(root_resolved: Path, target: Path) -> Optional[Path]:
    try:
        resolved = target.resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return None
    if not resolved.is_relative_to(root_resolved):
        return None
    return resolved


def resolve_bundle_path(bundle_root: Path | str, raw_ref: Any) -> Optional[Path]:
    """Resolve ``raw_ref`` inside ``bundle_root`` with strict lexical + symlink + NUL-byte jail."""
    if not isinstance(raw_ref, str):
        return None
    cleaned = raw_ref.strip()
    if not cleaned or "\x00" in cleaned:
        return None
    if cleaned.startswith("/") or PurePosixPath(cleaned).is_absolute() or Path(cleaned).is_absolute():
        return None
    if "\\" in cleaned:
        return None
    normalized = os.path.normpath(cleaned)
    parts = PurePosixPath(normalized.replace(os.sep, "/")).parts
    if ".." in PurePosixPath(cleaned).parts or ".." in parts or normalized.startswith(".."):
        return None
    root_resolved = Path(bundle_root).resolve()
    resolved = _is_within_root(root_resolved, root_resolved / normalized)
    if resolved is None or not resolved.is_file():
        return None
    return resolved


def _read_markdown(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _parse_concept_file(
    root_resolved: Path,
    file_path: Path,
    rel_path: str,
    warnings: List[str],
) -> Optional[OkfConcept]:
    text = _read_markdown(file_path)
    if text is None:
        warnings.append(f"unreadable:{rel_path}")
        return None
    frontmatter, had_fence = parse_okf_frontmatter(text)
    if frontmatter is None:
        if had_fence:
            warnings.append(f"malformed_yaml:{rel_path}")
        return None
    trust_tier, verified_at, generated_at = evaluate_trust_tier(frontmatter)
    raw_type = frontmatter.get("type") or frontmatter.get("kind") or "Concept"
    concept_type = str(raw_type).strip() or "Concept"
    raw_title = frontmatter.get("title") or frontmatter.get("name") or file_path.stem
    title = str(raw_title).strip() or file_path.stem
    deprecated = frontmatter.get("deprecated") is True
    raw_sup = frontmatter.get("superseded_by")
    sup_str = raw_sup.strip() if isinstance(raw_sup, str) and raw_sup.strip() else None
    sup_resolved: Optional[str] = None
    sup_valid: Optional[bool] = None
    if sup_str is not None:
        target = resolve_bundle_path(root_resolved, sup_str)
        if target is None:
            sup_valid = False
            warnings.append(f"unsafe_superseded_by:{rel_path}")
        else:
            sup_valid = True
            sup_resolved = target.relative_to(root_resolved).as_posix()
    vendor_ext = {k: v for k, v in frontmatter.items() if isinstance(k, str) and k.startswith("x-")}
    return OkfConcept(
        rel_path=rel_path,
        concept_type=concept_type,
        title=title,
        trust_tier=trust_tier,
        verified_at=verified_at,
        generated_at=generated_at,
        deprecated=deprecated,
        superseded_by=sup_str,
        superseded_by_resolved=sup_resolved,
        superseded_by_valid=sup_valid,
        vendor_extensions=vendor_ext,
        frontmatter=frontmatter,
    )


def _iter_bundle_markdown(root_resolved: Path, warnings: List[str]) -> List[Tuple[Path, str]]:
    found: List[Tuple[Path, str]] = []
    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        base = Path(dirpath)
        for fname in sorted(filenames):
            if not fname.endswith(".md"):
                continue
            if base == root_resolved and fname in (INDEX_FILE, LOG_FILE):
                continue
            if fname in AUXILIARY_FILES:
                continue
            candidate = base / fname
            resolved = _is_within_root(root_resolved, candidate)
            rel_hint = candidate.relative_to(root_resolved).as_posix()
            if resolved is None or not resolved.is_file():
                warnings.append(f"escaped_symlink:{rel_hint}")
                continue
            found.append((resolved, rel_hint))
    return found


def parse_okf_bundle(bundle_root: Path | str) -> Optional[OkfBundle]:
    """Detect and parse an OKF v0.3 bundle at ``bundle_root``.

    Returns ``None`` when ``index.md`` is missing, escapes the bundle jail, lacks
    valid YAML frontmatter, or omits ``okf_version``.
    """
    root_path = Path(bundle_root)
    if not root_path.exists() or not root_path.is_dir():
        return None
    root_resolved = root_path.resolve()
    index_resolved = resolve_bundle_path(root_resolved, INDEX_FILE)
    if index_resolved is None:
        return None
    index_text = _read_markdown(index_resolved)
    if index_text is None:
        return None
    index_fm, _ = parse_okf_frontmatter(index_text)
    if index_fm is None:
        return None
    version = normalize_okf_version(index_fm.get("okf_version"))
    if version is None:
        return None

    log_present = resolve_bundle_path(root_resolved, LOG_FILE) is not None
    warnings: List[str] = []
    concepts: List[OkfConcept] = []
    for resolved_file, rel_path in _iter_bundle_markdown(root_resolved, warnings):
        concept = _parse_concept_file(root_resolved, resolved_file, rel_path, warnings)
        if concept is not None:
            concepts.append(concept)

    return OkfBundle(
        root=root_resolved,
        okf_version=version,
        log_present=log_present,
        concepts=tuple(concepts),
        warnings=tuple(warnings),
        index_frontmatter=index_fm,
    )


def detect_okf_bundle(bundle_root: Path | str) -> Optional[OkfBundle]:
    """Alias for :func:`parse_okf_bundle`."""
    return parse_okf_bundle(bundle_root)


def project_okf_data_source(bundle: OkfBundle, *, provider_label: str = "GitHub") -> Dict[str, Any]:
    """Project an :class:`OkfBundle` into compact Connections Registry data-source metadata."""
    verified_count = sum(1 for c in bundle.concepts if c.trust_tier == TRUST_VERIFIED)
    downgraded_count = sum(1 for c in bundle.concepts if c.trust_tier == TRUST_DOWNGRADED_POST_EDIT)
    unverified_count = sum(1 for c in bundle.concepts if c.trust_tier == TRUST_UNVERIFIED)
    deprecated_count = sum(1 for c in bundle.concepts if c.deprecated)
    type_counts = dict(Counter(c.concept_type for c in bundle.concepts))
    return {
        "connection_label": f"{provider_label} · OKF v{bundle.okf_version}",
        "okf_version": bundle.okf_version,
        "concept_count": len(bundle.concepts),
        "verified_count": verified_count,
        "downgraded_count": downgraded_count,
        "unverified_count": unverified_count,
        "deprecated_count": deprecated_count,
        "log_present": bundle.log_present,
        "types": type_counts,
    }


__all__ = [
    "AUXILIARY_FILES",
    "TRUST_DOWNGRADED_POST_EDIT",
    "TRUST_UNVERIFIED",
    "TRUST_VERIFIED",
    "OkfBundle",
    "OkfConcept",
    "detect_okf_bundle",
    "evaluate_trust_tier",
    "normalize_okf_version",
    "parse_okf_bundle",
    "parse_okf_frontmatter",
    "parse_utc_timestamp",
    "project_okf_data_source",
    "resolve_bundle_path",
]
