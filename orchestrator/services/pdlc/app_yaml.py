"""Strict `.automatos/app.yaml` parser and validator (PRD-321 US-101, D7).

Always read from the repository's protected branch — never from a pull request.
"""

from __future__ import annotations

import posixpath
import re
import shlex
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

import yaml

MAX_YAML_BYTES = 64 * 1024
MAX_COMMAND_LEN = 2000
MAX_BUILD_COMMAND_LEN = 500
MAX_TIMEOUT_SECONDS = 3600
MAX_RELEASE_WINDOW_SECONDS = 86400
MAX_SENSITIVE_PATHS = 100
MAX_RELEASE_PATHS = 50
MAX_SERVICE_LABELS = 50
SUPPORTED_VERSION = 1

PROVENANCE_MODES = frozenset({"github_attestations", "cosign_key", "both"})
SANDBOX_MODES = frozenset({"container", "none"})

ALLOWED_KEYS = frozenset({
    "version",
    "name",
    "folder",
    "sandbox_mode",
    "setup",
    "check",
    "image",
    "junit_report",
    "timeout_seconds",
    "sensitive_paths",
    "build",
    "observability",
    "release",
    "living_spec",
    "context_packet",
    "compound_learning",
})
ALLOWED_LIVING_SPEC_KEYS = frozenset({"commit_to_repo", "default_ceremony"})
ALLOWED_CONTEXT_PACKET_KEYS = frozenset({"mode", "budget_tokens", "max_neighbors_share", "max_neighbor_tokens"})
ALLOWED_COMPOUND_LEARNING_KEYS = frozenset({"enabled", "allow_capability_specs", "require_nli", "emit_academy_drills"})
CONTEXT_PACKET_MODES = frozenset({"packet", "legacy"})
LIVING_SPEC_CEREMONIES = frozenset({"L0", "L1", "L2"})
MIN_CONTEXT_BUDGET_TOKENS = 2000
MAX_CONTEXT_BUDGET_TOKENS = 64000
ALLOWED_BUILD_KEYS = frozenset({"dockerfile", "context", "command"})
ALLOWED_OBSERVABILITY_KEYS = frozenset({"runbook", "alert_rules", "alert_test_command", "service_labels"})
ALLOWED_RELEASE_KEYS = frozenset({
    "image_repository",
    "provenance_mode",
    "trusted_workflow_ref",
    "executor",
    "template",
    "digest_field",
    "resource",
    "paths",
    "pass_if",
    "window_seconds",
})

_SAFE_IMAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@-]{1,299}$")
_SAFE_BRANCH_RE = re.compile(r"^(?!/)(?!.*(?:\.\.|//|@\{|/$))[A-Za-z0-9._/-]{1,120}$")
_SECRET_PATTERNS = (
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bgtok_[A-Za-z0-9._-]{8,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}\b"),
)
_SHELL_UNSAFE_PATTERNS = (
    re.compile(r"`"),
    re.compile(r"\$\("),
    re.compile(r"\|\s*(?:ba)?sh\b"),
    re.compile(r"\beval\s+"),
)


class AppYamlError(ValueError):
    """Raised when `.automatos/app.yaml` is malformed or violates safety rules."""


@dataclass(frozen=True)
class AppYamlConfig:
    """Validated `.automatos/app.yaml` configuration."""

    version: int = SUPPORTED_VERSION
    name: Optional[str] = None
    folder: Optional[str] = None
    sandbox_mode: Optional[str] = None
    setup: Optional[str] = None
    check: Optional[str] = None
    image: Optional[str] = None
    junit_report: Optional[str] = None
    timeout_seconds: Optional[int] = None
    sensitive_paths: Tuple[str, ...] = ()
    dockerfile_path: Optional[str] = None
    container_build_context: Optional[str] = None
    container_build_command: Optional[str] = None
    image_repository: Optional[str] = None
    provenance_mode: Optional[str] = None
    trusted_workflow_ref: Optional[str] = None
    release_executor_name: Optional[str] = None
    release_template_name: Optional[str] = None
    release_digest_field: Optional[str] = None
    release_resource: Optional[str] = None
    release_paths: Tuple[str, ...] = ()
    release_pass_if: Optional[str] = None
    release_window_seconds: Optional[int] = None
    runbook_path: Optional[str] = None
    alert_rules_path: Optional[str] = None
    alert_test_command: Optional[str] = None
    service_labels: Tuple[str, ...] = ()
    living_spec_commit_to_repo: bool = False
    living_spec_default_ceremony: Optional[str] = None
    context_packet_mode: str = "packet"
    context_packet_budget_tokens: Optional[int] = None
    context_packet_max_neighbors_share: Optional[float] = None
    context_packet_max_neighbor_tokens: Optional[int] = None
    compound_learning_enabled: bool = False
    compound_learning_allow_capability_specs: bool = False
    compound_learning_require_nli: bool = False
    compound_learning_emit_academy_drills: bool = False


def _reject_control_chars(value: str, field: str) -> None:
    if "\x00" in value or any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise AppYamlError(f"{field} contains forbidden control characters.")


def _reject_secret_like(value: str, field: str) -> None:
    for pattern in _SECRET_PATTERNS:
        if pattern.search(value):
            raise AppYamlError(f"{field} must not contain credentials or secret-looking tokens.")


def validate_relative_repo_path(raw: Any, *, field: str, allow_dot: bool = False) -> str:
    """Validate a path stays strictly within the repository root."""
    if not isinstance(raw, str):
        raise AppYamlError(f"{field} must be a string path inside the repository.")
    cleaned = raw.strip()
    if allow_dot and cleaned in ("", "."):
        return "."
    if not cleaned or cleaned.startswith("/") or "\\" in cleaned:
        raise AppYamlError(f"{field} must be a relative path inside the repository.")
    _reject_control_chars(cleaned, field)
    parts = cleaned.split("/")
    if any(part == ".." for part in parts):
        raise AppYamlError(f"{field} must not escape the repository root.")
    norm = posixpath.normpath(cleaned)
    if norm in ("", "..") or norm.startswith("../") or norm.startswith("/"):
        raise AppYamlError(f"{field} must not escape the repository root.")
    if norm == "." and not allow_dot:
        raise AppYamlError(f"{field} must name a file or subdirectory.")
    return norm


def validate_branch_name(raw: Any, *, field: str = "branch") -> str:
    """Validate a Git branch name and refuse PR refs, traversal, or control characters."""
    if not isinstance(raw, str) or not raw.strip():
        raise AppYamlError(f"{field} must be a non-empty string.")
    cleaned = raw.strip()
    _reject_control_chars(cleaned, field)
    if cleaned.startswith("-") or cleaned.startswith(("refs/pull/", "pull/")) or not _SAFE_BRANCH_RE.match(cleaned):
        raise AppYamlError(f"{field} is not a valid branch name.")
    return cleaned


def validate_app_name(raw: Any, *, field: str = "name") -> str:
    """Validate an app display name (stripped, <=120 chars, no control chars or secrets)."""
    if not isinstance(raw, str) or not raw.strip():
        raise AppYamlError(f"{field} must be a non-empty string.")
    cleaned = raw.strip()
    if len(cleaned) > 120:
        raise AppYamlError(f"{field} exceeds 120 characters.")
    _reject_control_chars(cleaned, field)
    _reject_secret_like(cleaned, field)
    return cleaned


def validate_image_ref(raw: Any, *, field: str = "image") -> Optional[str]:
    """Validate an optional container image reference."""
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise AppYamlError(f"{field} must be a non-empty string.")
    cleaned = raw.strip()
    if not _SAFE_IMAGE_RE.match(cleaned):
        raise AppYamlError(f"{field} is not a valid container image reference.")
    _reject_secret_like(cleaned, field)
    return cleaned


def validate_sensitive_paths(raw: Any) -> Tuple[str, ...]:
    """Validate a bounded list of relative sensitive path patterns without secrets or traversal."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise AppYamlError("sensitive_paths must be a list of relative path patterns.")
    if len(raw) > MAX_SENSITIVE_PATHS:
        raise AppYamlError(f"sensitive_paths exceeds {MAX_SENSITIVE_PATHS} entries.")
    paths = []
    for item in raw:
        if not isinstance(item, str):
            raise AppYamlError("Every sensitive_paths entry must be a string.")
        _reject_secret_like(item, "sensitive_paths")
        paths.append(validate_relative_repo_path(item, field="sensitive_paths", allow_dot=False))
    return tuple(paths)


def validate_command_string(raw: Any, *, field: str) -> Optional[str]:
    """Validate an optional setup/check command string."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise AppYamlError(f"{field} must be a string.")
    cleaned = raw.strip()
    if not cleaned:
        return None
    if len(cleaned) > MAX_COMMAND_LEN:
        raise AppYamlError(f"{field} exceeds {MAX_COMMAND_LEN} characters.")
    _reject_control_chars(cleaned, field)
    _reject_secret_like(cleaned, field)
    for pattern in _SHELL_UNSAFE_PATTERNS:
        if pattern.search(cleaned):
            raise AppYamlError(f"{field} contains disallowed shell substitution or pipe-to-shell syntax.")
    return cleaned


def validate_build_command(raw: Any, *, field: str = "container_build_command") -> Optional[str]:
    """Validate an optional rootless container build command override (<=500 chars, valid argv syntax)."""
    cleaned = validate_command_string(raw, field=field)
    if cleaned is None:
        return None
    if len(cleaned) > MAX_BUILD_COMMAND_LEN:
        raise AppYamlError(f"{field} exceeds {MAX_BUILD_COMMAND_LEN} characters.")
    try:
        parts = shlex.split(cleaned)
    except ValueError as exc:
        raise AppYamlError(f"{field} has invalid command syntax: {exc}") from None
    if not parts:
        raise AppYamlError(f"{field} cannot be empty.")
    return cleaned


def validate_safe_field_text(raw: Any, *, field: str, max_len: int = 300) -> Optional[str]:
    """Validate an optional bounded text field without control characters or secret-like tokens."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise AppYamlError(f"{field} must be a string.")
    cleaned = raw.strip()
    if not cleaned:
        return None
    if len(cleaned) > max_len:
        raise AppYamlError(f"{field} exceeds {max_len} characters.")
    _reject_control_chars(cleaned, field)
    _reject_secret_like(cleaned, field)
    return cleaned


def validate_provenance_mode(raw: Any, *, field: str = "provenance_mode") -> str:
    """Validate build provenance verification mode."""
    if not isinstance(raw, str) or raw.strip() not in PROVENANCE_MODES:
        allowed = ", ".join(sorted(PROVENANCE_MODES))
        raise AppYamlError(f"{field} must be one of: {allowed}.")
    return raw.strip()


def validate_sandbox_mode(raw: Any, *, field: str = "sandbox_mode") -> Optional[str]:
    """Validate optional PDLC sandbox mode ('container' or 'none'; PRD-322 US-302)."""
    if raw is None:
        return None
    if not isinstance(raw, str) or raw.strip() not in SANDBOX_MODES:
        allowed = ", ".join(sorted(SANDBOX_MODES))
        raise AppYamlError(f"{field} must be one of: {allowed}.")
    return raw.strip()


def validate_trusted_workflow_ref(raw: Any, *, field: str = "trusted_workflow_ref") -> Optional[str]:
    """Validate an optional trusted GitHub Actions workflow reference."""
    cleaned = validate_safe_field_text(raw, field=field, max_len=300)
    if cleaned is None:
        return None
    if any(ch.isspace() for ch in cleaned) or ".." in cleaned:
        raise AppYamlError(f"{field} must not contain whitespace or path traversal.")
    return cleaned


def validate_release_window_seconds(raw: Any, *, field: str = "release_window_seconds") -> Optional[int]:
    """Validate optional post-release watch window in seconds (1..86400)."""
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise AppYamlError(f"{field} must be an integer.")
    if raw < 1 or raw > MAX_RELEASE_WINDOW_SECONDS:
        raise AppYamlError(f"{field} must be between 1 and {MAX_RELEASE_WINDOW_SECONDS}.")
    return raw


def validate_release_paths(raw: Any, *, field: str = "release_paths") -> Tuple[str, ...]:
    """Validate a bounded list of relative repository paths for release config changes."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise AppYamlError(f"{field} must be a list of relative paths.")
    if len(raw) > MAX_RELEASE_PATHS:
        raise AppYamlError(f"{field} exceeds {MAX_RELEASE_PATHS} entries.")
    paths = []
    for item in raw:
        if not isinstance(item, str):
            raise AppYamlError(f"Every {field} entry must be a string.")
        _reject_secret_like(item, field)
        paths.append(validate_relative_repo_path(item, field=field, allow_dot=False))
    return tuple(paths)


def validate_service_labels(raw: Any, *, field: str = "service_labels") -> Tuple[str, ...]:
    """Validate a bounded list of service label strings (for example ``service=billing``)."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise AppYamlError(f"{field} must be a list of label strings.")
    if len(raw) > MAX_SERVICE_LABELS:
        raise AppYamlError(f"{field} exceeds {MAX_SERVICE_LABELS} entries.")
    labels = []
    for item in raw:
        cleaned = validate_safe_field_text(item, field=field, max_len=120)
        if not cleaned:
            raise AppYamlError(f"Every {field} entry must be a non-empty string.")
        labels.append(cleaned)
    return tuple(labels)


def _parse_observability_block(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise AppYamlError("observability must be a YAML mapping.")
    if not all(isinstance(k, str) for k in raw):
        raise AppYamlError("All keys in observability must be strings.")
    unknown = sorted(set(raw) - ALLOWED_OBSERVABILITY_KEYS)
    if unknown:
        raise AppYamlError(f"Unknown key(s) in observability: {', '.join(unknown)}.")
    runbook = (
        validate_relative_repo_path(raw["runbook"], field="observability.runbook", allow_dot=False)
        if raw.get("runbook") is not None
        else None
    )
    alert_rules = (
        validate_relative_repo_path(raw["alert_rules"], field="observability.alert_rules", allow_dot=False)
        if raw.get("alert_rules") is not None
        else None
    )
    return {
        "runbook_path": runbook,
        "alert_rules_path": alert_rules,
        "alert_test_command": validate_build_command(raw.get("alert_test_command"), field="observability.alert_test_command"),
        "service_labels": validate_service_labels(raw.get("service_labels"), field="observability.service_labels"),
    }


def _parse_release_block(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise AppYamlError("release must be a YAML mapping.")
    if not all(isinstance(k, str) for k in raw):
        raise AppYamlError("All keys in release must be strings.")
    unknown = sorted(set(raw) - ALLOWED_RELEASE_KEYS)
    if unknown:
        raise AppYamlError(f"Unknown key(s) in release: {', '.join(unknown)}.")
    mode = (
        validate_provenance_mode(raw["provenance_mode"], field="release.provenance_mode")
        if raw.get("provenance_mode") is not None
        else None
    )
    return {
        "image_repository": validate_image_ref(raw.get("image_repository"), field="release.image_repository"),
        "provenance_mode": mode,
        "trusted_workflow_ref": validate_trusted_workflow_ref(raw.get("trusted_workflow_ref"), field="release.trusted_workflow_ref"),
        "release_executor_name": validate_safe_field_text(raw.get("executor"), field="release.executor", max_len=256),
        "release_template_name": validate_safe_field_text(raw.get("template"), field="release.template", max_len=120),
        "release_digest_field": validate_safe_field_text(raw.get("digest_field"), field="release.digest_field", max_len=120),
        "release_resource": validate_safe_field_text(raw.get("resource"), field="release.resource", max_len=300),
        "release_paths": validate_release_paths(raw.get("paths"), field="release.paths"),
        "release_pass_if": validate_safe_field_text(raw.get("pass_if"), field="release.pass_if", max_len=300),
        "release_window_seconds": validate_release_window_seconds(raw.get("window_seconds"), field="release.window_seconds"),
    }


def _parse_build_block(raw: Any) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    if raw is None:
        return None, None, None
    if not isinstance(raw, dict):
        raise AppYamlError("build must be a YAML mapping.")
    if not all(isinstance(k, str) for k in raw):
        raise AppYamlError("All keys in build must be strings.")
    unknown = sorted(set(raw) - ALLOWED_BUILD_KEYS)
    if unknown:
        raise AppYamlError(f"Unknown key(s) in build: {', '.join(unknown)}.")
    dockerfile = (
        validate_relative_repo_path(raw["dockerfile"], field="build.dockerfile", allow_dot=False)
        if raw.get("dockerfile") is not None
        else None
    )
    context = (
        validate_relative_repo_path(raw["context"], field="build.context", allow_dot=True)
        if raw.get("context") is not None
        else None
    )
    command = validate_build_command(raw.get("command"), field="build.command")
    return dockerfile, context, command


def _parse_living_spec_block(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict) or not all(isinstance(k, str) for k in raw):
        raise AppYamlError("living_spec must be a YAML mapping with string keys.")
    unknown = sorted(set(raw) - ALLOWED_LIVING_SPEC_KEYS)
    if unknown:
        raise AppYamlError(f"Unknown key(s) in living_spec: {', '.join(unknown)}.")
    commit_flag = raw.get("commit_to_repo", False)
    if not isinstance(commit_flag, bool):
        raise AppYamlError("living_spec.commit_to_repo must be a boolean.")
    ceremony = raw.get("default_ceremony")
    if ceremony is not None and (not isinstance(ceremony, str) or ceremony not in LIVING_SPEC_CEREMONIES):
        raise AppYamlError("living_spec.default_ceremony must be one of: L0, L1, L2.")
    return {"living_spec_commit_to_repo": commit_flag, "living_spec_default_ceremony": ceremony}


def _parse_context_packet_block(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict) or not all(isinstance(k, str) for k in raw):
        raise AppYamlError("context_packet must be a YAML mapping with string keys.")
    unknown = sorted(set(raw) - ALLOWED_CONTEXT_PACKET_KEYS)
    if unknown:
        raise AppYamlError(f"Unknown key(s) in context_packet: {', '.join(unknown)}.")
    mode = raw.get("mode", "packet")
    if not isinstance(mode, str) or mode not in CONTEXT_PACKET_MODES:
        raise AppYamlError("context_packet.mode must be 'packet' or 'legacy'.")
    budget = raw.get("budget_tokens")
    if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int) or not MIN_CONTEXT_BUDGET_TOKENS <= budget <= MAX_CONTEXT_BUDGET_TOKENS):
        raise AppYamlError(f"context_packet.budget_tokens must be an integer in {MIN_CONTEXT_BUDGET_TOKENS}..{MAX_CONTEXT_BUDGET_TOKENS}.")
    share = raw.get("max_neighbors_share")
    if share is not None and (isinstance(share, bool) or not isinstance(share, (int, float)) or not 0.10 <= float(share) <= 0.50):
        raise AppYamlError("context_packet.max_neighbors_share must be between 0.10 and 0.50.")
    max_nt = raw.get("max_neighbor_tokens")
    if max_nt is not None and (isinstance(max_nt, bool) or not isinstance(max_nt, int) or not 100 <= max_nt <= 1000):
        raise AppYamlError("context_packet.max_neighbor_tokens must be an integer in 100..1000.")
    return {
        "context_packet_mode": mode,
        "context_packet_budget_tokens": budget,
        "context_packet_max_neighbors_share": float(share) if share is not None else None,
        "context_packet_max_neighbor_tokens": max_nt,
    }


def _parse_compound_learning_block(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict) or not all(isinstance(k, str) for k in raw):
        raise AppYamlError("compound_learning must be a YAML mapping with string keys.")
    unknown = sorted(set(raw) - ALLOWED_COMPOUND_LEARNING_KEYS)
    if unknown:
        raise AppYamlError(f"Unknown key(s) in compound_learning: {', '.join(unknown)}.")
    out: dict[str, Any] = {}
    for key in sorted(ALLOWED_COMPOUND_LEARNING_KEYS):
        if key not in raw:
            continue
        val = raw[key]
        if not isinstance(val, bool):
            raise AppYamlError(f"compound_learning.{key} must be a boolean.")
        out[f"compound_learning_{key}"] = val
    return out


def _parse_version(data: Mapping[str, Any]) -> int:
    if "version" not in data:
        raise AppYamlError("app.yaml must declare 'version: 1'.")
    ver = data["version"]
    if isinstance(ver, bool) or ver != SUPPORTED_VERSION:
        raise AppYamlError(f"Unsupported app.yaml version {ver!r}; only version {SUPPORTED_VERSION} is supported.")
    return SUPPORTED_VERSION


def _parse_optional_name(raw: Any) -> Optional[str]:
    return None if raw is None else validate_app_name(raw, field="name")


def _parse_optional_image(raw: Any) -> Optional[str]:
    return validate_image_ref(raw, field="image")


def _parse_timeout(raw: Any) -> Optional[int]:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise AppYamlError("timeout_seconds must be an integer.")
    if raw < 1 or raw > MAX_TIMEOUT_SECONDS:
        raise AppYamlError(f"timeout_seconds must be between 1 and {MAX_TIMEOUT_SECONDS}.")
    return raw


def _parse_sensitive_paths(raw: Any) -> Tuple[str, ...]:
    return validate_sensitive_paths(raw)


def parse_app_yaml(source: str) -> AppYamlConfig:
    """Parse and strictly validate `.automatos/app.yaml` content."""
    if not isinstance(source, str) or len(source.encode("utf-8")) > MAX_YAML_BYTES:
        raise AppYamlError(f"app.yaml must be UTF-8 text <= {MAX_YAML_BYTES} bytes.")
    try:
        loaded = yaml.safe_load(source)
    except yaml.YAMLError as exc:
        raise AppYamlError(f"Invalid YAML in app.yaml: {exc}") from None
    if not isinstance(loaded, dict):
        raise AppYamlError("app.yaml must be a YAML mapping.")
    if not all(isinstance(k, str) for k in loaded):
        raise AppYamlError("All top-level keys in app.yaml must be strings.")
    unknown = sorted(set(loaded) - ALLOWED_KEYS)
    if unknown:
        raise AppYamlError(f"Unknown key(s) in app.yaml: {', '.join(unknown)}.")
    version = _parse_version(loaded)
    folder = validate_relative_repo_path(loaded["folder"], field="folder", allow_dot=True) if loaded.get("folder") is not None else None
    junit = validate_relative_repo_path(loaded["junit_report"], field="junit_report", allow_dot=False) if loaded.get("junit_report") is not None else None
    dockerfile_path, build_context, build_command = _parse_build_block(loaded.get("build"))
    obs = _parse_observability_block(loaded.get("observability"))
    rel = _parse_release_block(loaded.get("release"))
    lspec = _parse_living_spec_block(loaded.get("living_spec"))
    cpkt = _parse_context_packet_block(loaded.get("context_packet"))
    cmpl = _parse_compound_learning_block(loaded.get("compound_learning"))
    return AppYamlConfig(
        version=version,
        name=_parse_optional_name(loaded.get("name")),
        folder=folder,
        sandbox_mode=validate_sandbox_mode(loaded.get("sandbox_mode")),
        setup=validate_command_string(loaded.get("setup"), field="setup"),
        check=validate_command_string(loaded.get("check"), field="check"),
        image=_parse_optional_image(loaded.get("image")),
        junit_report=junit,
        timeout_seconds=_parse_timeout(loaded.get("timeout_seconds")),
        sensitive_paths=_parse_sensitive_paths(loaded.get("sensitive_paths")),
        dockerfile_path=dockerfile_path,
        container_build_context=build_context,
        container_build_command=build_command,
        **obs,
        **rel,
        **lspec,
        **cpkt,
        **cmpl,
    )
