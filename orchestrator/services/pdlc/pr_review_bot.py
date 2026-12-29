"""PRD-323 Wave 1: Sovereign PR Review Bot config loader, standards fencing, and verdict engine.

Parses `.automatos-review.yaml` under YAML 1.2 Core Schema (no implicit ``yes``/``no``/``on``/``off``
booleans), builds Rule-10-fenced repo standards context from ``AGENTS.md`` / ``CLAUDE.md``,
parses & fingerprints structured review findings, computes ``ReviewVerdict`` mappings to
GitHub Check Run conclusions, and matches stale bot threads for GraphQL auto-resolution.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from modules.tools.untrusted_output import fence_external_tool_output
from services.pdlc.app_check import redact_secrets
from services.pdlc.pr_diff_mapper import MappedDiff, filter_and_anchor_findings

MAX_CONFIG_BYTES = 32 * 1024
MAX_STANDARDS_BYTES = 8 * 1024
MAX_IGNORE_PATHS = 50
MAX_COMMENTS_LIMIT = 25
DEFAULT_CHECK_NAME = "automatos/pr-review"
FINGERPRINT_MARKER_TEMPLATE = "<!-- automatos-review:fingerprint={fp} -->"
FINGERPRINT_MARKER_RE = re.compile(r"<!--\s*automatos-review:fingerprint=([0-9a-f]{16})\s*-->")

ALLOWED_CONFIG_KEYS = frozenset({
    "enabled",
    "triggers",
    "lenses",
    "min_severity",
    "block_on",
    "ignore_paths",
    "max_comments",
    "auto_resolve",
    "check_name",
})
ALLOWED_TRIGGERS = frozenset({"webhook", "reviewer_assigned", "mention", "poll"})
ALLOWED_LENSES = frozenset({"correctness", "appsec", "sre", "performance"})
ALLOWED_SEVERITIES = ("nit", "minor", "major", "blocker")
SEVERITY_RANK: Mapping[str, int] = {"nit": 0, "minor": 1, "major": 2, "blocker": 3}
SEVERITY_ALIASES: Mapping[str, str] = {
    "critical": "blocker",
    "blocker": "blocker",
    "high": "major",
    "major": "major",
    "medium": "minor",
    "minor": "minor",
    "low": "nit",
    "nit": "nit",
}
ALLOWED_BLOCK_ON = frozenset({"blocker", "major", "none"})
VERDICT_TO_CONCLUSION: Mapping[str, str] = {
    "APPROVE": "success",
    "REQUEST_CHANGES": "failure",
    "COMMENT": "neutral",
}
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")


class ReviewConfigError(ValueError):
    """Raised when `.automatos-review.yaml` is malformed or fails validation."""


_YAML12_PLAIN = (
    ("tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), "tTfF"),
    ("tag:yaml.org,2002:int", re.compile(r"^-?[0-9]+$"), "-0123456789"),
    ("tag:yaml.org,2002:float", re.compile(r"^-?(?:0|[1-9][0-9]*)\.[0-9]+$"), "-0123456789"),
    ("tag:yaml.org,2002:null", re.compile(r"^(?:~|null|Null|NULL|)$"), ["~", "n", "N", ""]),
)


class _Yaml12SafeLoader(yaml.SafeLoader):
    """YAML 1.2 Core Schema safe loader: strict booleans, decimal ints, and no aliases/anchors."""

    # Fresh table so global yaml.safe_load() is never mutated.
    yaml_implicit_resolvers: Dict[str, List[Tuple[str, Any]]] = {}

    def compose_node(self, parent: Any, index: Any) -> Any:
        event = self.peek_event()
        if isinstance(event, yaml.AliasEvent) or getattr(event, "anchor", None):
            raise ReviewConfigError(".automatos-review.yaml must not use YAML anchors or aliases.")
        return super().compose_node(parent, index)

    def construct_yaml_int(self, node: Any) -> int:
        value = str(self.construct_scalar(node)).replace("_", "")
        return int(value, 10)

    def construct_mapping(self, node: Any, deep: bool = False) -> Dict[Any, Any]:
        mapping: Dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in mapping:
                raise ReviewConfigError(f"Duplicate key '{key}' in .automatos-review.yaml.")
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


_Yaml12SafeLoader.add_constructor("tag:yaml.org,2002:int", _Yaml12SafeLoader.construct_yaml_int)
for _tag, _pattern, _first in _YAML12_PLAIN:
    _Yaml12SafeLoader.add_implicit_resolver(_tag, _pattern, list(_first))


@dataclass(frozen=True)
class ReviewBotConfig:
    """Validated `.automatos-review.yaml` configuration."""

    enabled: bool = True
    triggers: Tuple[str, ...] = ("webhook",)
    lenses: Tuple[str, ...] = ("correctness", "appsec")
    min_severity: str = "minor"
    block_on: str = "none"
    ignore_paths: Tuple[str, ...] = ()
    max_comments: int = 15
    auto_resolve: bool = True
    check_name: str = DEFAULT_CHECK_NAME


@dataclass(frozen=True)
class ReviewFinding:
    """Normalized, fingerprinted review finding."""

    path: str
    line: int
    side: str
    severity: str
    title: str
    body: str
    fingerprint: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "line": self.line,
            "side": self.side,
            "severity": self.severity,
            "title": self.title,
            "body": self.body,
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True)
class ReviewVerdict:
    """PR Review API event paired with its parameterized GitHub Check Run conclusion."""

    event: str
    conclusion: str
    blocking_count: int
    total_count: int
    summary: str


def compute_finding_fingerprint(path: str, title: str, side: str = "RIGHT") -> str:
    """Return a stable 16-hex SHA-256 fingerprint for deduplication and auto-resolution."""
    norm_path = path.strip().lstrip("./")
    norm_title = re.sub(r"\s+", " ", title.strip().lower())
    norm_side = side.strip().upper() or "RIGHT"
    digest = hashlib.sha256(f"{norm_path}:{norm_title}:{norm_side}".encode("utf-8")).hexdigest()
    return digest[:16]


def format_fingerprint_marker(fingerprint: str) -> str:
    """Return the hidden HTML marker embedded in Automatos inline review comments."""
    return FINGERPRINT_MARKER_TEMPLATE.format(fp=fingerprint)


def extract_fingerprint_marker(body: str) -> Optional[str]:
    """Extract the Automatos finding fingerprint from a review comment body, if present."""
    match = FINGERPRINT_MARKER_RE.search(body or "")
    return match.group(1) if match else None


def normalize_severity(raw: Any) -> str:
    """Normalize severity strings (supporting both blocker/major/minor/nit and high/medium/low)."""
    key = str(raw or "minor").strip().lower()
    if key not in SEVERITY_ALIASES:
        return "minor"
    return SEVERITY_ALIASES[key]


def _require_bool(raw: Mapping[str, Any], key: str, default: bool) -> bool:
    if key not in raw:
        return default
    val = raw[key]
    if not isinstance(val, bool):
        raise ReviewConfigError(f"'{key}' must be a YAML 1.2 boolean (true or false).")
    return val


def _require_enum_list(
    raw: Mapping[str, Any],
    key: str,
    allowed: frozenset[str],
    default: Tuple[str, ...],
) -> Tuple[str, ...]:
    if key not in raw:
        return default
    val = raw[key]
    if not isinstance(val, list) or not val:
        raise ReviewConfigError(f"'{key}' must be a non-empty list.")
    cleaned: List[str] = []
    for item in val:
        if not isinstance(item, str) or item not in allowed:
            raise ReviewConfigError(f"Invalid value '{item}' in '{key}'.")
        if item not in cleaned:
            cleaned.append(item)
    return tuple(cleaned)


def _validate_ignore_paths(raw: Mapping[str, Any]) -> Tuple[str, ...]:
    if "ignore_paths" not in raw:
        return ()
    val = raw["ignore_paths"]
    if not isinstance(val, list) or len(val) > MAX_IGNORE_PATHS:
        raise ReviewConfigError(f"'ignore_paths' must be a list of at most {MAX_IGNORE_PATHS} globs.")
    cleaned: List[str] = []
    for item in val:
        if not isinstance(item, str):
            raise ReviewConfigError("Every entry in 'ignore_paths' must be a string.")
        entry = item.strip()
        if not entry or _CTRL_RE.search(entry) or entry.startswith("/") or ".." in entry.split("/"):
            raise ReviewConfigError(f"Unsafe ignore_paths pattern: '{entry}'.")
        cleaned.append(entry)
    return tuple(cleaned)


def _validate_max_comments(raw: Mapping[str, Any]) -> int:
    if "max_comments" not in raw:
        return 15
    val = raw["max_comments"]
    if isinstance(val, bool) or not isinstance(val, int) or not 1 <= val <= MAX_COMMENTS_LIMIT:
        raise ReviewConfigError(f"'max_comments' must be an integer between 1 and {MAX_COMMENTS_LIMIT}.")
    return val


def _validate_check_name(raw: Mapping[str, Any]) -> str:
    if "check_name" not in raw:
        return DEFAULT_CHECK_NAME
    val = raw["check_name"]
    if not isinstance(val, str):
        raise ReviewConfigError("'check_name' must be a string.")
    name = val.strip()
    if not name or len(name) > 120 or _CTRL_RE.search(name):
        raise ReviewConfigError("'check_name' must be 1..120 characters with no control characters.")
    if name.lower().startswith("automatos/approved"):
        raise ReviewConfigError("'check_name' cannot start with reserved prefix 'automatos/approved'.")
    return name


def parse_review_config(raw_yaml: str) -> ReviewBotConfig:
    """Parse and strictly validate `.automatos-review.yaml` text under YAML 1.2 rules."""
    if len((raw_yaml or "").encode("utf-8")) > MAX_CONFIG_BYTES:
        raise ReviewConfigError(f".automatos-review.yaml exceeds {MAX_CONFIG_BYTES} bytes.")
    if _CTRL_RE.search((raw_yaml or "").replace("\n", "").replace("\r", "").replace("\t", "")):
        raise ReviewConfigError(".automatos-review.yaml contains forbidden control characters.")
    loader = _Yaml12SafeLoader(raw_yaml)
    try:
        parsed = loader.get_single_data()
    except yaml.YAMLError as exc:
        raise ReviewConfigError(f"Invalid YAML syntax: {exc}") from exc
    finally:
        loader.dispose()
    if parsed is None:
        return ReviewBotConfig()
    if not isinstance(parsed, Mapping):
        raise ReviewConfigError(".automatos-review.yaml must be a YAML mapping.")
    unknown = set(parsed) - ALLOWED_CONFIG_KEYS
    if unknown:
        raise ReviewConfigError(f"Unknown keys in .automatos-review.yaml: {', '.join(sorted(unknown))}.")
    min_sev = str(parsed.get("min_severity", "minor"))
    if min_sev not in SEVERITY_RANK:
        raise ReviewConfigError(f"Invalid 'min_severity': '{min_sev}'.")
    block_on = str(parsed.get("block_on", "none"))
    if block_on not in ALLOWED_BLOCK_ON:
        raise ReviewConfigError(f"Invalid 'block_on': '{block_on}'.")
    return ReviewBotConfig(
        enabled=_require_bool(parsed, "enabled", True),
        triggers=_require_enum_list(parsed, "triggers", ALLOWED_TRIGGERS, ("webhook",)),
        lenses=_require_enum_list(parsed, "lenses", ALLOWED_LENSES, ("correctness", "appsec")),
        min_severity=min_sev,
        block_on=block_on,
        ignore_paths=_validate_ignore_paths(parsed),
        max_comments=_validate_max_comments(parsed),
        auto_resolve=_require_bool(parsed, "auto_resolve", True),
        check_name=_validate_check_name(parsed),
    )


def serialize_review_config(cfg: ReviewBotConfig) -> Tuple[Dict[str, Any], str]:
    """Serialize a validated ``ReviewBotConfig`` to a JSON-safe dict and normalized YAML 1.2 string."""
    data: Dict[str, Any] = {
        "enabled": bool(cfg.enabled),
        "triggers": list(cfg.triggers),
        "lenses": list(cfg.lenses),
        "min_severity": str(cfg.min_severity),
        "block_on": str(cfg.block_on),
        "ignore_paths": list(cfg.ignore_paths),
        "max_comments": int(cfg.max_comments),
        "auto_resolve": bool(cfg.auto_resolve),
        "check_name": str(cfg.check_name),
    }
    normalized_yaml = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    if len(normalized_yaml.encode("utf-8")) > MAX_CONFIG_BYTES:
        raise ReviewConfigError(f".automatos-review.yaml exceeds {MAX_CONFIG_BYTES} bytes.")
    return data, normalized_yaml


def build_standards_context(
    files: Mapping[str, str],
    *,
    max_bytes: int = MAX_STANDARDS_BYTES,
) -> str:
    """Build a bounded, redacted, Rule-10-fenced standards block from ``AGENTS.md`` / ``CLAUDE.md``."""
    parts: List[str] = []
    used = 0
    for name in ("AGENTS.md", "CLAUDE.md"):
        raw = files.get(name)
        if not raw or used >= max_bytes:
            continue
        redacted = redact_secrets(str(raw).strip())
        if not redacted:
            continue
        section = f"## {name}\n{redacted}"
        remaining = max_bytes - used
        encoded = section.encode("utf-8")
        if len(encoded) > remaining:
            section = encoded[:remaining].decode("utf-8", errors="ignore")
        parts.append(section)
        used += len(section.encode("utf-8"))
    if not parts:
        return ""
    return fence_external_tool_output(
        "\n\n".join(parts),
        source="repo:standards:AGENTS.md,CLAUDE.md",
        tool_name="pr_review_bot:standards",
    )


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*)\s*```", re.IGNORECASE)


def _strip_code_fence(raw_text: str) -> str:
    """Strip an outer markdown code fence greedily to the final closing fence."""
    text = (raw_text or "").strip()
    match = _JSON_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text


def _load_review_json(raw_text: str) -> Any:
    """Parse LLM review JSON directly, via greedy outer fence, or via raw_decode fallback."""
    text = (raw_text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as first_err:
        fenced = _strip_code_fence(text)
        if fenced != text:
            try:
                return json.loads(fenced)
            except json.JSONDecodeError:
                pass
        decoder = json.JSONDecoder()
        for start in (idx for idx in (text.find("{"), text.find("[")) if idx >= 0):
            try:
                obj, _ = decoder.raw_decode(text[start:])
                return obj
            except json.JSONDecodeError:
                continue
        raise first_err


def parse_review_findings(raw_json: str) -> Tuple[str, List[ReviewFinding]]:
    """Parse structured LLM review output JSON into ``(summary, findings)``."""
    text = (raw_json or "").strip()
    if not text:
        return "", []
    data = _load_review_json(text)
    if isinstance(data, list):
        summary = ""
        raw_findings = data
    elif isinstance(data, Mapping):
        summary = redact_secrets(str(data.get("summary") or "").strip())
        raw_findings = data.get("findings") or []
    else:
        raise ValueError("Review findings payload must be a JSON object or array.")
    if not isinstance(raw_findings, list):
        raise ValueError("'findings' must be a JSON array.")
    findings = [_coerce_finding(item) for item in raw_findings if isinstance(item, Mapping)]
    return summary, [f for f in findings if f is not None]


def _coerce_finding(item: Mapping[str, Any]) -> Optional[ReviewFinding]:
    path = str(item.get("path") or "").strip()
    title = redact_secrets(str(item.get("title") or "").strip())
    body = redact_secrets(str(item.get("body") or "").strip())
    if not path or not (title or body):
        return None
    side = str(item.get("side") or "RIGHT").upper()
    if side not in ("RIGHT", "LEFT"):
        side = "RIGHT"
    raw_line = item.get("line")
    if isinstance(raw_line, bool) or (isinstance(raw_line, float) and not math.isfinite(raw_line)):
        line = 0
    else:
        try:
            line = int(raw_line)
        except (TypeError, ValueError, OverflowError):
            line = 0
    severity = normalize_severity(item.get("severity"))
    fp = str(item.get("fingerprint") or "").strip() or compute_finding_fingerprint(path, title or body, side)
    return ReviewFinding(
        path=path, line=line, side=side, severity=severity, title=title, body=body, fingerprint=fp,
    )


def filter_findings_by_severity(
    findings: Sequence[ReviewFinding],
    min_severity: str,
) -> List[ReviewFinding]:
    """Keep only findings at or above ``min_severity``."""
    threshold = SEVERITY_RANK.get(min_severity, 1)
    return [f for f in findings if SEVERITY_RANK.get(f.severity, 1) >= threshold]


def verdict_for_event(event: str) -> str:
    """Map a GitHub PR review event to its Check Run conclusion."""
    norm = str(event or "COMMENT").strip().upper()
    if norm not in VERDICT_TO_CONCLUSION:
        raise ValueError(f"Unsupported review event '{event}'.")
    return VERDICT_TO_CONCLUSION[norm]


def compute_review_verdict(
    findings: Sequence[ReviewFinding],
    *,
    block_on: str = "none",
    allow_approve: bool = False,
    summary: str = "",
) -> ReviewVerdict:
    """Compute the PR Review API event and Check Run conclusion from findings and policy."""
    total = len(findings)
    if block_on not in ALLOWED_BLOCK_ON:
        raise ReviewConfigError(f"Invalid 'block_on' policy: '{block_on}'.")
    blocking = 0
    if block_on != "none":
        threshold = SEVERITY_RANK[block_on]
        blocking = sum(1 for f in findings if SEVERITY_RANK.get(f.severity, 0) >= threshold)
    if blocking > 0:
        event = "REQUEST_CHANGES"
    elif block_on != "none" and allow_approve:
        event = "APPROVE"
    else:
        event = "COMMENT"
    return ReviewVerdict(
        event=event,
        conclusion=VERDICT_TO_CONCLUSION[event],
        blocking_count=blocking,
        total_count=total,
        summary=summary,
    )


def _dedup_and_cap_comments(
    inline_raw: Sequence[Mapping[str, Any]],
    cap: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    comments: List[Dict[str, Any]] = []
    demoted: List[Dict[str, Any]] = []
    seen_fps: set[str] = set()
    for item in inline_raw:
        fp = compute_finding_fingerprint(item["path"], item["title"] or item["body"], item["side"])
        if fp in seen_fps:
            demoted.append({**dict(item), "demote_reason": "duplicate_fingerprint"})
            continue
        if len(comments) >= cap:
            demoted.append({**dict(item), "fingerprint": fp, "demote_reason": "max_comments_cap"})
            continue
        seen_fps.add(fp)
        heading = f"**[{item['severity'].upper()}] {item['title']}**" if item["title"] else f"**[{item['severity'].upper()}]**"
        body = f"{heading}\n\n{item['body']}\n\n{format_fingerprint_marker(fp)}".strip()
        comments.append({
            "path": item["path"],
            "line": item["line"],
            "side": item["side"],
            "body": redact_secrets(body),
            "fingerprint": fp,
        })
    return comments, demoted


def compose_review_payload(
    findings: Sequence[ReviewFinding],
    mapped_diff: MappedDiff,
    *,
    summary: str = "",
    max_comments: int = 15,
    allow_snap_distance: int = 0,
) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Anchor findings, deduplicate fingerprints, enforce cap, and demote overflow to body."""
    cap = max(1, min(int(max_comments), MAX_COMMENTS_LIMIT))
    raw_items = [f.to_dict() for f in findings]
    inline_raw, demoted = filter_and_anchor_findings(
        raw_items, mapped_diff, allow_snap_distance=allow_snap_distance,
    )
    comments, extra_demoted = _dedup_and_cap_comments(inline_raw, cap)
    demoted.extend(extra_demoted)

    body_parts = [redact_secrets(summary.strip())] if summary.strip() else []
    if demoted:
        lines = ["", "### Additional findings (unanchored, duplicate, or over inline cap)"]
        for item in demoted:
            loc = f"{item.get('path', '?')}:{item.get('line', '?')}"
            sev = str(item.get("severity") or "minor").upper()
            title = redact_secrets(str(item.get("title") or "").strip())
            detail = redact_secrets(str(item.get("body") or "").strip())
            lines.append(f"- **[{sev}] `{loc}`** — {title}: {detail}")
        body_parts.append("\n".join(lines))
    return "\n".join(body_parts).strip(), comments, demoted


def normalize_github_login(login: str) -> str:
    """Normalize a GitHub login for bot comparison (lowercase, strip optional ``[bot]``)."""
    clean = str(login or "").strip().lower()
    return clean[:-5] if clean.endswith("[bot]") else clean


def actor_matches(
    expected_login: str,
    author_login: str,
    *,
    expected_type: str = "",
    author_type: str = "",
) -> bool:
    """Return True iff the comment author matches the authenticated bot actor.

    Never equates a ``User`` account with a ``Bot`` account sharing the same base login
    (e.g. ``sample-app`` [User] must not match ``sample-app[bot]`` [Bot]).
    """
    exp_raw = str(expected_login or "").strip().lower()
    auth_raw = str(author_login or "").strip().lower()
    if not exp_raw or not auth_raw:
        return False
    exp_kind = str(expected_type or "").strip().lower()
    auth_kind = str(author_type or "").strip().lower()
    if exp_raw.endswith("[bot]"):
        # GraphQL's root `viewer` field has static return type `User!`, so GitHub App
        # installation tokens report `{"login": "app[bot]", "__typename": "User"}`.
        exp_kind = "bot"
    if auth_kind == "user" and exp_kind == "bot":
        return False
    if exp_kind and auth_kind and exp_kind != auth_kind:
        return False
    if auth_raw == exp_raw:
        return True
    exp_base = normalize_github_login(exp_raw)
    auth_base = normalize_github_login(auth_raw)
    if auth_base != exp_base:
        return False
    if auth_kind == "bot":
        return True
    if not auth_kind and exp_raw.endswith("[bot]"):
        return True
    return False


def extract_thread_root_comment_with_type(thread: Mapping[str, Any]) -> Tuple[str, str, str]:
    """Extract ``(author_login, author_type, body)`` from GraphQL nested or flat thread dicts."""
    comments = thread.get("comments")
    nodes = comments.get("nodes") if isinstance(comments, Mapping) else None
    if isinstance(nodes, list) and nodes and isinstance(nodes[0], Mapping):
        root = nodes[0]
        author_obj = root.get("author")
        if isinstance(author_obj, Mapping):
            return (
                str(author_obj.get("login") or "").strip(),
                str(author_obj.get("__typename") or author_obj.get("type") or "").strip(),
                str(root.get("body") or ""),
            )
        return "", "", str(root.get("body") or "")
    raw_author = thread.get("author")
    if isinstance(raw_author, Mapping):
        return (
            str(raw_author.get("login") or "").strip(),
            str(raw_author.get("__typename") or raw_author.get("type") or "").strip(),
            str(thread.get("body") or ""),
        )
    return str(raw_author or "").strip(), str(thread.get("author_type") or "").strip(), str(thread.get("body") or "")


def extract_thread_root_comment(thread: Mapping[str, Any]) -> Tuple[str, str]:
    """Extract ``(author_login, body)`` from either GraphQL nested shape or flat dict."""
    author, _, body = extract_thread_root_comment_with_type(thread)
    return author, body


def find_threads_to_resolve(
    threads: Sequence[Mapping[str, Any]],
    current_fingerprints: Sequence[str],
    *,
    bot_login: str,
    bot_type: str = "",
) -> List[Dict[str, str]]:
    """Identify unresolved threads authored by ``bot_login`` whose fingerprint disappeared."""
    if not normalize_github_login(bot_login):
        raise ValueError("bot_login is required to safely match Automatos-owned review threads.")
    active_fps = set(current_fingerprints)
    to_resolve: List[Dict[str, str]] = []
    for thread in threads:
        if thread.get("isResolved") is True:
            continue
        tid = str(thread.get("id") or "").strip()
        author, author_type, body = extract_thread_root_comment_with_type(thread)
        if not actor_matches(bot_login, author, expected_type=bot_type, author_type=author_type):
            continue
        fp = extract_fingerprint_marker(body)
        if tid and fp and fp not in active_fps:
            to_resolve.append({"thread_id": tid, "fingerprint": fp})
    return to_resolve
