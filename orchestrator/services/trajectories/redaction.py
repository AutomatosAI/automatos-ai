"""PRD-328 D3: Always-on key-aware secret scrubber + configurable PII scrubber."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Tuple

from core.monitoring.secret_scrubber import redact_context_value, redact_log_secrets

MAX_WALK_DEPTH = 64
_CHUNK_SIZE = 65_536
_CHUNK_OVERLAP = 256

REDACTED_EMAIL = "[REDACTED_EMAIL]"
REDACTED_PHONE = "[REDACTED_PHONE]"
REDACTED_IP = "[REDACTED_IP]"

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,190}\.[A-Za-z]{2,24}\b")
_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9._-])(?:\+\d{1,3}[\s.-](?:\(\d{2,4}\)|\d{2,4})[\s.-]\d{3,4}(?:[\s.-]?\d{3,4})?|(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4})(?![A-Za-z0-9._-])"
)
_IPV4_RE = re.compile(
    r"(?<![0-9.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![0-9.])"
)
_IPV6_RE = re.compile(
    r"(?<![A-Fa-f0-9:])(?:[A-Fa-f0-9]{1,4}:){3,7}[A-Fa-f0-9]{1,4}(?![A-Fa-f0-9:])"
)
_SAFE_IPS = frozenset({"127.0.0.1", "0.0.0.0"})


def _redact_pii_text(text: str) -> str:
    out = _EMAIL_RE.sub(REDACTED_EMAIL, text)
    out = _PHONE_RE.sub(REDACTED_PHONE, out)
    out = _IPV4_RE.sub(lambda m: m.group(0) if m.group(0) in _SAFE_IPS else REDACTED_IP, out)
    return _IPV6_RE.sub(REDACTED_IP, out)


def scrub_text_bounded(text: str, *, redact_pii: bool = True) -> str:
    """Apply secret scrubbing (always) and optional PII scrubbing in 64 KiB chunks."""
    if not text:
        return text
    if len(text) <= _CHUNK_SIZE:
        out = redact_log_secrets(text)
        return _redact_pii_text(out) if redact_pii else out

    parts: List[str] = []
    pos = 0
    total = len(text)
    while pos < total:
        end = min(total, pos + _CHUNK_SIZE)
        if pos > 0 and parts:
            tail = parts[-1][-_CHUNK_OVERLAP:]
            parts[-1] = parts[-1][: -len(tail)] if tail else parts[-1]
            window = tail + text[pos:end]
        else:
            window = text[pos:end]
        scrubbed = redact_log_secrets(window)
        parts.append(_redact_pii_text(scrubbed) if redact_pii else scrubbed)
        pos = end
    return "".join(parts)


def _scrub_scalar_for_key(key: str, value: str, *, redact_pii: bool) -> str:
    out = redact_context_value(key, value)
    if out != value:
        return out
    return scrub_text_bounded(value, redact_pii=redact_pii)


def _push_dict(
    stack: List[Tuple[Any, Any, Any, int, str]],
    item: Dict[Any, Any],
    depth: int,
    *,
    redact_pii: bool,
) -> Dict[str, Any]:
    out_dict: Dict[str, Any] = {}
    entries: List[Tuple[str, str, Any]] = []
    for raw_k, raw_v in item.items():
        k_str = str(raw_k)
        scrubbed_k = scrub_text_bounded(k_str, redact_pii=redact_pii)
        out_dict[scrubbed_k] = None
        entries.append((scrubbed_k, k_str, raw_v))
    for scrubbed_k, k_str, raw_v in reversed(entries):
        stack.append((out_dict, scrubbed_k, raw_v, depth + 1, k_str))
    return out_dict


def _push_list(
    stack: List[Tuple[Any, Any, Any, int, str]],
    item: List[Any],
    depth: int,
    key_hint: str,
) -> List[Any]:
    out_list: List[Any] = [None] * len(item)
    for idx in range(len(item) - 1, -1, -1):
        stack.append((out_list, idx, item[idx], depth + 1, key_hint))
    return out_list


def redact_json_value(value: Any, *, redact_pii: bool = True, max_depth: int = MAX_WALK_DEPTH) -> Any:
    """Iteratively scrub any parsed JSON structure (depth-bounded, key-aware)."""
    if isinstance(value, str):
        return scrub_text_bounded(value, redact_pii=redact_pii)
    if not isinstance(value, (dict, list)):
        return value

    root_container: List[Any] = [None]
    stack: List[Tuple[Any, Any, Any, int, str]] = [(root_container, 0, value, 0, "")]

    while stack:
        container, slot, item, depth, key_hint = stack.pop()
        if isinstance(item, str):
            container[slot] = (
                _scrub_scalar_for_key(key_hint, item, redact_pii=redact_pii)
                if key_hint
                else scrub_text_bounded(item, redact_pii=redact_pii)
            )
        elif isinstance(item, dict):
            container[slot] = (
                "[TRUNCATED_MAX_DEPTH]" if depth >= max_depth else _push_dict(stack, item, depth, redact_pii=redact_pii)
            )
        elif isinstance(item, list):
            container[slot] = (
                "[TRUNCATED_MAX_DEPTH]" if depth >= max_depth else _push_list(stack, item, depth, key_hint)
            )
        else:
            container[slot] = item

    return root_container[0]


def redact_jsonl_lines(lines: Iterable[str], *, redact_pii: bool = True) -> List[str]:
    """Parse each JSONL line, iteratively scrub keys/values, and re-scrub serialized output."""
    cleaned: List[str] = []
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            cleaned.append(scrub_text_bounded(stripped, redact_pii=redact_pii))
            continue
        scrubbed_obj = redact_json_value(parsed, redact_pii=redact_pii)
        serialized = json.dumps(scrubbed_obj, separators=(",", ":"), ensure_ascii=False)
        cleaned.append(scrub_text_bounded(serialized, redact_pii=redact_pii))
    return cleaned
