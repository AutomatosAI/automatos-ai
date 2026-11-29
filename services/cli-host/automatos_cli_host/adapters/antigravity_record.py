"""Antigravity session record reader (``transcript_full.jsonl``, PRD-283 D9).

Antigravity CLI writes each conversation's full step log to::

    ~/.gemini/antigravity-cli/brain/<conversationId>/.system_generated/logs/transcript_full.jsonl

Each ``type == "PLANNER_RESPONSE"`` record carries ``model``, ``input_tokens``,
``output_tokens``, ``cache_read_tokens``, and (on final response steps) ``content``.
Sums across records match ``agy --output-format json`` ``usage`` identically.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from .antigravity_plugin import operator_cli_dir

log = logging.getLogger("automatos.cli_host.adapters.antigravity")

TRANSCRIPT_REL = Path(".system_generated") / "logs" / "transcript_full.jsonl"
SCHEMA_DRIFT_NOTE = (
    "Antigravity transcript_full.jsonl contained records but no PLANNER_RESPONSE token counts were parsed — "
    "the CLI transcript schema may have changed; check host logs."
)
_USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def transcript_path(session_id: str, home: Optional[Path] = None) -> Optional[Path]:
    """``~/.gemini/antigravity-cli/brain/<session_id>/.system_generated/logs/transcript_full.jsonl``."""
    if not session_id:
        return None
    return operator_cli_dir(home) / "brain" / session_id / TRANSCRIPT_REL


def _records(path: Path) -> Iterator[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict):
                yield rec


def _num(val: Any) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0
    return int(val) if math.isfinite(val) else 0


def _empty_bucket() -> Dict[str, int]:
    return {k: 0 for k in _USAGE_KEYS}


def read_transcript_usage(path: Path) -> Dict[str, Any]:
    """Sum token counts over ``PLANNER_RESPONSE`` lines of ``transcript_full.jsonl``."""
    totals: Dict[str, Any] = {**_empty_bucket(), "assistant_messages": 0, "model": None,
                              "per_model": {}, "total_tokens": 0}
    per_model: Dict[str, Dict[str, int]] = {}
    try:
        for rec in _records(path):
            if rec.get("type") != "PLANNER_RESPONSE":
                continue
            inp = _num(rec.get("input_tokens"))
            out = _num(rec.get("output_tokens"))
            cache = _num(rec.get("cache_read_tokens"))
            if not (inp or out or cache):
                continue
            model = str(rec.get("model") or "unknown")
            bucket = per_model.setdefault(model, _empty_bucket())
            bucket["input_tokens"] += inp
            bucket["output_tokens"] += out
            bucket["cache_read_input_tokens"] += cache
            totals["input_tokens"] += inp
            totals["output_tokens"] += out
            totals["cache_read_input_tokens"] += cache
            totals["assistant_messages"] += 1
            totals["model"] = model
    except OSError:
        return totals
    totals["per_model"] = per_model
    totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"]
    return totals


def last_planner_text(path: Path) -> Optional[str]:
    """The last non-empty assistant ``content`` on a ``PLANNER_RESPONSE`` step."""
    text: Optional[str] = None
    try:
        for rec in _records(path):
            if rec.get("type") != "PLANNER_RESPONSE":
                continue
            candidate = str(rec.get("content") or "").strip()
            if candidate:
                text = candidate
    except OSError:
        return None
    return text


def detect_schema_drift(path: Path) -> List[str]:
    """Return a drift note if a non-empty transcript has zero parsed token records (PRD-283 D9)."""
    has_records = False
    has_usage = False
    try:
        for rec in _records(path):
            has_records = True
            if rec.get("type") == "PLANNER_RESPONSE" and (
                _num(rec.get("input_tokens")) or _num(rec.get("output_tokens")) or _num(rec.get("cache_read_tokens"))
            ):
                has_usage = True
                break
    except OSError:
        return []
    if has_records and not has_usage:
        log.warning("Antigravity transcript %s had records but no PLANNER_RESPONSE token counts", path)
        return [SCHEMA_DRIFT_NOTE]
    return []


__all__ = [
    "SCHEMA_DRIFT_NOTE", "TRANSCRIPT_REL", "detect_schema_drift",
    "last_planner_text", "read_transcript_usage", "transcript_path",
]
