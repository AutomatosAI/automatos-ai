"""PRD-299 wave 4 (playbooks): what a server key reads of a Playbook's run analyses, stored or fresh.

A run's analysis (``core.services.playbook_learning_service``) finds patterns in the run and suggests changes; its
quality assessment (``core.services.playbook_quality_service``) scores the run and lists its bottlenecks. Both are
stored on the Playbook (``learning_data``, ``quality_score``), and a pattern or a bottleneck that records a failure
quotes the run's stored error text, as does a suggestion made from one. On a server key's turn (PRD 5.4):

- **R1**: a failure pattern's description, a suggestion's reason that quotes one, and a failed step's bottleneck
  read ``FAILED`` in place of the stored text. A text is kept only when it is one of the analysis's own sentences
  that quote no error (``_OWN_SENTENCES``); any other reads ``FAILED``, so a text the analysis words differently
  later is never given unread;
- **R5**: each pattern, suggestion, bottleneck, set of metrics and score is given by the names listed here only;
- no agent is named (R2): a pattern or a bottleneck gives a step's agent id alone.

Pure: each function returns a new value built from the one it is given. Every other turn reads the analysis as
stored.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping

FAILED = "This run, or this step, failed; the details are in the run's record."
FAILURE_TYPES = frozenset({"failure", "step_failure", "failed_step"})
PATTERN_FIELDS = ("type", "description", "severity", "step", "step_index", "agent_id", "duration_ms", "retries",
                  "parameter")
SUGGESTION_FIELDS = ("type", "description", "step_index", "reason", "priority")
BOTTLENECK_FIELDS = ("type", "step_index", "duration_ms", "agent_id", "retries", "description")
METRIC_FIELDS = ("total_duration_ms", "success_rate", "total_retries", "error_count", "total_steps",
                 "successful_steps")
STEP_DURATION_FIELDS = ("step_index", "duration_ms", "status")
BREAKDOWN_FIELDS = ("completeness", "accuracy", "efficiency", "reliability", "cost")
LEARNING_FIELDS = ("execution_id", "analyzed_at")
QUALITY_FIELDS = ("execution_id", "assessed_at", "quality_score", "grade")
# The analysis's own sentences that quote no error: a slow step, an empty output, retries, a missing input, and the
# suggestions made from them.
_OWN_SENTENCES = tuple(re.compile(pattern) for pattern in (
    r"Step \d+ took \d+(\.\d+)?s( \(>30s threshold\))?",
    r"Step \d+ completed but produced no output",
    r"Step \d+ required \d+ retries( before completing)?",
    r"Required input '[^']{1,200}' was missing or null",
    r"Consider rewriting the prompt for step \d+ to handle the error case",
    r"Consider upgrading the model for step \d+ to improve reliability",
    r"Simplify the prompt for step \d+ to reduce execution time",
    r"Add explicit output format instructions to step \d+",
    r"Step \d+ needs \d+ retries - consider a more capable model",
    r"Add validation tools to step \d+ to reduce retry needs",
    r"Review all step prompts for robustness against edge cases",
))


def _own(text: Any) -> bool:
    return isinstance(text, str) and any(sentence.fullmatch(text) for sentence in _OWN_SENTENCES)


def _picked(entry: Mapping[str, Any], fields: Iterable[str]) -> Dict[str, Any]:
    return {field: entry[field] for field in fields if field in entry}


def _said(text: Any) -> Any:
    """``text`` when it is one of the analysis's own sentences; ``FAILED`` otherwise (and nothing for nothing)."""
    if text is None:
        return None
    return text if _own(text) else FAILED


def pattern_as_a_key_reads(pattern: Mapping[str, Any]) -> Dict[str, Any]:
    seen = _picked(pattern, PATTERN_FIELDS)
    if "description" in seen:
        seen["description"] = FAILED if pattern.get("type") in FAILURE_TYPES else _said(seen["description"])
    return seen


def suggestion_as_a_key_reads(suggestion: Mapping[str, Any]) -> Dict[str, Any]:
    seen = _picked(suggestion, SUGGESTION_FIELDS)
    for field in ("description", "reason"):
        if field in seen:
            seen[field] = _said(seen[field])
    return seen


def bottleneck_as_a_key_reads(bottleneck: Mapping[str, Any]) -> Dict[str, Any]:
    seen = _picked(bottleneck, BOTTLENECK_FIELDS)
    if "description" in seen:
        seen["description"] = FAILED if bottleneck.get("type") in FAILURE_TYPES else _said(seen["description"])
    return seen


def _each(entries: Any, view: Any) -> List[Dict[str, Any]]:
    return [view(entry) for entry in entries if isinstance(entry, Mapping)] if isinstance(entries, list) else []


def metrics_as_a_key_reads(metrics: Any) -> Any:
    """A run's performance metrics by their listed names, each step's duration too; None for none."""
    if not isinstance(metrics, Mapping):
        return None
    seen = _picked(metrics, METRIC_FIELDS)
    if isinstance(metrics.get("step_durations"), list):
        seen["step_durations"] = [_picked(step, STEP_DURATION_FIELDS) for step in metrics["step_durations"]
                                  if isinstance(step, Mapping)]
    return seen


def learning_as_a_key_reads(learning: Mapping[str, Any]) -> Dict[str, Any]:
    """A fresh analysis (``analyze_execution``'s answer) as a key reads it."""
    return {**_picked(learning, LEARNING_FIELDS),
            "patterns": _each(learning.get("patterns"), pattern_as_a_key_reads),
            "suggestions": _each(learning.get("suggestions"), suggestion_as_a_key_reads),
            "performance_metrics": metrics_as_a_key_reads(learning.get("performance_metrics"))}


def quality_as_a_key_reads(quality: Mapping[str, Any]) -> Dict[str, Any]:
    """A fresh assessment (``assess_quality``'s answer) as a key reads it."""
    breakdown = quality.get("breakdown") if isinstance(quality.get("breakdown"), Mapping) else {}
    return {**_picked(quality, QUALITY_FIELDS), "breakdown": _picked(breakdown, BREAKDOWN_FIELDS),
            "bottlenecks": _each(quality.get("bottlenecks"), bottleneck_as_a_key_reads)}


def stored_as_a_key_reads(stored: Mapping[str, Any]) -> Dict[str, Any]:
    """A Playbook's stored learning (``services.playbook_stats.stored_learning``) as a key reads it."""
    return {**stored, "suggestions": _each(stored.get("suggestions"), suggestion_as_a_key_reads),
            "patterns": _each(stored.get("patterns"), pattern_as_a_key_reads),
            "performance_metrics": metrics_as_a_key_reads(stored.get("performance_metrics"))}


__all__ = ["FAILED", "FAILURE_TYPES", "bottleneck_as_a_key_reads", "learning_as_a_key_reads",
           "metrics_as_a_key_reads", "pattern_as_a_key_reads", "quality_as_a_key_reads", "stored_as_a_key_reads",
           "suggestion_as_a_key_reads"]
