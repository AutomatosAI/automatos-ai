"""What a Mission keeps of its last check, the one that reads its steps' outputs against each other.

``passed`` is True or False when the check ran, and None when it could not: a check that did not run is recorded as
not checked, never as passed. The Mission completes either way.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    from modules.coordination.verification import ConsistencyResult

NOT_CHECKED = "not checked"


def in_a_word(result: Optional["ConsistencyResult"]) -> str:
    """The check's outcome for the log: "pass", "issues", or "not checked" when it did not run."""
    if result is None or result.passed is None:
        return NOT_CHECKED
    return "pass" if result.passed else "issues"


def for_the_summary(result: "ConsistencyResult") -> Dict[str, Any]:
    """The check as the Mission's output summary keeps it."""
    return {
        "passed": result.passed,
        "score": result.score,
        "reasoning": result.reasoning,
        "issues": [
            {"task_ids": issue.task_ids, "description": issue.description, "severity": issue.severity}
            for issue in result.issues
        ],
    }


__all__ = ["NOT_CHECKED", "for_the_summary", "in_a_word"]
