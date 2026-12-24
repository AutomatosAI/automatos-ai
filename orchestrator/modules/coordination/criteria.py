"""A step's checks in the one form their readers know: a list of objects.

A plan written by a model, or imported by a person, may give a check as a sentence ("Names the three suppliers").
Every reader asks a check for its ``type`` and ``value``, so a bare sentence broke the step's check, or its prompt.
A sentence is kept as a check of the type ``requirement``, which the judge reads and the fixed checks leave to it.
Anything else that is not an object says nothing a reader could use, and is dropped.
"""
from __future__ import annotations

from typing import Any, Dict, List

IN_WORDS = "requirement"


def as_criteria(raw: Any) -> List[Dict[str, Any]]:
    """``raw``'s checks as objects, in their order; an empty list when there are none."""
    if not isinstance(raw, list):
        return []
    return [{"type": IN_WORDS, "value": check.strip()} if isinstance(check, str) else check
            for check in raw
            if isinstance(check, dict) or (isinstance(check, str) and check.strip())]


__all__ = ["IN_WORDS", "as_criteria"]
