"""Reading a stored prompt's history (PRD-294 §4.4): two versions compared, and its record of changes.

**Compare** answers two versions' texts and a line diff: each line ``same``, ``removed`` (in the base
only) or ``added`` (in the other only), in reading order. Any two versions of one prompt; by default
the live version is the base and the newest draft the other. Python's ``difflib`` makes the diff.

**Changes** are the prompt's ``system_prompt_changes`` rows, newest first: what was made live, what it
replaced, the action, the reason, who (``users.id``; None is the system) and when.
"""
from __future__ import annotations

from difflib import SequenceMatcher
from itertools import chain
from typing import Iterable, List, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.system_prompts import VERSION_DRAFT, SystemPromptChange, SystemPromptVersion
from core.services.prompt_versions import (
    NOT_FOUND,
    PromptChangeRefused,
    find_prompt,
    find_version,
    live_version,
)

SAME, ADDED, REMOVED = "same", "added", "removed"
NOTHING_TO_COMPARE = "There is no live version and draft to compare: choose the two versions."


def line_diff(base: str, other: str) -> Tuple[Tuple[str, str], ...]:
    """``(kind, line)`` pairs that turn ``base`` into ``other``, line by line."""
    old, new = base.splitlines(), other.splitlines()

    def _lines(tag: str, i1: int, i2: int, j1: int, j2: int) -> Iterable[Tuple[str, str]]:
        if tag == "equal":
            return ((SAME, line) for line in old[i1:i2])
        return chain(((REMOVED, line) for line in old[i1:i2]), ((ADDED, line) for line in new[j1:j2]))

    opcodes = SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes()
    return tuple(chain.from_iterable(_lines(*opcode) for opcode in opcodes))


def _newest_draft(db: Session, prompt_id: UUID) -> Optional[SystemPromptVersion]:
    return (db.query(SystemPromptVersion)
            .filter(SystemPromptVersion.prompt_id == prompt_id, SystemPromptVersion.status == VERSION_DRAFT)
            .order_by(SystemPromptVersion.version_number.desc())
            .first())


def versions_to_compare(db: Session, prompt_id: UUID, base_id: Optional[UUID],
                        other_id: Optional[UUID]) -> Tuple[SystemPromptVersion, SystemPromptVersion]:
    """The two versions named, each defaulting to the live version (base) and the newest draft (other)."""
    find_prompt(db, prompt_id)
    base = find_version(db, prompt_id, base_id) if base_id else live_version(db, prompt_id)
    other = find_version(db, prompt_id, other_id) if other_id else _newest_draft(db, prompt_id)
    if base is None or other is None:
        raise PromptChangeRefused(NOT_FOUND, NOTHING_TO_COMPARE)
    return base, other


def changes_of(db: Session, prompt_id: UUID) -> List[SystemPromptChange]:
    """The prompt's changes, newest first."""
    find_prompt(db, prompt_id)
    return (db.query(SystemPromptChange)
            .filter(SystemPromptChange.prompt_id == prompt_id)
            .order_by(SystemPromptChange.made_at.desc(), SystemPromptChange.to_version.desc())
            .all())


__all__ = ["ADDED", "REMOVED", "SAME", "changes_of", "line_diff", "versions_to_compare"]
