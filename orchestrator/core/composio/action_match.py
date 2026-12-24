"""The nearest known action for a name an agent got slightly wrong.

A model often writes an action name that is almost right (``GMAIL_SEND_EMAILS``). When one
known action is close enough it runs instead, so the turn is not lost. An action the
workspace switched off (PRD-318 US-101) takes part in the match and is never the answer: a
near miss of its name is refused as its exact name is. Leaving it out would hand the call to
the runner-up, and a different action would run and report success.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Set

from sqlalchemy import case, func
from sqlalchemy.orm import Session

from core.composio.workspace_action_switches import is_action_disabled
from core.models.composio_cache import ComposioActionCache

# Never suggested, and never chosen in place of the name that was asked for.
DANGEROUS_WORDS = (
    "archive", "delete", "remove", "revoke", "clear", "close", "disable",
    "ban", "kick", "destroy", "drop", "purge", "terminate",
)
MAX_CANDIDATES = 600
MAX_SUGGESTIONS = 10
MIN_NAME_RATIO = 0.7


@dataclass(frozen=True)
class Candidate:
    """One known action, scored against the name that was asked for."""

    name: str
    description: str
    overlap: int
    ratio: float

    @property
    def close_enough(self) -> bool:
        return self.overlap > 0 and self.ratio > MIN_NAME_RATIO


@dataclass(frozen=True)
class ActionMatch:
    """``run`` is the action to use, ``switched_off`` the one the name meant; at most one is set."""

    run: Optional[Candidate] = None
    switched_off: Optional[Candidate] = None
    suggestions: List[Dict[str, str]] = field(default_factory=list)


def _words(text: str) -> Set[str]:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    return set(cleaned.split())


def _score(requested: str, name: str, slug: str, description: str) -> Candidate:
    return Candidate(
        name=name,
        description=description[:160],
        overlap=len(_words(requested) & _words(f"{name} {slug} {description}")),
        ratio=SequenceMatcher(None, requested.lower(), name.lower()).ratio(),
    )


def _known_actions(db: Session, app_name: str, disabled: Set[str]) -> List[Any]:
    """A bounded read. The switched-off actions come first, so the bound never drops one."""
    off_first = case((func.upper(ComposioActionCache.action_name).in_(sorted(disabled)), 0), else_=1)
    return (
        db.query(ComposioActionCache.action_name, ComposioActionCache.action_slug, ComposioActionCache.description)
        .filter(ComposioActionCache.app_name == app_name)
        .order_by(off_first, ComposioActionCache.action_name)
        .limit(MAX_CANDIDATES)
        .all()
    )


def nearest_action(db: Session, app_name: str, requested: str, disabled: Set[str]) -> ActionMatch:
    """Match ``requested`` against the app's known actions, given the workspace's switched-off names."""
    allowed: List[Candidate] = []
    switched_off: List[Candidate] = []
    for name, slug, description in _known_actions(db, app_name, disabled):
        if not name:
            continue
        candidate = _score(requested, str(name), str(slug or ""), str(description or ""))
        if is_action_disabled(disabled, app_name, name, slug):
            switched_off.append(candidate)
        elif not any(word in f"{name} {slug or ''} {description or ''}".lower() for word in DANGEROUS_WORDS):
            allowed.append(candidate)

    allowed.sort(key=lambda c: (-c.overlap, -c.ratio, c.name))
    suggestions = [{"action": c.name, "description": c.description} for c in allowed[:MAX_SUGGESTIONS]]
    best = allowed[0] if allowed and allowed[0].close_enough else None
    # Refused when the switched-off action is what the name would have reached, or is spelled closer to it.
    meant = [
        c for c in switched_off
        if c.close_enough and (best is None or c.ratio >= best.ratio or (c.overlap, c.ratio) >= (best.overlap, best.ratio))
    ]
    if meant:
        return ActionMatch(switched_off=max(meant, key=lambda c: (c.ratio, c.overlap)), suggestions=suggestions)
    return ActionMatch(run=best, suggestions=suggestions)
