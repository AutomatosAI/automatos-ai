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

from sqlalchemy import func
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
SAME_WORD_RATIO = 0.8


@dataclass(frozen=True)
class Candidate:
    """One known action, scored against the name that was asked for."""

    name: str
    description: str
    overlap: int
    ratio: float
    dangerous: bool
    same_verb: bool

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


def _asks_for_verb(app_name: str, requested: str, name: str) -> bool:
    """Whether a word of ``requested`` is the verb of the action ``name``, give or take its spelling.

    The verb is the first word after the app: ``delete`` in ``GMAIL_DELETE_MESSAGE``. Every word asked
    for is tried, since the app's own name may be written another way (``GOOGLE_MAIL_DELETE_MESSAGE``).
    """
    after_app = re.findall(r"[a-z0-9]+", name.lower().removeprefix(app_name.lower()))
    if not after_app:
        return False
    verb = after_app[0]
    return any(
        word.startswith(verb) or SequenceMatcher(None, word, verb).ratio() >= SAME_WORD_RATIO
        for word in re.findall(r"[a-z0-9]+", requested.lower())
    )


def _spelled(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _is_bare_name_of(app_name: str, requested: str, name: str) -> bool:
    """Whether ``requested`` is all of ``name`` but the app in front: ``find_file`` for ``GOOGLEDRIVE_FIND_FILE``.

    Some actions carry their app twice (``ONE_DRIVE_ONEDRIVE_FIND_FILE``). Anything else in front is part of
    the action, so ``message`` is not the bare name of ``GMAIL_GET_MESSAGE``.
    """
    bare, app = _spelled(requested), _spelled(app_name)
    front, found, rest = _spelled(name).rpartition(f"_{bare}")
    if not (bare and found) or rest:
        return False
    return set(front.split("_")) <= {*app.split("_"), app.replace("_", "")}


def _score(app_name: str, requested: str, name: str, slug: str, description: str) -> Candidate:
    known_as = f"{name} {slug} {description}"
    is_bare_name = _is_bare_name_of(app_name, requested, name)
    return Candidate(
        name=name,
        description=description[:160],
        overlap=len(_words(requested) & _words(known_as)),
        # Compared letter by letter, a long app name would make a name that only lacks it look like another.
        ratio=1.0 if is_bare_name else SequenceMatcher(None, requested.lower(), name.lower()).ratio(),
        dangerous=any(word in known_as.lower() for word in DANGEROUS_WORDS),
        same_verb=is_bare_name or _asks_for_verb(app_name, requested, name),
    )


def _is_meant(off: Candidate, best: Optional[Candidate]) -> bool:
    """Whether the name asked for means this switched-off action, not ``best``, the nearest one that is on.

    It does when the call would have reached it had it been on (a dangerous one never is), or when
    it asks for the same verb and is spelled at least as closely: ``DELETE_MESSAGES`` means ``DELETE_MESSAGE``,
    and ``FETCH_MESSAGES`` does not.
    """
    if not off.close_enough:
        return False
    if best is None:
        return off.same_verb or not off.dangerous
    if not off.dangerous and (off.overlap, off.ratio) >= (best.overlap, best.ratio):
        return True
    return off.same_verb and off.ratio >= best.ratio


def _known_actions(db: Session, app_name: str, requested: str, disabled: Set[str]) -> List[Any]:
    """Every switched-off action, and a bounded read of the others: neither can crowd the other out.

    Names that end with the one asked for are read first, so the bound cannot leave out the action a
    name without its app means.
    """
    is_off = func.upper(ComposioActionCache.action_name).in_(sorted(disabled))
    known = db.query(
        ComposioActionCache.action_name, ComposioActionCache.action_slug, ComposioActionCache.description,
    ).filter(ComposioActionCache.app_name == app_name)
    ends_with_it = func.lower(ComposioActionCache.action_name).endswith(f"_{_spelled(requested)}", autoescape=True)
    others = known.filter(~is_off).order_by(
        ends_with_it.desc(), ComposioActionCache.action_name,
    ).limit(MAX_CANDIDATES)
    return [*known.filter(is_off).all(), *others.all()]


def nearest_action(db: Session, app_name: str, requested: str, disabled: Set[str]) -> ActionMatch:
    """Match ``requested`` against the app's known actions, given the workspace's switched-off names."""
    allowed: List[Candidate] = []
    switched_off: List[Candidate] = []
    for name, slug, description in _known_actions(db, app_name, requested, disabled):
        if not name:
            continue
        candidate = _score(app_name, requested, str(name), str(slug or ""), str(description or ""))
        if is_action_disabled(disabled, app_name, name, slug):
            switched_off.append(candidate)
        elif not candidate.dangerous:
            allowed.append(candidate)

    allowed.sort(key=lambda c: (-c.overlap, -c.ratio, c.name))
    suggestions = [{"action": c.name, "description": c.description} for c in allowed[:MAX_SUGGESTIONS]]
    best = allowed[0] if allowed and allowed[0].close_enough else None
    meant = [c for c in switched_off if _is_meant(c, best)]
    if meant:
        return ActionMatch(switched_off=max(meant, key=lambda c: (c.ratio, c.overlap)), suggestions=suggestions)
    return ActionMatch(run=best, suggestions=suggestions)
