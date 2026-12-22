"""platform_list_dashboard_sources with ``app`` and ``search``: which of the app's read actions a search finds. Pure.

PRD-300 (14 Dec 2026): Auto searched a calendar app's read actions for "events", and the search wanted every word in
the action's NAME, so ``…_FIND_EVENT`` did not match; the answer said no read action matched, and Auto told the
owner the app had no action that lists events. Now a search finds what a person would mean:

* **A word matches** an action when it is in the action's own name (after the app's name, ``own_part``; as part of
  it, as before, or as a whole word when it is shorter than ``MIN_PART_CHARS``, so ``as`` never matches every name
  holding an A), or is one of the words of its display name or of its description (the action cache's
  ``display_name`` and ``description``); without regard to case. A plural matches its singular and the reverse
  (``events`` ~ ``event``, ``categories`` ~ ``category``, ``boxes`` ~ ``box``: ``word_forms``).
* **Rank**: the actions that match every word first, then those that match some, by how many; each group in the
  order given (the action cache's name order), so a page and the next one read on from the same order.
* **Nothing matched**: ``Found.everything`` is true and the names are all the app's read actions. The answer lists
  them with a sentence that says so, so a model never reads "no match" as "no such action".

The one action a search names whole (``ACME_LIST_ORDERS``) is not this module's: the listing answers it as it always
did. ``short_what`` gives an action's description as one short line, so a listed action says what it reads.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, FrozenSet, Optional, Sequence, Tuple

from services.dashboards.feeds.read_rule import own_words

SEARCH_SPLIT = re.compile(r"[\s_\-]+")
TEXT_WORD = re.compile(r"[^\W_]+")      # a run of letters and digits
WHAT_SHORT_CHARS = 120                  # an action's description in a list: its first line, cut to this length
ELLIPSIS = "…"
PLURAL_S, PLURAL_ES, PLURAL_IES, SINGULAR_Y = "S", "ES", "IES", "Y"
ES_ENDINGS = ("SS", "SH", "CH", "X", "Z")   # a singular ending that takes -es (box, boxes)
MIN_PART_CHARS = 3      # a form shorter than this matches a name only as a whole word, and is never made a singular


@dataclass(frozen=True)
class ActionText:
    """One read action of an app as a search reads it: its name, display name and description."""

    name: str
    label: str = ""
    what: str = ""


@dataclass(frozen=True)
class Found:
    """What a search found: the names in rank order, how many of them match every word, and whether nothing
    matched so ``names`` are all the read actions."""

    names: Tuple[str, ...]
    every: int
    everything: bool = False


def search_words(search: Optional[str]) -> Tuple[str, ...]:
    """The words of ``search``, upper-cased as action names are, split at spaces, underscores and hyphens."""
    if not search:
        return ()
    return tuple(word for word in SEARCH_SPLIT.split(search.upper()) if word)


def own_part(name: str, app: str) -> str:
    """An action's name without its app's name in front (``SHOP_LIST_ORDERS`` of ``SHOP``: ``LIST_ORDERS``), so a
    search reads the action's own words. The app is taken off as the read rule takes it off (``own_words``)."""
    return "_".join(own_words(name, app)).upper()


def _singulars(word: str) -> Tuple[str, ...]:
    """What ``word`` is the plural of, by the common English endings (none for a word that is no plural)."""
    if word.endswith(PLURAL_IES) and len(word) > len(PLURAL_IES):
        return (word[:-len(PLURAL_IES)] + SINGULAR_Y,)
    if word.endswith(PLURAL_ES) and word[:-len(PLURAL_ES)].endswith(ES_ENDINGS):
        return (word[:-len(PLURAL_ES)], word[:-len(PLURAL_S)])
    if word.endswith(PLURAL_S) and not word.endswith(PLURAL_S * 2) and len(word) > len(PLURAL_S):
        return (word[:-len(PLURAL_S)],)
    return ()


def _plurals(word: str) -> Tuple[str, ...]:
    """The plural of ``word``, by the common English endings."""
    if word.endswith(SINGULAR_Y) and len(word) > 1 and word[-2] not in "AEIOU":
        return (word[:-1] + PLURAL_IES,)
    if word.endswith(ES_ENDINGS):
        return (word + PLURAL_ES,)
    return (word + PLURAL_S,)


def word_forms(word: str) -> FrozenSet[str]:
    """``word`` upper-cased with its singular, or its plural when it is no plural itself: ``EVENTS`` gives EVENTS
    and EVENT; ``EVENT`` gives EVENT and EVENTS. A singular shorter than ``MIN_PART_CHARS`` is not made (``IS``
    gives IS alone, never I)."""
    upper = word.upper()
    singulars = _singulars(upper)
    made = (*singulars, *(() if singulars else _plurals(upper)))
    return frozenset({upper, *(form for form in made if len(form) >= MIN_PART_CHARS)})


def _text_words(text: str) -> FrozenSet[str]:
    """The words of ``text``, upper-cased: runs of letters and digits."""
    return frozenset(TEXT_WORD.findall((text or "").upper()))


def _in_name(form: str, name: str, name_parts: FrozenSet[str]) -> bool:
    """Whether ``form`` is in an action's own name ``name``: as part of it, or, when it is shorter than
    ``MIN_PART_CHARS``, only as one of its whole words ``name_parts`` (``07`` of ``LIST_ITEMS_07``)."""
    return form in name if len(form) >= MIN_PART_CHARS else form in name_parts


def _matched(action: ActionText, words: Sequence[str], app: str) -> int:
    """How many of ``words`` the action matches (module docstring)."""
    name = own_part(action.name, app)
    name_parts = frozenset(name.split("_"))
    said = _text_words(action.label) | _text_words(action.what)
    return sum(1 for word in words
               if any(_in_name(form, name, name_parts) for form in word_forms(word)) or word_forms(word) & said)


def found(actions: Sequence[ActionText], words: Sequence[str], app: str) -> Found:
    """The actions ``words`` find, ranked (module docstring); every action, in its order, when there is no word or
    when nothing matched."""
    names = tuple(action.name for action in actions)
    if not words:
        return Found(names=names, every=len(names))
    counted = [(_matched(action, words, app), index, action.name) for index, action in enumerate(actions)]
    ranked = sorted((item for item in counted if item[0] > 0), key=lambda item: (-item[0], item[1]))
    if not ranked:
        return Found(names=names, every=0, everything=True)
    every = sum(1 for count, _, _ in ranked if count == len(words))
    return Found(names=tuple(name for _, _, name in ranked), every=every)


def short_what(text: Any) -> str:
    """A description as one short line: its first line that holds anything, its spaces made single, cut to
    ``WHAT_SHORT_CHARS`` characters with ``…`` when it was longer."""
    lines = (" ".join(line.split()) for line in str(text or "").splitlines())
    line = next((line for line in lines if line), "")
    if len(line) <= WHAT_SHORT_CHARS:
        return line
    return line[:WHAT_SHORT_CHARS - len(ELLIPSIS)].rstrip() + ELLIPSIS


__all__ = ["ActionText", "Found", "WHAT_SHORT_CHARS", "found", "own_part", "search_words", "short_what",
           "word_forms"]
