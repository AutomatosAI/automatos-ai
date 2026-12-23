"""Whether two memories say the same thing, or one replaces the other (#1438, #2119).

The hourly clean-up deletes on these answers, so each errs one way: a pair the rules cannot
place is neither, and both memories stay. A stale fact is left rather than a true one deleted.

Pure word rules, no model and no database. Articles are ignored throughout.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Iterable, List, Optional, Set, Tuple

# Contractions are read as their words, so "isn't open" is "is not open".
_CONTRACTIONS = tuple((re.compile(pattern, re.IGNORECASE), spelled) for pattern, spelled in (
    (r"\bcan['\u2019]t\b|\bcannot\b", "can not"), (r"\bwon['\u2019]t\b", "will not"), (r"n['\u2019]t\b", " not"),
    (r"\bi['\u2019]m\b", "I am"), (r"['\u2019]re\b", " are"), (r"['\u2019]ve\b", " have"), (r"['\u2019]ll\b", " will")))
# A price or a time is one word: "12.50", "9:30am", and "1,200" is "1200".
_WORD = re.compile(r"\d+(?:[.:]\d+)+[^\W_]*|[^\W_]+")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_INITIALS = re.compile(r"\b(?:[A-Za-z]\.){2,}")  # "U.K." is "UK"

_ARTICLES = frozenset({"the", "a", "an"})
_NEGATIONS = frozenset({"not", "no", "never"})
# What a negation brings with it and adds nothing else: "does not", "is no longer", "not … any more".
_WITH_A_NEGATION = _NEGATIONS | {"do", "does", "did", "longer", "any", "more", "anymore", "now"}
# Words that add nothing to the value beside them.
_FILLERS = frozenset({"now", "currently", "still", "instead", "please", "today"})
# Words that narrow a fact or add a second one: "30 kg for freight", "except to Acme", "and York".
_NARROWS = frozenset({
    "for", "to", "from", "at", "with", "by", "of", "about", "in", "on", "and", "or", "but", "except", "excluding",
    "including", "unless", "only", "if", "when", "where", "until", "during", "after", "before", "while", "without",
    "than", "over", "under"})
_MONTHS = frozenset({"january", "february", "march", "april", "may", "june", "july", "august", "september",
                     "october", "november", "december"})
_DAYS = frozenset({"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"})
_DATES = _MONTHS | _DAYS | {f"{day}s" for day in _DAYS}
# What stands before the first of these is what the sentence is about: "the contact at Acme is …".
_LINKING = frozenset({"is", "are", "was", "were", "has", "have", "had"})
_MODALS = frozenset({"can", "could", "will", "would", "must", "should", "may", "might"})
_AUXILIARIES = _LINKING | _MODALS | {"do", "does", "did"}
# One of these opens a part of the sentence that says which one, or when: "users who …", "when it …".
_WHICH = frozenset({"who", "whom", "whose", "that", "which", "when", "where", "if", "unless", "while",
                    "because", "since", "until", "although", "though"})
# What follows one of these is a value: "is Dana Ruiz", "prefers email", "uses Slack".
_GIVES = _LINKING | {"prefers", "prefer", "likes", "wants", "want", "uses", "use", "needs", "need",
                     "costs", "cost", "takes", "take", "called", "named"}
# So is a number, a date or a common word after one of these: "at 4pm", "on Friday", "March 1st".
_PLACES = _MONTHS | {"at", "on", "in", "by", "every", "until", "within", "to", "for", "of", "from", "than"}
_POSSESSIVES = frozenset({"our", "their", "his", "her", "its", "my", "your"})


def _telling(text: str) -> List[str]:
    """The words of ``text`` as written, articles left out. An "A" inside the text is a name ("plan A")."""
    for pattern, spelled in _CONTRACTIONS:
        text = pattern.sub(spelled, text)
    text = _INITIALS.sub(lambda m: m.group().replace(".", "") + " ", text)
    words = _WORD.findall(_THOUSANDS.sub("", text))
    return [word for i, word in enumerate(words) if word.lower() not in _ARTICLES or (i and word == "A")]


def _lowered(words: List[str]) -> List[str]:
    return [word.lower() for word in words]


def _changes(a: List[str], b: List[str]) -> List[Tuple[str, int, int, int, int]]:
    return [op for op in SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op[0] != "equal"]


def _added(shorter: List[str], longer: List[str]) -> Optional[Set[str]]:
    """The words ``longer`` adds, when it holds all of ``shorter``'s in their order; else None."""
    if len(shorter) > len(longer):
        return None
    changes = _changes(shorter, longer)
    if any(op[0] != "insert" for op in changes):
        return None
    return {word for _, _, _, start, end in changes for word in longer[start:end]}


def _has_number(words: Iterable[str]) -> bool:
    return any(c.isdigit() for word in words for c in word)


def _all_short(words: Iterable[str]) -> bool:
    return all(len(word) <= 2 for word in words)


def says_all(text: str, other: str) -> bool:
    """``text`` holds every word ``other`` does, in order, a "now" or "please" aside: nothing goes
    when ``other`` does."""
    held, others = ([w for w in _lowered(_telling(t)) if w not in _FILLERS] for t in (text, other))
    return _added(others, held) is not None


def restates(a: str, b: str) -> bool:
    """One text is the other said again: it adds no number, no negation, and nothing that narrows it."""
    shorter, longer = sorted((_lowered(_telling(a)), _lowered(_telling(b))), key=len)
    added = _added(shorter, longer)
    return added is not None and not added & (_NEGATIONS | _NARROWS) and not _has_number(added)


def _stem(word: str) -> str:
    """ "uses" and "use" alike, enough to compare "uses Slack" with "does not use Slack"."""
    return next((word[:-len(end)] for end in ("es", "s", "e") if word.endswith(end)), word)


def _negates_the_whole(words: List[str], at: int) -> bool:
    """The negation at ``at`` is of what the sentence says ("does not use Slack", "no longer uses
    Slack"), not of which one it is about: "users who no longer pay can post", "customers not on a
    plan pay by card"."""
    if at == 0:
        return True
    after = [word for word in words[at + 1:] if word not in _WITH_A_NEGATION]
    if set(words[:at]) & _WHICH or set(after) & (_LINKING | _MODALS):
        return False
    return words[at - 1] in _AUXILIARIES or bool(after and after[0] not in _NARROWS)


def only_negated(a: str, b: str) -> bool:
    """One text is the other with a negation and nothing else: "uses Slack", "does not use Slack"."""
    shorter, longer = sorted((_lowered(_telling(a)), _lowered(_telling(b))), key=len)
    if not set(longer) & _NEGATIONS:
        return False
    if not all(_negates_the_whole(longer, at) for at, word in enumerate(longer) if word in _NEGATIONS):
        return False
    added = _added([_stem(w) for w in shorter], [_stem(w) for w in longer])
    return bool(added) and bool(added & {_stem(w) for w in _NEGATIONS}) and added <= {_stem(w) for w in _WITH_A_NEGATION}


def _gives_a_name(words: List[str], at: int) -> bool:
    """The "in" at ``at`` gives the name after it: "keep invoicing in Xero", "answers written in
    French"; not "the meeting in Leeds", which is about that one, nor "Dana is in Leeds", which
    leaves "Dana is in HR" true."""
    if words[at] != "in" or not at:
        return False
    verb, before = words[at - 1], words[at - 2] if at > 1 else ""
    return ((verb.endswith("ing") and before in _GIVES | {"keep", "start", "stop"})
            or (verb.endswith(("ed", "en")) and at > 2))


def _is_value(written: List[str], start: int, end: int) -> bool:
    """The words from ``start`` are a value the sentence gives, not what or whom it is about."""
    words = _lowered(written)
    owner = end < len(words) and words[end] == "s"  # "Bloom's" is split into "bloom", "s"
    before_the_verb = next((start < i for i, word in enumerate(words) if word in _LINKING), False)
    at = start - 1
    while at >= 0 and words[at] in _FILLERS | _POSSESSIVES:
        at -= 1
    if at < 0 or owner or before_the_verb:
        return False
    if words[at] in _GIVES:
        return True
    if written[start][0].isupper() and words[start] not in _DATES:  # a name: "invoicing in Xero" only
        return _gives_a_name(words, at)
    return words[at] in _PLACES and at >= 2  # "Deliveries on Monday …" is about Monday's


def one_value_replaced(a: str, b: str) -> bool:
    """The texts are one sentence with a different value in one place, and nothing that narrows
    either: "is the staging cluster" and "is the production cluster now"."""
    wa, wb = _telling(a), _telling(b)
    changes = _changes(_lowered(wa), _lowered(wb))
    slots = [op for op in changes if op[0] == "replace"]
    if len(slots) != 1:
        return False
    _, i1, i2, j1, j2 = slots[0]
    beside = {word.lower() for op in changes if op[0] != "replace" for word in wa[op[1]:op[2]] + wb[op[3]:op[4]]}
    old, new = ([w for w in _lowered(side) if w not in _FILLERS] for side in (wa[i1:i2], wb[j1:j2]))
    if beside - _FILLERS or set(old + new) & (_NARROWS | _NEGATIONS):
        return False
    # "is 12 kg" and "is strictly enforced", "is open" and "is a listed building" are two facts, not one value
    if len(old) != len(new) or _has_number(old) != _has_number(new):
        return False
    # nor are "uses AI" and "uses Xero"; "UK" and "EU" are
    if not _has_number(old) and _all_short(old) != _all_short(new):
        return False
    return _is_value(wa, i1, i2) and _is_value(wb, j1, j2)


__all__ = ["one_value_replaced", "only_negated", "restates", "says_all"]
