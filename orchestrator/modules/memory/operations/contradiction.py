"""Contradiction-based consolidation (PRD-159 S4).

The primary memory lifecycle is **consolidation**, not time-decay: near-duplicates
merge into one canonical memory (with provenance), and contradictions are resolved
by recency + confidence (the newer/more-confident fact supersedes; the loser is
archived with a reason) instead of being aged out by the old 15h decay.

These are pure functions over plain memory dicts of the shape returned by the
Mem0 layer — ``{"id", "memory"|"content", "importance", "created_at",
"metadata": {...}}`` — so they unit-test without a DB. The job seam
(``plan_consolidation``) turns a workspace's memories into an actionable plan
(merges / supersessions / promotions) that the caller applies via the memory
service.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Set, Tuple

from core.security.memory_audience import plans_each_audience_apart
from modules.memory.injection_filter import is_standing_rule

# Similarity at/above this is a near-duplicate (merge); a contradiction is high
# subject-overlap with a conflicting value, handled separately.
DEFAULT_DUP_THRESHOLD = 0.82
DEFAULT_SUBJECT_OVERLAP = 0.5


def _text(m: Dict[str, Any]) -> str:
    return str(m.get("memory") or m.get("content") or "").strip()


def _importance(m: Dict[str, Any]) -> float:
    md = m.get("metadata") or {}
    try:
        return float(m.get("importance", md.get("importance", 0.5)))
    except (TypeError, ValueError):
        return 0.5


def _created(m: Dict[str, Any]) -> str:
    return str(m.get("created_at") or (m.get("metadata") or {}).get("timestamp") or "")


def similarity(a: str, b: str) -> float:
    """Normalised text similarity in [0,1] (stdlib, no embeddings)."""
    a, b = a.lower().strip(), b.lower().strip()
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def _tokens(s: str) -> set:
    return {t for t in "".join(c if c.isalnum() else " " for c in s.lower()).split() if len(t) > 2}


def subject_overlap(a: str, b: str) -> float:
    """Jaccard token overlap — proxy for 'about the same subject'."""
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


# "don't" and "isn't" say "not" (#2119); the three whose stem changes are spelled out.
_NOT = re.compile(r"n['\u2019]t\b", re.IGNORECASE)
_IRREGULAR = ((re.compile(r"\b(ca)(?=n['\u2019]t\b)", re.IGNORECASE), r"\1n"),
              (re.compile(r"\bwo(?=n['\u2019]t\b)", re.IGNORECASE), "will"),
              (re.compile(r"\bcannot\b", re.IGNORECASE), "can not"))
_INITIALS = re.compile(r"\b(?:[A-Za-z]\.){2,}")


def _written(s: str) -> List[str]:
    """The words as written: "U.K." is one word, and a contracted "not" is a word of its own."""
    for pattern, spelled in _IRREGULAR:
        s = pattern.sub(spelled, s)
    s = _INITIALS.sub(lambda m: m.group().replace(".", "") + " ", _NOT.sub(" not", s))
    return "".join(c if c.isalnum() else " " for c in s).split()


def _words(s: str) -> List[str]:
    return [word.lower() for word in _written(s)]


_ARTICLES = frozenset({"the", "a", "an"})


def _telling(s: str) -> List[str]:
    """The words that say something: all but the articles. An "A" inside the text is a name ("plan A")."""
    return [word.lower() for i, word in enumerate(_written(s))
            if word.lower() not in _ARTICLES or (i and word == "A")]


_NEGATIONS = frozenset({"not", "no", "never"})
# What a negation brings with it and adds nothing else: "I do not", "is no longer", "is not … any more".
_WITH_A_NEGATION = _NEGATIONS | {"do", "does", "did", "longer", "any", "more", "anymore", "now"}
# What stands before the first of these is what the sentence is about.
_LINKING = frozenset({"is", "are", "was", "were", "has", "have", "had", "will", "can", "must", "should", "may"})
# A name after one of these is whom or what the fact is about, or cannot be told from it.
_ABOUT = frozenset({"for", "to", "from", "at", "with", "by", "of", "about"})


def _is_subject(words: List[str], start: int, end: int) -> bool:
    """The span is what the sentence is about: it opens it ("Acme does …", "The Midnight
    Garden arrangement …"), alone or after one word ("Customer Acme prefers …"), comes before
    its "is" or "has" ("The contact at Acme is …"), or owns something ("Bloom's brand voice":
    ``_words`` splits the possessive into "bloom", "s")."""
    opens = sum(word not in _ARTICLES for word in words[:start]) <= 1
    linking = next((i for i, word in enumerate(words) if word in _LINKING), None)
    owns = end < len(words) and words[end] == "s"
    return opens or owns or (linking is not None and start < linking)


def _names_whom(written: List[str], start: int) -> bool:
    """The span is a name after "for", "to", "at" …: "Send Acme's invoices to Globex on Monday"."""
    return start > 0 and written[start - 1].lower() in _ABOUT and written[start][:1].isupper()


def _changes(a: List[str], b: List[str]) -> List[Tuple[str, int, int, int, int]]:
    return [op for op in SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op[0] != "equal"]


def _one_value_slot(a_text: str, b_text: str) -> bool:
    """Word by word, the texts each say something different in exactly one place, and
    that place is a value, not the subject (#1438, #2119).

    A span added on one side only ("…now") is elaboration and does not count, so
    "staging" → "production now" is one slot. "The owner of Bloom is Mia Chen. Mia …" →
    "The owner of Initech is Aiko Hooli. Aiko …" is three: different subjects, both kept.
    "Acme does not want …" → "Initech does not want …" is one slot, but the subject's.
    """
    a, b = _written(a_text), _written(b_text)
    slots = [op for op in _changes(_words(a_text), _words(b_text)) if op[0] == "replace"]
    if len(slots) != 1:
        return False
    _, i1, i2, j1, j2 = slots[0]
    if _names_whom(a, i1) and _names_whom(b, j1):
        return False
    return not (_is_subject(_words(a_text), i1, i2) or _is_subject(_words(b_text), j1, j2))


def _mutually_divergent(a_text: str, b_text: str) -> bool:
    """True when each text asserts a word the other lacks, a short one or a number included
    ("12 kg" and "10 kg", #2119); an article is no assertion.

    This is what separates a *contradiction* (different value for a shared slot,
    e.g. "deploy target is staging" vs "…production") from a *near-duplicate*
    (one restates/elaborates the other). Minimal-pair contradictions are textually
    near-identical, so text similarity alone cannot tell them apart; mutual divergence can.
    """
    sa, sb = set(_telling(a_text)), set(_telling(b_text))
    return bool(sa - sb) and bool(sb - sa)


def _only_added(a_text: str, b_text: str) -> Optional[Set[str]]:
    """The words one text adds to the other, when it holds all of the other's words in their
    order (articles aside); None when it does not. Nothing added is the empty set."""
    shorter, longer = sorted((_telling(a_text), _telling(b_text)), key=len)
    changes = _changes(shorter, longer)
    if any(op[0] != "insert" for op in changes):
        return None
    return {word for _, _, _, start, end in changes for word in longer[start:end]}


def _only_negated(a_text: str, b_text: str) -> bool:
    """One text is the other with a negation and nothing else: "is open" → "is not open" (#2119)."""
    added = _only_added(a_text, b_text)
    return bool(added) and bool(added & _NEGATIONS) and added <= _WITH_A_NEGATION


def _is_near_dup(a_text: str, b_text: str, threshold: float = DEFAULT_DUP_THRESHOLD) -> bool:
    """Near-duplicate = highly similar AND a restatement: one text says all the other does, in
    its order, and what it adds is not a negation. Any other pair is NOT merged: it goes to the
    contradiction stage, which keeps both unless one value replaced another."""
    if similarity(a_text, b_text) < threshold:
        return False
    added = _only_added(a_text, b_text)
    return added is not None and not added & _NEGATIONS


@dataclass
class MergeGroup:
    canonical: Dict[str, Any]
    merged_from: List[str] = field(default_factory=list)   # ids folded in


@dataclass
class Supersession:
    winner: Dict[str, Any]
    loser: Dict[str, Any]
    reason: str


@dataclass
class ConsolidationPlan:
    merges: List[MergeGroup] = field(default_factory=list)
    supersessions: List[Supersession] = field(default_factory=list)
    promotions: List[Dict[str, Any]] = field(default_factory=list)


def group_near_duplicates(
    memories: List[Dict[str, Any]], threshold: float = DEFAULT_DUP_THRESHOLD
) -> List[List[Dict[str, Any]]]:
    """Greedy single-link grouping of near-duplicate memories.

    Mutually-divergent pairs (contradictions) are never grouped here even when
    textually similar — they are resolved in the contradiction stage instead.
    """
    groups: List[List[Dict[str, Any]]] = []
    for m in memories:
        placed = False
        for g in groups:
            if _is_near_dup(_text(m), _text(g[0]), threshold):
                g.append(m)
                placed = True
                break
        if not placed:
            groups.append([m])
    return groups


def merge_group(group: List[Dict[str, Any]]) -> MergeGroup:
    """Pick the canonical (a standing rule, then highest importance, then newest) and record
    provenance. A standing rule is never folded away: its owner stated it (#2119)."""
    canonical = max(group, key=lambda m: (is_standing_rule(m), _importance(m), _created(m)))
    merged_from = [str(m.get("id")) for m in group
                   if m is not canonical and m.get("id") and not is_standing_rule(m)]
    return MergeGroup(canonical=canonical, merged_from=merged_from)


def is_contradiction(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """Same subject + mutual divergence → conflicting statements.

    The pair is about the same subject (token overlap ≥ floor) AND each asserts a
    meaningful token the other lacks (a different value for a shared slot) — so
    they are resolved by recency+confidence rather than left as two coexisting
    truths. Text similarity is deliberately NOT used as the upper bound: a
    minimal-pair contradiction ("…staging" vs "…production") is near-identical
    textually yet still a contradiction.

    #1438: and the different value sits in ONE slot that is not the subject. Facts
    written to one template about different subjects ("The owner of Bloom is Mia
    Chen" / "The owner of Initech is Aiko Hooli"; "Acme does not want …" / "Initech
    does not want …") share most words and each has words the other lacks, so they
    passed as a contradiction and the older was deleted. Now both are kept. Where the
    rule cannot tell (two slots changed at once; a sentence that opens with its value,
    "Alice is on call" / "Bob is on call"), both are kept too: a stale fact stays
    rather than a true one being deleted.

    #2119: a text that is the other with a negation and nothing else contradicts it too.
    """
    ta, tb = _text(a), _text(b)
    if _only_negated(ta, tb):
        return True
    if subject_overlap(ta, tb) < DEFAULT_SUBJECT_OVERLAP:
        return False
    return _mutually_divergent(ta, tb) and _one_value_slot(ta, tb)


def resolve_contradiction(a: Dict[str, Any], b: Dict[str, Any]) -> Supersession:
    """Newer wins; ties broken by confidence (importance)."""
    ca, cb = _created(a), _created(b)
    if ca != cb:
        winner, loser = (a, b) if ca > cb else (b, a)
        reason = "superseded by a more recent fact"
    else:
        winner, loser = (a, b) if _importance(a) >= _importance(b) else (b, a)
        reason = "superseded by a higher-confidence fact"
    return Supersession(winner=winner, loser=loser, reason=reason)


def select_promotions(
    memories: List[Dict[str, Any]], *, min_access: int = 2, min_importance: float = 0.6
) -> List[Dict[str, Any]]:
    """L2 memories that have proven stable (accessed enough / important) → L3."""
    out = []
    for m in memories:
        md = m.get("metadata") or {}
        level = str(md.get("tier") or md.get("level") or "").lower()
        if level and level not in ("l2", "short", "short_term", "session"):
            continue
        access = int(m.get("access_count", md.get("access_count", 0)) or 0)
        if access >= min_access or _importance(m) >= min_importance:
            out.append(m)
    return out


def _supersessions(survivors: List[Dict[str, Any]]) -> List[Supersession]:
    """The contradictions among ``survivors``, each pair compared once. A fact already replaced
    replaces nothing, and a standing rule is never the one to go: only its owner retires it (#2119)."""
    found: List[Supersession] = []
    gone: Set[int] = set()
    for i, a in enumerate(survivors):
        for b in survivors[i + 1:]:
            if id(a) in gone or id(b) in gone or not is_contradiction(a, b):
                continue
            s = resolve_contradiction(a, b)
            if not is_standing_rule(s.loser):
                gone.add(id(s.loser))
                found.append(s)
    return found


def _whose(memory: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """Whose fact it is: one person's private one, or the workspace's (#2119)."""
    metadata = memory.get("metadata") or {}
    return (True, metadata.get("owner")) if metadata.get("scope") == "private" else (False, None)


@plans_each_audience_apart  # Wave 4b: facts for different agents are never merged or superseded
def plan_consolidation(
    memories: List[Dict[str, Any]],
    *,
    dup_threshold: float = DEFAULT_DUP_THRESHOLD,
) -> ConsolidationPlan:
    """Turn a memory set into an actionable consolidation plan.

    Each person's private facts are planned on their own, apart from every other person's and
    the workspace's (#2119: one member's memory was deleted because of another's). For each:

    1. group + merge near-duplicates (provenance preserved),
    2. resolve contradictions among the surviving canonicals (recency+confidence),
    3. select stable L2 memories for L3 promotion.
    """
    plan = ConsolidationPlan()
    by_person: Dict[Tuple[bool, Optional[str]], List[Dict[str, Any]]] = {}
    for memory in memories:
        by_person.setdefault(_whose(memory), []).append(memory)
    for theirs in by_person.values():
        merges = [merge_group(group) for group in group_near_duplicates(theirs, dup_threshold)]
        plan.merges += [merge for merge in merges if merge.merged_from]
        survivors = [merge.canonical for merge in merges]
        replaced = _supersessions(survivors)
        plan.supersessions += replaced
        gone = {id(s.loser) for s in replaced}
        plan.promotions += select_promotions([m for m in survivors if id(m) not in gone])
    return plan
