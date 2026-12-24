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

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Set, Tuple

from core.security.memory_audience import plans_each_audience_apart
from modules.memory.injection_filter import is_standing_rule
from modules.memory.operations.same_fact import one_value_replaced, only_negated, restates, says_all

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


def similar(a: str, b: str, threshold: float) -> bool:
    """Whether the texts are at least ``threshold`` alike, in [0,1] (stdlib, no embeddings).

    The clean-up asks this of every pair. Both quick ratios are upper bounds of the real one, so a
    pair that cannot reach the threshold is dropped before the slow comparison."""
    a, b = a.lower().strip(), b.lower().strip()
    if not a or not b:
        return threshold <= 0.0
    match = SequenceMatcher(None, a, b)
    return match.real_quick_ratio() >= threshold and match.quick_ratio() >= threshold and match.ratio() >= threshold


def _tokens(s: str) -> set:
    return {t for t in "".join(c if c.isalnum() else " " for c in s.lower()).split() if len(t) > 2}


def subject_overlap(a: str, b: str) -> float:
    """Jaccard token overlap — proxy for 'about the same subject'."""
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _is_near_dup(a_text: str, b_text: str, threshold: float = DEFAULT_DUP_THRESHOLD) -> bool:
    """Near-duplicate = highly similar AND a restatement. Any other pair is NOT merged: it goes
    to the contradiction stage, which keeps both unless one value replaced another."""
    return similar(a_text, b_text, threshold) and restates(a_text, b_text)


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

    A pair that says different things is never grouped here even when textually
    similar — it is left to the contradiction stage instead.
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
    provenance. Only a memory whose every word the canonical has is folded in, and a standing
    rule never is: only its owner retires it, and then it is kept (``modules.memory.retired``)."""
    canonical = max(group, key=lambda m: (is_standing_rule(m), _importance(m), _created(m)))
    merged_from = [str(m.get("id")) for m in group
                   if m is not canonical and m.get("id") and not is_standing_rule(m)
                   and says_all(_text(canonical), _text(m))]
    return MergeGroup(canonical=canonical, merged_from=merged_from)


def is_contradiction(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """The same sentence about the same subject, with one value replaced or the whole negated.

    Text similarity is deliberately NOT used as the upper bound: a minimal-pair contradiction
    ("…staging" vs "…production") is near-identical textually yet still a contradiction.

    #1438, #2119: the value sits in ONE place, and the sentence says it is a value, not whom or
    what it is about. Facts written to one template ("The owner of Bloom is Mia Chen" / "The owner
    of Initech is Aiko Hooli"; "Our customer Acme prefers …" / "Our customer Globex prefers …")
    share most words, and the older used to be deleted. Where the rule cannot tell (two places
    changed; a sentence that opens with its value, "Alice is on call" / "Bob is on call"; a newer
    one that is narrower, "30 kg for freight"), both are kept: a stale fact stays rather than a
    true one being deleted.
    """
    ta, tb = _text(a), _text(b)
    if subject_overlap(ta, tb) < DEFAULT_SUBJECT_OVERLAP:
        return False
    return one_value_replaced(ta, tb) or only_negated(ta, tb)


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
    replaces nothing, and a standing rule is never the one to go (#2119, as in ``merge_group``)."""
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
        folded = {id_ for merge in merges for id_ in merge.merged_from}
        survivors = [m for m in theirs if str(m.get("id")) not in folded]
        replaced = _supersessions(survivors)
        plan.supersessions += replaced
        gone = {id(s.loser) for s in replaced}
        plan.promotions += select_promotions([m for m in survivors if id(m) not in gone])
    return plan
