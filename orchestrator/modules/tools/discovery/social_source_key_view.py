"""PRD-299 Wave 4 (socials): what a server key reads of the sources a Socials post can cite.

``platform_search_social_sources`` offers, as ``GET /api/socials/sources`` does (``modules/socials/sources.py``),
what a post's fact or figure can be bound to: the workspace's Deliverables, its agents' reports and the metrics they
carry, its documents, and a web address. Each kind is another category's record, so on a server key's turn a kind
is searched only where the key holds that category's read scope (``KIND_SCOPES``): Deliverables with
``deliverables:read``, reports and metrics with ``agent_reports:read``, documents with ``documents:read``; a web
address is the call's own words and is always offered. A kind the key does not read is not searched: the answer
names it, and its scope, in ``not_read``, so ``total`` counts only what the key reads (R4).

Documents are read on such a turn as every key's document read is: only those no team limits and no person keeps
(the source search narrows them itself on a turn that reads only the shared, a room's included). A Deliverable's
``preview_url`` is a link behind sign-in and is left out for a key, as ``platform_get_deliverable`` leaves it out.

Every other turn searches every kind asked and reads each candidate as the route gives it.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

DELIVERABLE, REPORT, DOCUMENT, URL, METRIC = "deliverable", "report", "document", "url", "metric"
# The scope a key holds to read each kind; None: the call's own words, read by every key.
KIND_SCOPES: Mapping[str, Optional[str]] = {
    DELIVERABLE: "deliverables:read",
    REPORT: "agent_reports:read",
    METRIC: "agent_reports:read",
    DOCUMENT: "documents:read",
    URL: None,
}
KEY_DROPS = ("preview_url",)
NOT_READ = "{kind}: not searched, since this key does not read them ({scope})."


def _keys_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _reads(kind: str) -> bool:
    from core.security.surface import key_reads

    scope = KIND_SCOPES.get(kind)
    return scope is None or key_reads(scope)


def kinds_for_this_turn(kinds: Iterable[str]) -> Tuple[List[str], List[str]]:
    """(the kinds this turn searches, a sentence for each kind asked that it does not): every kind on any turn but
    a server key's; on a key's turn only the kinds it reads (``KIND_SCOPES``)."""
    asked = list(kinds)
    if not _keys_turn():
        return asked, []
    searched = [kind for kind in asked if _reads(kind)]
    skipped = [NOT_READ.format(kind=kind, scope=KIND_SCOPES[kind]) for kind in asked if kind not in searched]
    return searched, skipped


def candidate_for_this_turn(candidate: Mapping[str, Any]) -> Dict[str, Any]:
    """One candidate (``ResolvedSource.to_dict``) as this turn reads it: whole, and on a server key's turn without
    ``KEY_DROPS`` (a new dict)."""
    if not _keys_turn():
        return dict(candidate)
    return {name: value for name, value in candidate.items() if name not in KEY_DROPS}


__all__ = ["KEY_DROPS", "KIND_SCOPES", "NOT_READ", "candidate_for_this_turn", "kinds_for_this_turn"]
