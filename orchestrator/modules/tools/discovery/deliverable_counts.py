"""``platform_list_deliverables`` with ``with_counts``: the counts ``GET /api/deliverables/stats`` answers (PRD-299 W4).

Asked for (``with_counts`` true), the listing's answer gains ``counts``: ``DeliverableService.get_stats``, the function
the route calls, over every Deliverable of the workspace: ``total``, ``by_type``, ``by_agent``, ``clean_render_rate``
and ``render``. Every Deliverable is every member's to read, and a key holding ``deliverables:read`` reads each of
them, so the counts are the caller's own.

On a server key's turn each ``by_agent`` entry gives the agent's id and its count, and the agent's name only to a key
that also holds ``agents:read`` (an agent's name is that category's). A failure reads as the service's own fixed
``stats failed``, never the error behind it (the service logs that). Every other turn reads the counts as the route
answers them. Not asked for, the answer is the listing's, unchanged.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping

COUNTS = "counts"
STATS_FAILED = "stats failed"
COUNT_FIELDS = ("total", "by_type", "by_agent", "clean_render_rate", "render")
AGENT_FIELDS = ("agent_id", "count")
TRUE_TEXT = "true"


def counts_asked(said: Any) -> bool:
    """Whether the call asks for the counts: true, or the text ``true``."""
    return said is True or (isinstance(said, str) and said.strip().lower() == TRUE_TEXT)


def _agents_named() -> bool:
    """Whether the turn reads agents' names: every turn but a server key's without ``agents:read``."""
    from core.auth.scopes import AGENTS_READ
    from core.security.surface import key_reads, server_key_turn

    return not server_key_turn() or key_reads(AGENTS_READ)


def counts_as_read(stats: Mapping[str, Any]) -> Dict[str, Any]:
    """The service's stats as the turn reads them (see the module), in a new dict."""
    if not stats.get("success"):
        return {"error": STATS_FAILED}
    counts = {field: stats.get(field) for field in COUNT_FIELDS}
    if _agents_named():
        return counts
    agents = [entry for entry in stats.get("by_agent") or [] if isinstance(entry, Mapping)]
    return {**counts, "by_agent": [{field: entry.get(field) for field in AGENT_FIELDS} for entry in agents]}


def with_counts(service: Any, params: Mapping[str, Any], listed: Dict[str, Any]) -> Dict[str, Any]:
    """``listed`` with ``counts`` when the call asks for them and the listing succeeded; otherwise as it is."""
    if not listed.get("success") or not counts_asked(params.get("with_counts")):
        return listed
    return {**listed, COUNTS: counts_as_read(service.get_stats())}


__all__ = ["COUNTS", "STATS_FAILED", "counts_as_read", "counts_asked", "with_counts"]
