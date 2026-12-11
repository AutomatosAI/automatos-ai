"""PRD-299 Wave 3 (marketplace): what a server key reads through ``platform_browse_marketplace_agents``.

A key holding ``marketplace:read`` browses the Marketplace's agent listings as the REST list gives them to a
member who is no admin (``api/marketplace.py``): only the listings the Marketplace approved
(``Agent.is_approved``). A listing still waiting for review, or one that was rejected, is no key's to read.

``listings_this_turn_reads`` narrows the handler's query, so a key's page of listings is filled with approved
ones; ``approved_listings_only`` wraps the handler and holds its answer to the same rule by id, so nothing a
key reads there can be a listing the Marketplace has not approved, whatever the query became, and the count
counts only what is listed.

Any other turn reads the listings exactly as before.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, List, Mapping

Handler = Callable[..., Awaitable[Dict[str, Any]]]

AGENTS, COUNT, ID = "agents", "count", "id"


def _a_keys_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def listings_this_turn_reads(query: Any) -> Any:
    """``query`` (over ``Agent``) as this turn reads it: on a server key's turn, approved listings only; on any
    other turn, ``query`` itself."""
    if not _a_keys_turn():
        return query
    from core.models.core import Agent

    return query.filter(Agent.is_approved.is_(True))


def _approved(db: Any, listings: List[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """The listings in ``listings`` the Marketplace approved, in their order."""
    from core.models.core import Agent

    ids = [listing.get(ID) for listing in listings]
    if not ids:
        return []
    approved = {row.id for row in db.query(Agent.id).filter(Agent.id.in_(ids), Agent.is_approved.is_(True)).all()}
    return [listing for listing in listings if listing.get(ID) in approved]


def approved_listings_only(handler: Handler) -> Handler:
    """Wrap ``handler`` (the agent listings' browse) so a server key's answer holds approved listings only, in
    a new dict counted again; every other turn's answer is the handler's own."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        answer = await handler(db, workspace_id, params)
        if not _a_keys_turn() or not isinstance(answer, Mapping) or not answer.get("success"):
            return answer
        listed = _approved(db, list(answer.get(AGENTS) or []))
        return {**answer, AGENTS: listed, COUNT: len(listed)}
    return wrapped


__all__ = ["approved_listings_only", "listings_this_turn_reads"]
