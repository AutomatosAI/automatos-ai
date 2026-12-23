"""PRD-299 wave 4 (marketplace): the Marketplace's listings of agents and Playbooks as platform actions.

- ``platform_browse_marketplace_items``: the approved listings as ``GET /api/marketplace/items`` gives them to a
  member who is no admin (``GET /api/marketplace/featured`` is its agents with ``featured``), with the count of
  every approved listing the filters match;
- ``platform_get_marketplace_item``: one approved listing whole, as ``GET /api/marketplace/items/{item_id}`` gives
  it, with the tools a session copy of an agent could not call;
- ``platform_submit_marketplace_agent``: one of the workspace's agents sent to the Marketplace, as
  ``POST /api/marketplace/submit`` sends it, after a person's yes (the registry asks on every turn).

Each calls the function its route calls (``services.marketplace_items``, ``services.marketplace_submit``). What a
server key reads of a listing, and what every caller of the two reads does, is ``marketplace_items_key_view``; the
rule every submission meets is ``marketplace_submit_key_rule``. A listing's ``metadata`` is given beside its other
fields, and its dates as text.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Mapping
from uuid import UUID

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from modules.tools.discovery import marketplace_items_key_view as view
from modules.tools.discovery import marketplace_submit_key_rule as submission
from modules.tools.discovery.catalogue_key_lookups import whole_number

logger = logging.getLogger(__name__)

LEFT_OUT = ("metadata", "owner_type", "is_approved")  # metadata is given flat; the rest is the same for every row
DATES = ("created_at", "updated_at")
IN_REVIEW = "The agent was copied to the Marketplace's review queue: a platform admin approves it before others see it."
PUBLISHED = "The agent was published to the Marketplace."
COULD_NOT_SUBMIT = "The agent could not be submitted just now. Nothing was submitted. Try again later."


def _fail(sentence: str) -> Dict[str, Any]:
    return {"success": False, "error": sentence}


def _flat(listing: Mapping[str, Any]) -> Dict[str, Any]:
    """A listing with its metadata beside its other fields and its dates as text, as every turn reads it."""
    row = {key: value for key, value in listing.items() if key not in LEFT_OUT}
    row.update(listing.get("metadata") or {})
    for field in DATES:
        stamp = row.get(field)
        row[field] = stamp.isoformat() if hasattr(stamp, "isoformat") else stamp
    return view.listing_on_every_turn(row)


def _filters(params: Mapping[str, Any]) -> Dict[str, Any]:
    return {"item_type": view.listing_type(params.get("type")), "category": params.get("category"),
            "search": params.get("search"), "featured": params.get("featured")}


async def browse_marketplace_items(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The Marketplace's approved listings of agents and Playbooks, most installed first, then newest."""
    from services.marketplace_items import count_items, list_items

    refusal = view.browse_refusal(params)
    if refusal:
        return _fail(refusal)
    limit = params.get("limit") or view.DEFAULT_LIMIT
    offset = params.get("offset") or 0
    try:
        filters = _filters(params)
        cards = list_items(db, include_unapproved=False, limit=limit, offset=offset, **filters)
        total = count_items(db, include_unapproved=False, **filters)
    except Exception:  # noqa: BLE001 — logged; the caller is told in one sentence
        logger.exception("[marketplace-items] listings could not be read for workspace %s", workspace_id)
        return _fail(view.LISTINGS_UNREAD)
    items = [_flat(card) for card in cards]
    answer = {"success": True, "items": items, "count": len(items), "total": total, "limit": limit, "offset": offset}
    return view.answer_this_turn_reads(answer, "items", view.BROWSE_ACTION)


def _session_gaps(listing: Dict[str, Any], agent: Any) -> Dict[str, Any]:
    """An agent listing with what a session copy of it could not call, when that can be read."""
    from api.agent_session_tools import marketplace_session_gaps

    gaps = marketplace_session_gaps(agent)
    if gaps is None:
        return listing
    return {**listing, "dependencies": {**listing.get("dependencies", {}), "session_tool_gaps": gaps}}


async def get_marketplace_item(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """One approved Marketplace listing whole, named by its id and type."""
    from services.marketplace_items import AGENT, find_item, item_detail

    refusal = view.get_refusal(params)
    if refusal:
        return _fail(refusal)
    item_type = view.listing_type(params.get("type"))
    try:
        item = find_item(db, item_type, whole_number(params.get("item_id")), approved_only=True)
        if item is None:
            return _fail(view.LISTING_NOT_FOUND)
        listing = item_detail(db, item_type, item)
    except Exception:  # noqa: BLE001 — logged; the caller is told in one sentence
        logger.exception("[marketplace-items] a listing could not be read for workspace %s", workspace_id)
        return _fail(view.LISTINGS_UNREAD)
    if item_type == AGENT:
        listing = _session_gaps(listing, item)
    return view.answer_this_turn_reads({"success": True, "item": _flat(listing)}, "item", view.GET_ACTION)


def _submit(db: Session, workspace_id: UUID, sent: Dict[str, Any], a_keys: bool) -> Dict[str, Any]:
    """The rule, then the submission, made for the person the executor says the call is made for
    (``_driving_user_id``), never on a server key's turn; in the threadpool."""
    from services.marketplace_submit import submit_agent

    said = submission.rule(db, workspace_id, sent, a_keys=a_keys)
    if said:
        return _fail(said)
    person = None if a_keys else whole_number(sent.get("_driving_user_id"))
    made = submit_agent(db, workspace_id, whole_number(sent[submission.AGENT_ID]), submitter_user_id=person,
                        category=sent.get(submission.CATEGORY), icon=sent.get(submission.ICON))
    return {"success": True, "item_id": made["item_id"], "auto_approved": made["auto_approved"],
            "message": PUBLISHED if made["auto_approved"] else IN_REVIEW}


async def submit_marketplace_agent(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Send a copy of one of the workspace's agents to the Marketplace (``marketplace_submit_key_rule``)."""
    from core.security.surface import server_key_turn
    from services.marketplace_submit import AgentNotInWorkspace

    a_keys = server_key_turn()
    sent = submission.as_sent(params)
    try:
        return await run_in_threadpool(_submit, db, workspace_id, sent, a_keys)
    except AgentNotInWorkspace:
        return _fail(submission.AGENT_NOT_FOUND)
    except Exception:  # noqa: BLE001 — logged; nothing is kept
        db.rollback()
        logger.exception("[marketplace-submit] agent %s could not be submitted for workspace %s",
                         params.get(submission.AGENT_ID), workspace_id)
        return _fail(COULD_NOT_SUBMIT)


__all__ = ["COULD_NOT_SUBMIT", "IN_REVIEW", "PUBLISHED", "browse_marketplace_items", "get_marketplace_item",
           "submit_marketplace_agent"]
