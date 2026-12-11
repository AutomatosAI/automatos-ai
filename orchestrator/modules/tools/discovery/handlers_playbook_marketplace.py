"""PRD-299 Wave 4 (playbooks): the Marketplace's Playbooks as platform actions.

- ``browse_marketplace_playbooks`` (platform_browse_marketplace_playbooks, a read): the approved Marketplace
  Playbooks (``services.marketplace_playbook_listings``), by default those the workspace has not installed.
  Each gives its id, name, description, icon, category, install count, whether it is featured, when it was
  listed, its step count, whether the workspace has installed it and whether it is from Automatos Cloud. It
  never gives the creator, the steps or the settings. The same answer on every turn; nothing is written.
- ``install_marketplace_playbook`` (platform_install_marketplace_playbook): the workspace's own copy of one
  approved listing, with the Marketplace agents its steps name (``services.playbook_marketplace``), as the
  install route makes it. No timer or trigger is copied. On a server key's turn (after a person said yes)
  the Playbook and each agent cloned with it are recorded as the key's (``created_by`` = ``sdk:<key id>``,
  no person's id), and a warning carrying an error's own text reads a fixed sentence. A Cloud listing never
  reaches this handler without its disclosure card (``cloud_install_asks``), and never on a key's turn.
- ``submit_marketplace_playbook`` (platform_submit_marketplace_playbook): a Marketplace copy of one of the
  workspace's own Playbooks (not a system one), waiting for the Marketplace's review. A name the Marketplace
  already holds is refused in the route's words.

The rules a key's call meets are ``playbook_marketplace_key_writes``'s.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from modules.tools.discovery import playbook_marketplace_key_writes as key_writes

logger = logging.getLogger(__name__)

SEARCH_CHARS, ICON_CHARS = 200, 500
DEFAULT_LIMIT = 12
LIMIT_LOW, LIMIT_HIGH = 1, 50
HTTPS = "https://"
NOT_TRUE_OR_FALSE = "{field} must be true or false."
SEARCH_TOO_LONG = "search is a text of at most 200 characters."
LIMIT_OUT_OF_RANGE = "limit is a whole number from 1 to 50."
ICON_NOT_AN_ADDRESS = "icon is an https address of at most 500 characters."
BROWSE_FAILED = "The Marketplace could not be read just now. Try again."
INSTALL_FAILED = "The Playbook could not be installed just now. Nothing was installed. Try again."
SUBMIT_FAILED = "The Playbook could not be submitted just now. Nothing was sent. Try again."
AGENT_NOT_INSTALLED = "An agent this Playbook's steps name could not be installed; its steps have no helper yet."
FAILED_AGENT = "Failed to install agent "
PUBLISHED, FOR_REVIEW = "published", "waiting_for_review"


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _flag(params: Dict[str, Any], field: str) -> Tuple[Optional[bool], Optional[str]]:
    value = params.get(field)
    if value is None or isinstance(value, bool):
        return value, None
    return None, NOT_TRUE_OR_FALSE.format(field=field)


def _browse_filters(params: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
    """The listing's filters as the service takes them, or the sentence refusing the call."""
    featured, problem = _flag(params, "featured")
    include_installed, other = _flag(params, "include_installed")
    search = params.get("search")
    limit = DEFAULT_LIMIT if params.get("limit") is None else params.get("limit")
    if problem or other:
        return {}, problem or other
    if search is not None and (not isinstance(search, str) or len(search) > SEARCH_CHARS):
        return {}, SEARCH_TOO_LONG
    category_problem = key_writes.category_problem(params.get("category"))
    if category_problem:
        return {}, category_problem
    if isinstance(limit, bool) or not isinstance(limit, int) or not LIMIT_LOW <= limit <= LIMIT_HIGH:
        return {}, LIMIT_OUT_OF_RANGE
    return {"include_installed": bool(include_installed), "search": search or None,
            "category": params.get("category") or None, "featured": featured, "limit": limit}, None


def _listing_line(listing: Any) -> Dict[str, Any]:
    from services.marketplace_playbook_listings import feed_item

    row = listing.row
    shown = feed_item(row)
    return {"id": row.id, "name": row.name, "description": shown["description"], "icon": shown["icon"],
            "category": shown["category"], "install_count": shown["install_count"],
            "is_featured": shown["is_featured"], "created_at": shown["created_at"],
            "step_count": len(row.steps) if isinstance(row.steps, list) else 0,
            "installed": listing.installed, "from_the_cloud": listing.from_the_cloud}


async def browse_marketplace_playbooks(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_browse_marketplace_playbooks (see the module)."""
    from services.marketplace_playbook_listings import listed_playbooks

    filters, problem = _browse_filters(params or {})
    if problem:
        return _failed(problem)
    try:
        listings = listed_playbooks(db, workspace_id, **filters)
    except Exception:  # noqa: BLE001 — logged; the caller reads a plain sentence
        logger.exception("[playbook-marketplace] the Marketplace's Playbooks could not be read")
        return _failed(BROWSE_FAILED)
    lines = [_listing_line(listing) for listing in listings]
    return {"success": True, "playbooks": lines, "count": len(lines)}


def _maker(params: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    """Who what the call makes is recorded as, and the maker of the agents an install clones (the key's only)."""
    from core.security.surface import server_key_principal

    principal = server_key_principal()
    if principal:
        return principal, principal
    agent = str(params.get("_agent_id") or "")
    return (f"agent:{agent}" if agent.isdigit() else "agent:auto"), None


def _warnings_for_a_key(warnings: List[Any]) -> List[str]:
    return [AGENT_NOT_INSTALLED if str(warning).startswith(FAILED_AGENT) else str(warning) for warning in warnings]


@key_writes.a_keys_call(key_writes.INSTALL_PLAYBOOK)
async def install_marketplace_playbook(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_install_marketplace_playbook (see the module)."""
    from services.playbook_marketplace import install_marketplace_playbook as install

    params = params or {}
    listing = key_writes.listing_named(db, params.get(key_writes.PLAYBOOK_ID))
    if listing is None:
        return _failed(key_writes.LISTING_NOT_FOUND)
    created_by, agents_by = _maker(params)
    try:
        installed = await install(db, workspace_id, listing, user_id=None, created_by=created_by,
                                  agents_made_by=agents_by)
    except Exception:  # noqa: BLE001 — logged; the caller reads a plain sentence
        db.rollback()
        logger.exception("[playbook-marketplace] listing %s could not be installed", listing.id)
        return _failed(INSTALL_FAILED)
    if agents_by:
        installed = {**installed, "warnings": _warnings_for_a_key(installed["warnings"])}
    return {"success": True, **installed}


def _submit_problem(params: Dict[str, Any]) -> Optional[str]:
    problem = key_writes.category_problem(params.get(key_writes.CATEGORY))
    if problem:
        return problem
    icon = params.get(key_writes.ICON)
    if icon is not None and (not isinstance(icon, str) or not icon.startswith(HTTPS) or len(icon) > ICON_CHARS):
        return ICON_NOT_AN_ADDRESS
    return None


@key_writes.a_keys_call(key_writes.SUBMIT_PLAYBOOK)
async def submit_marketplace_playbook(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_submit_marketplace_playbook (see the module)."""
    from services.playbook_marketplace import NameTaken, submit_playbook

    params = params or {}
    problem = _submit_problem(params)
    playbook = key_writes.own_playbook(db, workspace_id, params.get(key_writes.PLAYBOOK_ID))
    if problem or playbook is None:
        return _failed(problem or key_writes.PLAYBOOK_NOT_FOUND)
    created_by, _ = _maker(params)
    try:
        submitted = submit_playbook(db, playbook, submitter_user_id=None, created_by=created_by,
                                    category=params.get(key_writes.CATEGORY), icon=params.get(key_writes.ICON))
    except NameTaken as taken:
        return _failed(str(taken))
    except Exception:  # noqa: BLE001 — logged; the caller reads a plain sentence
        db.rollback()
        logger.exception("[playbook-marketplace] Playbook %s could not be submitted", playbook.id)
        return _failed(SUBMIT_FAILED)
    return {"success": True, "listing_id": submitted.listing.id,
            "status": PUBLISHED if submitted.published else FOR_REVIEW, "message": submitted.message}


__all__ = ["AGENT_NOT_INSTALLED", "ICON_NOT_AN_ADDRESS", "LIMIT_OUT_OF_RANGE", "SEARCH_TOO_LONG",
           "browse_marketplace_playbooks", "install_marketplace_playbook", "submit_marketplace_playbook"]
