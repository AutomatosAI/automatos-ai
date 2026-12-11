"""PRD-299 Wave 4 (widgets): the workspace's Sites as platform actions (``/api/sites``).

A Site is a storefront the chat widget runs on: Shopify, Wix, WooCommerce or custom (``core.models.sites``).
The handlers call the functions the routes call (``services.sites``), and answer each Site as
``public_site_dict`` gives it (never its secrets), with ``is_default`` marking the Site the widget is served
from (``get_default_site``, the oldest):

- ``list_workspace_sites`` (``GET /api/sites``): the workspace's Sites, newest first, at most
  ``MAX_SITES_LISTED``, with their count. Unlike the route it never runs the Shopify self-heal
  (``ensure_shopify_site_for_workspace``), which writes: this is a read.
- ``get_workspace_site`` (``GET /api/sites/{site_id}``): one Site of the workspace; another workspace's, or
  none, answers ``Site not found`` alike.
- ``create_workspace_site`` (``POST /api/sites``): a new Site with empty settings (the action takes none).
- ``update_workspace_site`` (``PATCH /api/sites/{site_id}``): its name or status.

The field checks are ``site_key_writes``' (every caller); what a server key reads and the rules it meets are
``site_key_view`` and ``site_key_writes``. ``workspace_id`` comes from the executor's context, never the
params.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from modules.tools.discovery.site_key_view import (SITE_ID_NOT_A_UUID, SITE_NOT_FOUND, SITES_UNREAD,
                                                   read_as_a_key_reads_it)
from modules.tools.discovery.site_key_writes import (CREATE, DISPLAY_NAME, EXTERNAL_ID, SITE_EXISTS, SITE_ID,
                                                     SITE_NOT_SAVED, STATUS, TYPE, UPDATE, create_refusal,
                                                     held_to_the_keys_rule, site_name, site_uuid, store_id,
                                                     update_refusal, workspace_uuid)

logger = logging.getLogger(__name__)

MAX_SITES_LISTED = 100


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _site_dict(site: Any, default_id: Optional[UUID]) -> Dict[str, Any]:
    """The Site as the routes answer it, and whether it is the one the widget is served from."""
    from services.sites import public_site_dict

    return {**public_site_dict(site), "is_default": default_id is not None and site.id == default_id}


def _default_id(db: Session, workspace_id: UUID) -> Optional[UUID]:
    from services.sites import get_default_site

    default = get_default_site(db, workspace_id)
    return default.id if default is not None else None


@read_as_a_key_reads_it  # PRD-299: a server key reads no callback block and no undocumented setting
async def list_workspace_sites(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's Sites, newest first (at most ``MAX_SITES_LISTED``), with their count."""
    from services.sites import list_sites

    workspace = workspace_uuid(workspace_id)
    try:
        rows = list_sites(db, workspace)
        default_id = _default_id(db, workspace)
    except Exception:  # noqa: BLE001 — logged; the caller reads one plain sentence
        logger.exception("[sites] the Sites of workspace %s could not be read", workspace)
        return _failed(SITES_UNREAD)
    sites = [_site_dict(site, default_id) for site in rows[:MAX_SITES_LISTED]]
    return {"success": True, "sites": sites, "count": len(rows), "listed": len(sites),
            "default_site_id": str(default_id) if default_id is not None else None}


@read_as_a_key_reads_it  # PRD-299: as list_workspace_sites
async def get_workspace_site(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """One Site of the workspace by its id."""
    from services.sites import get_site

    site_id = site_uuid((params or {}).get(SITE_ID))
    if site_id is None:
        return _failed(SITE_ID_NOT_A_UUID)
    workspace = workspace_uuid(workspace_id)
    try:
        site = get_site(db, workspace, site_id)
        default_id = _default_id(db, workspace) if site is not None else None
    except Exception:  # noqa: BLE001 — logged; the caller reads one plain sentence
        logger.exception("[sites] Site %s of workspace %s could not be read", site_id, workspace)
        return _failed(SITES_UNREAD)
    if site is None:
        return _failed(SITE_NOT_FOUND)
    return {"success": True, "site": _site_dict(site, default_id)}


def _created(db: Session, workspace: UUID, given: Dict[str, Any]) -> Dict[str, Any]:
    """Make the Site the checked call names, with empty settings; a duplicate the database still finds reads
    as ``SITE_EXISTS``."""
    from services.sites import create_site

    try:
        site = create_site(db, workspace_id=workspace, type=given[TYPE], display_name=site_name(given[DISPLAY_NAME]),
                           external_id=store_id(given.get(EXTERNAL_ID)), settings=None)
    except IntegrityError:
        db.rollback()
        return _failed(SITE_EXISTS)
    return {"success": True, "site": _site_dict(site, _default_id(db, workspace))}


@held_to_the_keys_rule(CREATE)  # PRD-299: a key's call meets its rule again, and reads the Site as a key does
async def create_workspace_site(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Add a Site to the workspace: its type, its name and its store id; its settings start empty."""
    given = params or {}
    workspace = workspace_uuid(workspace_id)
    try:
        refusal = create_refusal(db, workspace, given)
        return _failed(refusal) if refusal else _created(db, workspace, given)
    except Exception:  # noqa: BLE001 — logged; the caller reads one plain sentence
        logger.exception("[sites] a Site could not be created in workspace %s", workspace)
        db.rollback()
        return _failed(SITE_NOT_SAVED)


@held_to_the_keys_rule(UPDATE)  # PRD-299: as create_workspace_site
async def update_workspace_site(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Rename one of the workspace's Sites or set its status."""
    from services.sites import update_site_meta

    given = params or {}
    workspace = workspace_uuid(workspace_id)
    try:
        refusal = update_refusal(db, workspace, given)
        if refusal:
            return _failed(refusal)
        name = given.get(DISPLAY_NAME)
        site = update_site_meta(db, workspace, site_uuid(given[SITE_ID]),
                                display_name=site_name(name) if name is not None else None,
                                status=given.get(STATUS))
        if site is None:
            return _failed(SITE_NOT_FOUND)
        return {"success": True, "site": _site_dict(site, _default_id(db, workspace))}
    except Exception:  # noqa: BLE001 — logged; the caller reads one plain sentence
        logger.exception("[sites] a Site could not be changed in workspace %s", workspace)
        db.rollback()
        return _failed(SITE_NOT_SAVED)


__all__ = ["MAX_SITES_LISTED", "create_workspace_site", "get_workspace_site",
           "list_workspace_sites", "update_workspace_site"]
