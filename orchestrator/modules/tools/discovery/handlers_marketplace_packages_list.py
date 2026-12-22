"""PRD-299 wave 4 (marketplace): ``platform_list_marketplace_packages``, the Marketplace's Packages tab as an action.

It lists the curated packages as ``GET /api/marketplace/packages`` does (showcased first, then by name, each whole:
members, setup manifest, matching), or reads one by its slug as ``GET /api/marketplace/packages/{slug}`` does.
Both routes and this handler call ``services.marketplace_packages``: the same reads, the same Socials rule
(``visible_packages``: the Socials package is left out while Socials is off for the workspace) and the same order.
Unlike ``platform_search_packages`` it ranks nothing and stamps no onboarding offer: it only reads. The call's rule
is ``packages_key_view``.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Mapping
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery import packages_key_view as view

logger = logging.getLogger(__name__)


def _fail(sentence: str) -> Dict[str, Any]:
    return {"success": False, "error": sentence}


def _one(db: Session, workspace_id: UUID, slug: str) -> Dict[str, Any]:
    from services.marketplace_packages import get_by_slug, visible_packages

    package = get_by_slug(db, slug)
    if package is None or not visible_packages(db, workspace_id, [package]):
        return _fail(view.PACKAGE_NOT_FOUND)
    return {"success": True, "package": package.to_dict()}


def _listed(db: Session, workspace_id: UUID, params: Mapping[str, Any]) -> Dict[str, Any]:
    from services.marketplace_packages import list_packages, list_showcased, packages_in_tab_order, visible_packages

    packages = list_showcased(db) if params.get("showcase") else list_packages(db)
    shown = [package.to_dict() for package in packages_in_tab_order(visible_packages(db, workspace_id, packages))]
    return {"success": True, "packages": shown, "count": len(shown)}


async def list_marketplace_packages(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The Marketplace's packages as the Packages tab lists them, or one package whole by its slug."""
    refusal = view.packages_refusal(params)
    if refusal:
        return _fail(refusal)
    try:
        slug = params.get("slug")
        return _one(db, workspace_id, slug) if slug else _listed(db, workspace_id, params)
    except Exception:  # noqa: BLE001 — logged; the caller is told in one sentence
        logger.exception("[marketplace-packages] packages could not be read for workspace %s", workspace_id)
        return _fail(view.PACKAGES_UNREAD)


__all__ = ["list_marketplace_packages"]
