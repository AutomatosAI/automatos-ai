"""One Marketplace plugin read whole, its files, and the plugin categories: one set of functions for
``GET /api/marketplace/plugins/{plugin_id}``, ``/{plugin_id}/content`` and ``/categories``
(``api/marketplace_plugins.py``) and for ``platform_get_marketplace_plugin`` and
``platform_list_marketplace_categories`` (``modules/tools/discovery/handlers_marketplace_catalogue.py``).

Which plugin a caller may read is the caller's rule (a route's, an action's); these functions read the plugin
they are given. A plugin's manifest and files are kept in the install's object store
(``core.services.marketplace_s3.MarketplaceS3Service``) under ``plugins/<slug>/<version>/``. ``plugin_files``
reads them all for the route, or at most ``max_files`` files and ``max_chars`` characters for an action: a file
that would pass either bound is not read, and is named in ``left_out``.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional

from sqlalchemy import asc
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

MAX_PLUGIN_FILES = 50  # the files an action reads of one plugin
MAX_PLUGIN_CONTENT_CHARS = 100_000  # the characters an action reads of one plugin's files
CONTENT_KINDS = ("skills", "commands", "agents")


def extract_content_items(manifest: Optional[Mapping[str, Any]], key: str) -> List[Dict[str, Any]]:
    """The named items (skills, commands, agents) a manifest lists under ``contents.<key>``, as
    ``{"name", "description"}``: a file name loses its extension and reads as a title."""
    if not manifest:
        return []
    items = (manifest.get("contents") or {}).get(key, [])
    if not isinstance(items, list):
        return []
    result: List[Dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict):
            name, about = item.get("name", item.get("slug", "")), item.get("description")
        elif isinstance(item, str):
            name, about = (item.rsplit(".", 1)[0] if "." in item else item), None
        else:
            continue
        if name:
            result.append({"name": name.replace("-", " ").replace("_", " ").title(), "description": about})
    return result


def plugin_categories(db: Session) -> List[Dict[str, Any]]:
    """Every plugin category, by its sort order then its name."""
    from core.models.marketplace_plugins import PluginCategory

    categories = db.query(PluginCategory).order_by(asc(PluginCategory.sort_order), asc(PluginCategory.name)).all()
    return [
        {"id": str(c.id), "slug": c.slug, "name": c.name, "description": c.description, "icon": c.icon,
         "sort_order": c.sort_order or 0, "parent_id": str(c.parent_id) if c.parent_id else None}
        for c in categories
    ]


def _category_name(db: Session, category_id: Any) -> Optional[str]:
    if not category_id:
        return None
    from core.models.marketplace_plugins import PluginCategory

    category = db.query(PluginCategory).filter(PluginCategory.id == category_id).first()
    return category.name if category else None


async def plugin_manifest(plugin: Any) -> Optional[Dict[str, Any]]:
    """The plugin's manifest from the object store; None (logged) when it cannot be read."""
    try:
        from core.services.marketplace_s3 import MarketplaceS3Service

        return await MarketplaceS3Service().get_manifest(plugin.slug, plugin.version)
    except Exception as manifest_err:  # noqa: BLE001 — logged; the detail is given without its manifest
        logger.warning("Could not load manifest for %s@%s: %s", plugin.slug, plugin.version, manifest_err)
        return None


def _counts(plugin: Any) -> Dict[str, Any]:
    return {
        "skills_count": plugin.skills_count or 0, "commands_count": plugin.commands_count or 0,
        "agents_count": plugin.agents_count or 0, "hooks_count": plugin.hooks_count or 0,
        "token_estimate": plugin.token_estimate or 0, "enable_count": plugin.enable_count or 0,
    }


def _dates(plugin: Any) -> Dict[str, Optional[str]]:
    return {"created_at": plugin.created_at.isoformat() if plugin.created_at else None,
            "updated_at": plugin.updated_at.isoformat() if plugin.updated_at else None}


async def plugin_detail(db: Session, plugin: Any) -> Dict[str, Any]:
    """The plugin whole: its row, its category's name, its manifest and the items the manifest lists."""
    manifest = await plugin_manifest(plugin)
    return {
        "id": str(plugin.id), "slug": plugin.slug, "name": plugin.name, "version": plugin.version,
        "description": plugin.description, "long_description": plugin.long_description,
        "category_id": str(plugin.category_id) if plugin.category_id else None,
        "category_name": _category_name(db, plugin.category_id), "tags": plugin.tags or [],
        **_counts(plugin), "recommended_models": plugin.recommended_models or [],
        "is_featured": plugin.is_featured or False,
        "is_active": plugin.is_active if plugin.is_active is not None else True,
        "approval_status": plugin.approval_status, "security_status": plugin.security_status,
        "source_type": plugin.source_type, "source_url": plugin.source_url,
        "original_author": plugin.original_author, "license": plugin.license, **_dates(plugin),
        "manifest": manifest,
        **{kind: extract_content_items(manifest, kind) for kind in CONTENT_KINDS},
    }


def _within(count: int, chars: int, max_files: Optional[int], max_chars: Optional[int]) -> bool:
    """Whether one more file, ``chars`` long, keeps ``count`` files read within the bounds."""
    return (max_files is None or count < max_files) and (max_chars is None or chars <= max_chars)


async def plugin_files(plugin: Any, max_files: Optional[int] = None,
                       max_chars: Optional[int] = None) -> Dict[str, Any]:
    """The plugin's files as text, by their path inside the plugin: ``{"files", "truncated", "left_out"}``. With
    no bounds every file is read; a file that cannot be read is logged and skipped. Listing the files raises
    when the store cannot be read."""
    from core.services.marketplace_s3 import MarketplaceS3Service

    store = MarketplaceS3Service()
    prefix = f"plugins/{plugin.slug}/{plugin.version}/"
    files: Dict[str, str] = {}
    left_out: List[str] = []
    used = 0
    for key in await store.list_plugin_files(plugin.slug, plugin.version):
        relative_path = key[len(prefix):] if key.startswith(prefix) else key
        if not _within(len(files), used, max_files, max_chars):
            left_out.append(relative_path)
            continue
        try:
            content = await store.get_file(key)
        except Exception as file_err:  # noqa: BLE001 — logged; the other files are still read
            logger.warning("Could not read file %s: %s", key, file_err)
            continue
        if not _within(len(files), used + len(content), max_files, max_chars):
            left_out.append(relative_path)
            continue
        files[relative_path] = content
        used += len(content)
    return {"files": files, "truncated": bool(left_out), "left_out": left_out}


__all__ = ["CONTENT_KINDS", "MAX_PLUGIN_CONTENT_CHARS", "MAX_PLUGIN_FILES", "extract_content_items",
           "plugin_categories", "plugin_detail", "plugin_files", "plugin_manifest"]
