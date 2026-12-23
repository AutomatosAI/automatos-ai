"""PRD-299 wave 4 (marketplace): a Marketplace plugin whole, the Marketplace's categories and the workspace's
Automatos Cloud updates, as platform actions.

- ``platform_get_marketplace_plugin``: one approved, active plugin as ``GET /api/marketplace/plugins/{plugin_id}``
  gives it, with whether this workspace switched it on; with ``include_content``, its files as
  ``GET /api/marketplace/plugins/{plugin_id}/content`` gives them, at most ``MAX_PLUGIN_FILES`` files and
  ``MAX_PLUGIN_CONTENT_CHARS`` characters (``truncated`` and ``left_out`` say what was not read);
- ``platform_list_marketplace_categories``: the plugin categories (``GET /api/marketplace/plugins/categories``) or
  the published widgets' categories with their counts (``GET /api/widget-marketplace/categories``);
- ``platform_list_marketplace_updates``: this workspace's copies of Automatos Cloud items with a newer version, and
  the Cloud plugins it enabled that moved since (``GET /api/marketplace/cloud-sync/updates``). The hosted edition
  holds no Cloud items: there the answer is an empty list with a note saying why.

Each calls the function its route calls (``services.marketplace_plugin_reads``, ``services.widget_marketplace_reads``,
``services.marketplace_bundles.updates``). What a server key reads of each is ``marketplace_catalogue_key_view``.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Mapping
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery import marketplace_catalogue_key_view as view

logger = logging.getLogger(__name__)


def _fail(sentence: str) -> Dict[str, Any]:
    return {"success": False, "error": sentence}


def _a_keys_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


async def _files(plugin: Any, a_keys: bool) -> Dict[str, Any]:
    """The plugin's files within the action's bounds, marked as outside text on a key's turn; raises when the
    store cannot be read."""
    from services.marketplace_plugin_reads import MAX_PLUGIN_CONTENT_CHARS, MAX_PLUGIN_FILES, plugin_files

    read = await plugin_files(plugin, max_files=MAX_PLUGIN_FILES, max_chars=MAX_PLUGIN_CONTENT_CHARS)
    return {**read, "files": view.files_as_a_key_reads(read["files"]) if a_keys else read["files"]}


async def _plugin_answer(db: Session, workspace_id: UUID, plugin: Any, params: Mapping[str, Any]) -> Dict[str, Any]:
    from modules.tools.discovery.catalogue_key_lookups import is_switched_on
    from services.marketplace_plugin_reads import plugin_detail

    a_keys, switched_on = _a_keys_turn(), is_switched_on(db, workspace_id, plugin)
    if params.get(view.INCLUDE_CONTENT) is True and a_keys and not switched_on:
        return _fail(view.FILES_NOT_SWITCHED_ON)
    detail = {**await plugin_detail(db, plugin), "switched_on_here": switched_on}
    answer: Dict[str, Any] = {"success": True, "plugin": view.plugin_as_a_key_reads(detail) if a_keys else detail}
    if params.get(view.INCLUDE_CONTENT) is not True:
        return answer
    try:
        answer["content"] = await _files(plugin, a_keys)
    except Exception:  # noqa: BLE001 — logged; the caller is told in one sentence
        logger.exception("[marketplace-catalogue] files of plugin %s could not be read", plugin.id)
        return _fail(view.FILES_UNREAD)
    return answer


async def get_marketplace_plugin(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """One approved, active Marketplace plugin whole, named by plugin_id or plugin_slug, its files with
    include_content."""
    from modules.tools.discovery.catalogue_key_lookups import plugin_named

    refusal = view.plugin_refusal(params)
    if refusal:
        return _fail(refusal)
    try:
        plugin = plugin_named(db, params)
        if plugin is None:
            return _fail(view.PLUGIN_NOT_FOUND)
        return await _plugin_answer(db, workspace_id, plugin, params)
    except Exception:  # noqa: BLE001 — logged; the caller is told in one sentence
        logger.exception("[marketplace-catalogue] a plugin could not be read for workspace %s", workspace_id)
        return _fail(view.PLUGIN_UNREAD)


async def list_marketplace_categories(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The plugin categories, or the published widgets' categories with how many widgets hold each."""
    from services.marketplace_plugin_reads import plugin_categories
    from services.widget_marketplace_reads import widget_categories

    refusal = view.kind_refusal(params)
    if refusal:
        return _fail(refusal)
    kind = params["kind"]
    try:
        categories = plugin_categories(db) if kind == "plugins" else widget_categories(db)
    except Exception:  # noqa: BLE001 — logged; the caller is told in one sentence
        logger.exception("[marketplace-catalogue] %s categories could not be read", kind)
        return _fail(view.CATEGORIES_UNREAD)
    return {"success": True, "kind": kind, "categories": categories, "count": len(categories)}


async def list_marketplace_updates(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """This workspace's Automatos Cloud items that have a newer version (none on the hosted edition)."""
    from services.marketplace_bundles.updates import HOSTED_NO_CLOUD_ITEMS, cloud_items_held, updates

    if not cloud_items_held():
        return {"success": True, "updates": [], "count": 0, "note": HOSTED_NO_CLOUD_ITEMS}
    try:
        listed = updates(db, workspace_id)["updates"]
    except Exception:  # noqa: BLE001 — logged; the caller is told in one sentence
        logger.exception("[marketplace-catalogue] Cloud updates could not be read for workspace %s", workspace_id)
        return _fail(view.UPDATES_UNREAD)
    if _a_keys_turn():
        listed = view.updates_as_a_key_reads(listed)
    return {"success": True, "updates": listed, "count": len(listed)}


__all__ = ["get_marketplace_plugin", "list_marketplace_categories", "list_marketplace_updates"]
