"""PRD-299 wave 3: on a server key's turn, the widget settings a key reads and sets are the ones the widget is served.

The public config route (``api.widgets.config.resolve_widget_source``) serves a workspace's widget from its oldest
Site whenever that Site's settings are not empty, and from the workspace's own settings otherwise. A key's read and a
key's change follow the same source, so what a key sets is what visitors then get, and what a key reads is what they
are served:

- **the read** is ``resolve_widget_config``, the public route's own answer (``served_config``);
- **a change** is written to the oldest Site through the Sites service's ``update_site_settings`` when that Site's
  settings serve the widget, and through the widget handler on the workspace's settings otherwise
  (``set_where_served``).

A key's object is merged over the stored block field by field (``merged_block``): the stored block's other fields
stay as the owner left them, ``respect_consent`` among them. A ``widget_proactive`` block never ends up without
``respect_consent``: when neither the stored block nor the key's object holds it, it is written as true (the opener
waits for a visitor's consent). The key's rule (``widget_key_writes.refusal``) has already refused switching it off.

Pure apart from the reads and the one write. Any other turn's read and change (``handlers_widgets``) follow the same
source through ``site_serving_the_widget`` and ``set_on_site``, without the key's merge.
"""
from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

PROACTIVE = "widget_proactive"
RESPECT_CONSENT = "respect_consent"
NOT_WRITTEN = "The Site's settings could not be written."


def merged_block(key: str, settings: Optional[Mapping[str, Any]], config: Mapping[str, Any]) -> Dict[str, Any]:
    """The block ``key`` as stored in ``settings`` with ``config``'s fields over it (see the module); a new dict."""
    stored = settings.get(key) if isinstance(settings, Mapping) else None
    merged = {**(stored if isinstance(stored, Mapping) else {}), **config}
    if key == PROACTIVE and RESPECT_CONSENT not in merged:
        return {**merged, RESPECT_CONSENT: True}
    return merged


def site_serving_the_widget(db: Any, workspace_id: Any) -> Any:
    """The Site whose settings serve the widget, or None when the workspace's own settings do.

    The same choice ``resolve_widget_source`` makes: the oldest Site (``get_default_site``), when its settings are
    not empty."""
    from services.sites import get_default_site

    site = get_default_site(db, workspace_id)
    return site if site is not None and site.settings else None


def _serving_site(db: Any, workspace_id: Any) -> Tuple[Any, Optional[Mapping[str, Any]]]:
    """The Site whose settings serve the widget and those settings, or ``(None, the workspace's settings)``."""
    from core.models.workspaces import Workspace

    site = site_serving_the_widget(db, workspace_id)
    if site is not None:
        return site, site.settings
    workspace = db.query(Workspace).filter(Workspace.id == workspace_id).first()
    return None, workspace.settings if workspace is not None else None


def set_on_site(db: Any, workspace_id: Any, site: Any, key: str, block: Dict[str, Any]) -> Dict[str, Any]:
    """Write ``block`` as the Site's ``key`` (the Sites service's shallow merge): the handler's answer shape, the
    block as written and the ``previous`` one; ``NOT_WRITTEN`` when the write fails, its detail in the log."""
    from services.sites import update_site_settings

    previous = (site.settings or {}).get(key)
    try:
        update_site_settings(db, workspace_id, site.id, {key: block})
    except Exception:
        db.rollback()
        logger.exception("[prd299-widgets] a key's change to the Site's widget settings was not written")
        return {"success": False, "error": NOT_WRITTEN}
    return {"success": True, "key": key, "config": block, "previous": previous}


async def set_where_served(handler: Handler, db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Dict[str, Any]:
    """Merge a key's ``config`` over the stored block and write it where the widget is served (see the module).

    ``params`` has passed the key's rule. The answer is the handler's shape: the block as written and the
    ``previous`` one, as stored."""
    key = params["key"]
    site, settings = _serving_site(db, workspace_id)
    block = merged_block(key, settings, params["config"])
    if site is not None:
        return set_on_site(db, workspace_id, site, key, block)
    return await handler(db, workspace_id, {**params, "config": block})


def served_config(db: Any, workspace_id: Any) -> Dict[str, Any]:
    """The widget's public config as the public route serves it (``resolve_widget_config``), in the read's answer."""
    from api.widgets.config import resolve_widget_config

    return {"success": True, "widget_config": resolve_widget_config(db, workspace_id)}


__all__ = ["NOT_WRITTEN", "RESPECT_CONSENT", "merged_block", "served_config", "set_on_site", "set_where_served",
           "site_serving_the_widget"]
