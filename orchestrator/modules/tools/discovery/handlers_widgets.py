"""Widget-config handlers for PlatformActionExecutor (PRD-143 S10).

Reads/writes the public widget-config slice where the widget is served from
(the oldest Site's settings when they are not empty, else ``workspace.settings``) — the
exact keys ``api.widgets.config.PUBLIC_WIDGET_CONFIG_KEYS`` whitelists for
browser widgets (proactive engagement, cart-idle, callback form). The
whitelist is imported, never duplicated, so the tool can never write a
settings key the widget layer doesn't expose. ``workspace_id`` comes from
the executor context, never the params.

PRD-264 EUAI-02a: ``ai_disclosure`` is one of those keys. What the widget
receives under it is built by the server; what may be stored under it is a
deployer's reworded ``line``, refused unless it says it is an AI (D17).
"""

import logging
from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.widget_key_view import NOT_READ, read_as_a_key_reads_it
from modules.tools.discovery.widget_key_writes import NOT_SAVED, a_keys_widget_change

logger = logging.getLogger(__name__)


@read_as_a_key_reads_it  # PRD-299 wave 3: a server key reads no callback block
async def get_widget_config(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Read the workspace's public widget config as the widget is served it (the oldest Site's settings when they
    are not empty, else the workspace's: ``resolve_widget_config``)."""
    try:
        from api.widgets.config import PUBLIC_WIDGET_CONFIG_KEYS, resolve_widget_config

        return {
            "success": True,
            # PRD-264 FR-15: the notice names a Site's display name at most, never the workspace's name.
            "widget_config": resolve_widget_config(db, workspace_id),
            "configurable_keys": list(PUBLIC_WIDGET_CONFIG_KEYS),
        }
    except Exception:  # noqa: BLE001 — logged; the caller reads one plain sentence
        logger.exception("[widgets] get_widget_config failed for workspace %s", workspace_id)
        return {"success": False, "error": NOT_READ}


def _set_where_served(db: Session, workspace_id: UUID, key: str, value: Dict[str, Any]) -> Dict[str, Any]:
    """Set ``key`` to ``value`` where the widget is served from: the Site whose settings serve it
    (``widget_key_source.site_serving_the_widget``), else the workspace's own settings. A ``callback`` block's
    ``destinations`` meet the check the Sites route runs (``check_callback_settings``) first: refused, nothing is
    written."""
    from core.models.workspaces import Workspace
    from modules.policy.ai_disclosure import AIDisclosureRejected, validate_settings
    from modules.tools.discovery.widget_key_source import set_on_site, site_serving_the_widget
    from services.destinations.callback_checks import CallbackDestinationsRefused, check_callback_settings

    site = site_serving_the_widget(db, workspace_id)
    ws = None if site is not None else db.query(Workspace).filter(Workspace.id == workspace_id).first()
    if site is None and ws is None:
        return {"success": False, "error": "Workspace not found"}
    stored = (site if site is not None else ws).settings or {}
    updated = {**stored, key: value}
    try:
        validate_settings(updated)
        check_callback_settings({key: value}, db=db, workspace_id=workspace_id)  # the Sites route's check
    except (AIDisclosureRejected, CallbackDestinationsRefused) as exc:
        return {"success": False, "error": str(exc)}  # the rule's own sentence, for the person who set it
    if site is not None:
        return set_on_site(db, workspace_id, site, key, value)
    ws.settings = updated
    db.commit()
    return {"success": True, "key": key, "config": value, "previous": stored.get(key)}


@a_keys_widget_change  # PRD-299 wave 3: a server key sets the two visitor settings, in the widget's shape
async def update_widget_config(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Set one public widget-config key where the widget is served from. Fail-closed: non-whitelisted keys are
    refused."""
    key = params.get("key")
    value = params.get("config")

    try:
        from api.widgets.config import PUBLIC_WIDGET_CONFIG_KEYS

        if key not in PUBLIC_WIDGET_CONFIG_KEYS:
            return {
                "success": False,
                "error": f"key must be one of {list(PUBLIC_WIDGET_CONFIG_KEYS)}, got {key!r}",
            }
        if not isinstance(value, dict):
            return {"success": False, "error": "config must be an object"}
        return _set_where_served(db, workspace_id, key, value)
    except Exception:  # noqa: BLE001 — logged; the caller reads one plain sentence
        db.rollback()
        logger.exception("[widgets] update_widget_config failed for workspace %s", workspace_id)
        return {"success": False, "error": NOT_SAVED}
