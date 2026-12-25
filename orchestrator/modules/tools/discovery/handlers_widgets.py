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

The callback block's destinations (where the owner is reached) are answered on
the owner's own turn only, never on a website visitor's or a server key's. An
update whose callback value names no destinations keeps the stored ones, so a
caller never erases what it was not shown.
"""

import logging
from typing import Any, Dict, Mapping, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.widget_key_view import NOT_READ, read_as_a_key_reads_it
from modules.tools.discovery.widget_key_writes import NOT_SAVED, a_keys_widget_change

logger = logging.getLogger(__name__)

# The permission REST asks to change a Site's widget settings (PATCH /api/sites/{id}/settings).
WIDGET_CONFIG_PERMISSION = "workspace:manage"
NOT_PERMITTED = ("Changing the widget config needs an owner or admin of this workspace. "
                 "Ask one of them to make the change.")


def _driver_may_not_change(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The refusal when a person drives the call and does not hold ``workspace:manage``; None otherwise.

    The person is the one the executor injected (``_driving_user_id``, ``_driving_super_admin``), never a
    parameter the model wrote. A call made for nobody (an agent's own run) is not refused here. On the
    single-operator install the operator owns its workspace, as the REST route's permission check reads it.
    """
    from core import editions
    from modules.policy.roles import workspace_has_permission
    from modules.tools.discovery.handlers_module_pages import role_of_user

    user_id, super_admin = params.get("_driving_user_id"), params.get("_driving_super_admin") is True
    if (user_id is None and not super_admin) or not editions.current().multi_person:
        return None
    try:
        with db.begin_nested():
            role = role_of_user(db, workspace_id, user_id, super_admin)
    except Exception:  # noqa: BLE001 — an unreadable membership grants no permission
        logger.exception("[widgets] role lookup failed for user %s in %s", user_id, workspace_id)
        role = None
    if workspace_has_permission(role, WIDGET_CONFIG_PERMISSION):
        return None
    return {"success": False, "permission_denied": True, "required_permission": WIDGET_CONFIG_PERMISSION,
            "error": NOT_PERMITTED}


def _owners_turn() -> bool:
    """The turn is the workspace's own (a person's chat with Auto, an agent of the
    workspace): not a website visitor's, not a server key's own or an end user's."""
    from core.security.end_user_turn import on_a_products_turn
    from core.security.surface import widget_turn

    return not (widget_turn() or on_a_products_turn())


def _as_this_turn_sees(key: Any, value: Any) -> Any:
    """``value`` of ``key`` as this turn may read it: the callback block keeps its
    destinations on the owner's turn only."""
    from api.widgets.config import CALLBACK_KEY, CALLBACK_SERVER_ONLY_KEYS

    if key != CALLBACK_KEY or not isinstance(value, Mapping) or _owners_turn():
        return value
    return {name: item for name, item in value.items() if name not in CALLBACK_SERVER_ONLY_KEYS}


def _keeps_unseen_destinations(key: Any, value: Dict[str, Any], settings: Any) -> Dict[str, Any]:
    """``value`` with the stored callback destinations it does not name kept, so an
    update never erases what the caller was not shown; any other key as sent."""
    from api.widgets.config import CALLBACK_KEY, CALLBACK_SERVER_ONLY_KEYS

    stored = (settings or {}).get(CALLBACK_KEY)
    if key != CALLBACK_KEY or not isinstance(stored, Mapping):
        return value
    kept = {name: stored[name] for name in CALLBACK_SERVER_ONLY_KEYS if name in stored and name not in value}
    return {**value, **kept}


@read_as_a_key_reads_it  # PRD-299 wave 3: a server key reads no callback block
async def get_widget_config(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Read the workspace's public widget config as the widget is served it (the oldest Site's settings when they
    are not empty, else the workspace's: ``resolve_widget_source``), with the callback block's destinations on the
    owner's own turn."""
    try:
        from api.widgets.config import (
            CALLBACK_KEY,
            PUBLIC_WIDGET_CONFIG_KEYS,
            project_public_config,
            resolve_widget_source,
        )

        source = resolve_widget_source(db, workspace_id)
        # PRD-264 FR-15: the notice names a Site's display name at most, never the workspace's name.
        config = project_public_config(source.settings, source.name)
        if CALLBACK_KEY in config:
            config = {**config, CALLBACK_KEY: _as_this_turn_sees(CALLBACK_KEY, source.settings[CALLBACK_KEY])}
        return {
            "success": True,
            "widget_config": config,
            "configurable_keys": list(PUBLIC_WIDGET_CONFIG_KEYS),
        }
    except Exception:  # noqa: BLE001 — logged; the caller reads one plain sentence
        logger.exception("[widgets] get_widget_config failed for workspace %s", workspace_id)
        return {"success": False, "error": NOT_READ}


def _set_where_served(db: Session, workspace_id: UUID, key: str, sent: Dict[str, Any]) -> Dict[str, Any]:
    """Set ``key`` to ``sent`` where the widget is served from: the Site whose settings serve it
    (``widget_key_source.site_serving_the_widget``), else the workspace's own settings. Stored callback
    destinations ``sent`` does not name are kept (``_keeps_unseen_destinations``). Destinations ``sent`` names
    meet the check the Sites route runs (``check_callback_settings``) first: refused, nothing is written."""
    from core.models.workspaces import Workspace
    from modules.policy.ai_disclosure import AIDisclosureRejected, validate_settings
    from modules.tools.discovery.widget_key_source import set_on_site, site_serving_the_widget
    from services.destinations.callback_checks import CallbackDestinationsRefused, check_callback_settings

    site = site_serving_the_widget(db, workspace_id)
    ws = None if site is not None else db.query(Workspace).filter(Workspace.id == workspace_id).first()
    if site is None and ws is None:
        return {"success": False, "error": "Workspace not found"}
    stored = (site if site is not None else ws).settings or {}
    value = _keeps_unseen_destinations(key, sent, stored)
    updated = {**stored, key: value}
    try:
        validate_settings(updated)
        check_callback_settings({key: sent}, stored=stored, db=db, workspace_id=workspace_id)  # the Sites route's check
    except (AIDisclosureRejected, CallbackDestinationsRefused) as exc:
        return {"success": False, "error": str(exc)}  # the rule's own sentence, for the person who set it
    if site is not None:
        return set_on_site(db, workspace_id, site, key, value)
    ws.settings = updated
    db.commit()
    return {"success": True, "key": key, "config": value, "previous": stored.get(key)}


def _answer_as_this_turn_sees(key: str, answer: Dict[str, Any]) -> Dict[str, Any]:
    """A change's answer with its ``config`` and ``previous`` as this turn may read them (``_as_this_turn_sees``);
    a refusal or failure as it is."""
    if answer.get("success") is not True:
        return answer
    return {**answer, "config": _as_this_turn_sees(key, answer.get("config")),
            "previous": _as_this_turn_sees(key, answer.get("previous"))}


@a_keys_widget_change  # PRD-299 wave 3: a server key sets the two visitor settings, in the widget's shape
async def update_widget_config(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Set one public widget-config key where the widget is served from. Fail-closed: non-whitelisted keys are
    refused, and so is a person driving the call who does not hold ``workspace:manage``."""
    refusal = _driver_may_not_change(db, workspace_id, params)
    if refusal is not None:
        return refusal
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
        return _answer_as_this_turn_sees(key, _set_where_served(db, workspace_id, key, value))
    except Exception:  # noqa: BLE001 — logged; the caller reads one plain sentence
        db.rollback()
        logger.exception("[widgets] update_widget_config failed for workspace %s", workspace_id)
        return {"success": False, "error": NOT_SAVED}
