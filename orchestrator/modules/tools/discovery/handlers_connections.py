"""PRD-286 Wave 4 (US-401, §4.6): Auto connects and disconnects the workspace's apps.

``platform_connect_app`` goes the one way the Tools page's Connect goes
(``api.composio_connect.connect_workspace_app``): an app that needs no sign-in, or that Composio
already holds a live account for, is connected at once; any other gets a Composio sign-in link,
which works for ``SIGN_IN_LINK_MINUTES``, with the same callback address the Connect button
uses. The link may be opened in a browser that is not the signed-in web app: the callback then
cannot post, the row stays ``pending``, and the next listing settles it from Composio's record.
So the answer to a sign-in is never "connected"; Auto checks with
``platform_list_connected_apps`` before saying it is.

``platform_disconnect_app`` goes the one way Disconnect goes
(``api.composio_connect.disconnect_workspace_app``), and names the agents that keep the app
assigned (``core.composio.workspace_apps.agents_by_app``: the agents in use). An app the workspace
does not hold is refused before the owner is asked (``disconnect_refused_before_the_card``, run by
``owner_only``), so no one approves a disconnect that would change nothing.

Both name the app as the catalogue does: by its name or its display name, in any case. An empty
catalogue is not "no such app": it was never synced on this server, and the answer says who can.

Who may: both actions are ``admin_only`` (the REST routes need ``workspace:manage``), so the
executor's admin gate refuses anyone but a workspace owner or admin before a handler runs. The
Composio calls are synchronous, so they run in the threadpool. Every answer names the app and
carries no exception text; the detail goes to the log.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import func, or_
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from core.composio.pending_connections import SIGN_IN_LINK_MINUTES

logger = logging.getLogger(__name__)

STATUS_CONNECTED = "connected"
STATUS_DISCONNECTED = "disconnected"
NOT_CONFIGURED = 400  # connect_workspace_app's answer when Composio is not configured
NO_ENTITY = 404  # disconnect_workspace_app's answer for an app the workspace did not hold

NO_APP_NAMED = "Say which app: app_name is the app's name in the catalogue, for example GMAIL."
NOT_SET_UP = "Integrations are not set up on this Automatos server, so {app} cannot be connected or disconnected."
DISCONNECT_APP = "platform_disconnect_app"
CONNECTED_WORD, DISCONNECTED_WORD = "connected", "disconnected"  # what NOT_IN_CATALOGUE says could not be done
NOT_IN_CATALOGUE = "{app} is not in the app catalogue, so it cannot be {done}. Check the app's name."
CATALOGUE_NOT_SYNCED = ("The app catalogue has not been synced on this Automatos server yet, so {app} cannot be "
                        "connected. A system admin can press Sync on Tools & Integrations.")
NOT_CONNECTED = "{app} is not connected to this workspace, so nothing was disconnected."
COULD_NOT_START = "Could not start connecting {app}. Nothing was changed; try again in a moment."
CONNECTED_SAID = "{app} is connected for this workspace."
# The messages are in plain words for the person (a blank reply's account shows them, turn_account._line);
# what Auto must do with a sign-in link is its ``note``.
SIGN_IN_SAID = "{app} needs a sign-in: open the link to connect it. The link works for {minutes} minutes."
SIGN_IN_NOTE = ("Give the person connect_url. {app} is connected only once they finish signing in: check with "
                "platform_list_connected_apps before saying it is connected.")
DISCONNECTED_SAID = "{app} is disconnected. {agents}"
DISCONNECTED_ALIAS_SAID = "{app} ({alias}) is disconnected. Other {app} bindings remain active for this workspace."
AGENTS_KEEP_IT = "These agents keep it assigned and cannot use it until it is connected again: {names}."
NO_AGENT_HAS_IT = "No agent has it assigned."


def _app_name(params: Dict[str, Any]) -> str:
    """The app the call names, as the catalogue and the connection rows hold it: upper-case."""
    return str(params.get("app_name") or "").strip().upper()


def _refusal(message: str) -> Dict[str, Any]:
    return {"success": False, "error": message}


def _catalogue_entry(db: Session, app: str) -> Optional[Any]:
    """The app's catalogue entry (the global Composio app cache) by its name or its display name,
    in any case ('GOOGLE DRIVE' finds GOOGLEDRIVE shown as Google Drive), or None when it holds none."""
    from core.models.composio_cache import ComposioAppCache

    names = {app, app.replace(" ", "_")}
    return (db.query(ComposioAppCache)
            .filter(or_(func.upper(ComposioAppCache.app_name).in_(names), func.upper(ComposioAppCache.display_name) == app))
            .order_by(ComposioAppCache.app_name).first())


def catalogue_name(db: Optional[Session], app: str) -> str:
    """The app as the catalogue and the rows name it ('GOOGLE DRIVE' is GOOGLEDRIVE); ``app`` when
    the catalogue holds no such app, or there is no session to read it with."""
    cached = _catalogue_entry(db, app) if db is not None and app else None
    return str(cached.app_name).upper() if cached is not None else app


def _catalogue_synced(db: Session) -> bool:
    """Whether the catalogue holds any app: an empty one was never synced on this server."""
    from core.models.composio_cache import ComposioAppCache

    return db.query(ComposioAppCache.id).first() is not None


def _not_catalogued(db: Session, app: str, done: str) -> str:
    """Why an app the catalogue does not hold cannot be connected: never synced, or no such app."""
    return NOT_IN_CATALOGUE.format(app=app, done=done) if _catalogue_synced(db) else CATALOGUE_NOT_SYNCED.format(app=app)


def _shown(app: str, cached: Optional[Any]) -> str:
    """The app's display name: the catalogue's, else its name in words ('GOOGLE_DRIVE' → 'Google Drive')."""
    named = getattr(cached, "display_name", None) if cached is not None else None
    return str(named).strip() if named and str(named).strip() else app.replace("_", " ").title()


def named_in_catalogue(db: Session, app: str) -> Tuple[str, Optional[str]]:
    """The app as the catalogue names it and its display name ('GOOGLE DRIVE' is GOOGLEDRIVE, shown as
    Google Drive); ``(app, None)`` when the catalogue holds no such app. One read."""
    cached = _catalogue_entry(db, app) if app else None
    return (str(cached.app_name).upper(), _shown(app, cached)) if cached is not None else (app, None)


def _integrations_on() -> bool:
    from core.composio.client import composio_available

    return composio_available()


def _connect_choice(params: Dict[str, Any]) -> Optional[Any]:
    alias = str(params.get("alias") or "").strip() or None
    scope_tier = str(params.get("scope_tier") or "").strip() or None
    if not alias and not scope_tier:
        return None
    from types import SimpleNamespace

    return SimpleNamespace(alias=alias, scope_tier=scope_tier)


def _connect_answer(app: str, shown: str, answer: Dict[str, Any]) -> Dict[str, Any]:
    """The connect route's answer as Auto relays it: an empty link means connected."""
    from modules.tools.execution.call_effects import SIGN_IN_NEEDED  # the one name the claims and the card read

    named: Dict[str, Any] = {"success": True, "app_name": app, "display_name": shown}
    if answer.get("alias") and answer["alias"] != "default":
        named["alias"] = answer["alias"]
    if answer.get("scope_tier") and answer["scope_tier"] != "standard":
        named["scope_tier"] = answer["scope_tier"]
    link = answer.get("redirect_url") or ""
    if not link:
        return {**named, "status": STATUS_CONNECTED, "message": CONNECTED_SAID.format(app=shown)}
    return {**named, "status": SIGN_IN_NEEDED, "connect_url": link,
            "expires_in_minutes": SIGN_IN_LINK_MINUTES,
            "message": SIGN_IN_SAID.format(app=shown, minutes=SIGN_IN_LINK_MINUTES),
            "note": SIGN_IN_NOTE.format(app=shown)}


async def connect_app(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_connect_app: connect an app (or named alias/scope_tier) for the workspace."""
    from api.composio_connect import connect_workspace_app

    app = _app_name(params)
    if not app:
        return _refusal(NO_APP_NAMED)
    if not _integrations_on():
        return _refusal(NOT_SET_UP.format(app=app))
    cached = await run_in_threadpool(_catalogue_entry, db, app)
    if cached is None:
        return _refusal(await run_in_threadpool(_not_catalogued, db, app, CONNECTED_WORD))
    app, shown = str(cached.app_name).upper(), _shown(app, cached)
    choice = _connect_choice(params)
    try:
        answer = (
            await run_in_threadpool(connect_workspace_app, db, workspace_id, app, choice)
            if choice is not None
            else await run_in_threadpool(connect_workspace_app, db, workspace_id, app)
        )
    except HTTPException as refused:
        if refused.status_code == 422:
            return _refusal(str(refused.detail))
        reason = NOT_SET_UP if refused.status_code == NOT_CONFIGURED else COULD_NOT_START
        return _refusal(reason.format(app=shown))
    return _connect_answer(app, shown, answer)


def _agents_keeping(db: Session, workspace_id: UUID, app: str) -> List[str]:
    """The names of this workspace's agents in use that can use the app (ticked or inheriting every app)."""
    from core.composio.workspace_apps import agents_who_can_use_apps

    return [str(agent["name"]) for agent in agents_who_can_use_apps(db, workspace_id, [app]).get(app, [])]


def _held(db: Session, workspace_id: UUID, app: str, *, alias: Optional[str] = None) -> bool:
    """Whether the workspace holds the app (and optional alias): a row that is not ``disconnected``."""
    from api import composio_connect

    manager = composio_connect.EntityManager(db)
    entity = manager.get_entity_by_workspace(workspace_id)
    if not entity:
        return False
    if alias is not None:
        return composio_connect.holds_app(manager, entity, app, alias=alias)
    return composio_connect.holds_app(manager, entity, app)


def _disconnect_checked(db: Session, workspace_id: UUID, params: Dict[str, Any]
                        ) -> Tuple[str, Optional[Any], Optional[str]]:
    """(the app as the rows hold it, its catalogue entry, why it cannot be disconnected or None).
    An empty catalogue names no app either way, so the workspace's rows decide."""
    from core.composio.scope_tiers import normalize_alias

    app = _app_name(params)
    if not app:
        return app, None, NO_APP_NAMED
    if not _integrations_on():
        return app, None, NOT_SET_UP.format(app=app)
    raw_alias_param = params.get("alias")
    clean_alias: Optional[str] = None
    if raw_alias_param is not None:
        raw_alias = str(raw_alias_param).strip()
        if not raw_alias:
            return app, None, "Connection alias must not be blank."
        try:
            clean_alias = normalize_alias(raw_alias)
        except ValueError as exc:
            return app, None, str(exc)
    cached = _catalogue_entry(db, app)
    if cached is None and _catalogue_synced(db):
        return app, None, NOT_IN_CATALOGUE.format(app=app, done=DISCONNECTED_WORD)
    app = str(cached.app_name).upper() if cached is not None else app
    held = _held(db, workspace_id, app, alias=clean_alias) if clean_alias is not None else _held(db, workspace_id, app)
    if not held:
        label = f"{_shown(app, cached)} ({clean_alias})" if clean_alias else _shown(app, cached)
        return app, cached, NOT_CONNECTED.format(app=label)
    return app, cached, None


def disconnect_refused_before_the_card(db: Any, workspace_id: Any, action: str,
                                       params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """platform_disconnect_app's refusal, read before the owner is asked to approve it (F091:
    nothing is asked that the click could not do), else None. A read that fails leaves the card
    standing: the handler checks again on the click."""
    if action != DISCONNECT_APP or db is None:
        return None
    try:
        refusal = _disconnect_checked(db, workspace_id, params)[2]
    except Exception:
        logger.exception("[DISCONNECT] Could not check %s before the card", params.get("app_name"))
        return None
    return _refusal(refusal) if refusal else None


def _disconnect(db: Session, workspace_id: UUID, app: str, alias: Optional[str] = None) -> Dict[str, Any]:
    """The route's disconnect, with the Composio client the shared Connect uses."""
    from api import composio_connect

    if alias:
        return composio_connect.disconnect_workspace_app(
            db, workspace_id, app, composio_connect.get_composio_client(), alias=alias,
        )
    return composio_connect.disconnect_workspace_app(db, workspace_id, app, composio_connect.get_composio_client())


async def disconnect_app(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_disconnect_app: disconnect an app (or single alias) the way Disconnect does."""
    app, cached, refusal = await run_in_threadpool(_disconnect_checked, db, workspace_id, params)
    if refusal:
        return _refusal(refusal)
    shown = _shown(app, cached)
    raw_alias_param = params.get("alias")
    alias = str(raw_alias_param).strip().lower() if raw_alias_param is not None else None
    try:
        await run_in_threadpool(_disconnect, db, workspace_id, app, alias)
    except HTTPException as refused:
        return _refusal(NOT_CONNECTED.format(app=shown) if refused.status_code == NO_ENTITY else str(refused.detail))
    still_held = bool(alias) and await run_in_threadpool(_held, db, workspace_id, app)
    agents = [] if still_held else await run_in_threadpool(_agents_keeping, db, workspace_id, app)
    if still_held:
        msg = DISCONNECTED_ALIAS_SAID.format(app=shown, alias=alias)
    else:
        said = AGENTS_KEEP_IT.format(names=", ".join(agents)) if agents else NO_AGENT_HAS_IT
        msg = DISCONNECTED_SAID.format(app=shown, agents=said)
    out: Dict[str, Any] = {
        "success": True, "status": STATUS_DISCONNECTED, "app_name": app, "display_name": shown,
        "agents": agents, "message": msg,
    }
    if alias:
        out["alias"] = alias
    return out


__all__ = ["DISCONNECT_APP", "catalogue_name", "connect_app", "disconnect_app", "disconnect_refused_before_the_card"]
