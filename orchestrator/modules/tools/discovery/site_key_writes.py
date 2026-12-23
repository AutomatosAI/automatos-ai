"""PRD-299 Wave 4 (widgets): what ``platform_create_site`` and ``platform_update_site`` take, and what a server key
holding ``widgets:write`` does with them.

A Site is a storefront the chat widget runs on. The oldest Site of a workspace is its default
(``services.sites.get_default_site``): the widget is served from its settings and its AI notice names it
(``api.widgets.config.resolve_widget_source``). For every caller, as ``POST /api/sites`` and
``PATCH /api/sites/{site_id}`` take them (``create_refusal``, ``update_refusal``):

- a new Site's ``type`` is one of ``core.models.sites.SITE_TYPES``, its ``display_name`` 1 to 255 characters
  (not blank), its ``external_id`` (the store's own id) at most 255; a Site of the same type and store id
  already in the workspace is refused in a sentence, never left to the database's unique rule. A new Site
  starts with empty settings: the actions take none, so the widget is served as it was;
- a change names a Site of the workspace by its id (else ``SITE_NOT_FOUND``, the same sentence for another
  workspace's Site and for none), and sets ``display_name`` or ``status`` (one of
  ``services.sites.USER_SETTABLE_STATUSES``), or is refused with the route's ``NO_FIELDS``.

On a server key's turn:

- **The call is put to the rule before anyone is asked** (``key_rule``, which ``key_pre_ask`` runs): the
  checks above, and a workspace already holding ``MAX_SITES_FOR_A_KEY`` Sites is refused a key's new one. The
  same rule runs again on the run after a person's yes (``held_to_the_keys_rule``).
- **What visitors would see waits for a person** (``key_waits``): a first Site, which becomes the default; a
  rename of the default Site, whose name the widget speaks for. A later Site, a status change and a rename of
  any other Site run on the call: nothing serves them to visitors.
- **The card names the Site** (``site_targets``): its name and type, and what the call does to it.
- **The answer** gives the Site as ``site_key_view`` gives it to a key, and a failure the handler did not word
  reads as ``site_key_view.SITES_UNREAD``. A Site has no maker column: the tool log records the call as the
  key's (``tool_execution_logs``, source ``server_key``), the approval too for a call that waited, and the
  server log names the key (``server_key_principal``).

Every other turn runs each handler under the field checks alone.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.orm import Session

from modules.tools.discovery.site_key_view import (READ_SENTENCES, SITE_ID_NOT_A_UUID, SITE_NOT_FOUND,
                                                   answer_as_a_key_reads)

logger = logging.getLogger(__name__)

Handler = Callable[[Session, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

CREATE = "platform_create_site"
UPDATE = "platform_update_site"
SITE_ID, DISPLAY_NAME, STATUS, TYPE, EXTERNAL_ID = "site_id", "display_name", "status", "type", "external_id"
NAME_MAX_CHARS = 255  # sites.display_name and sites.external_id
MAX_SITES_FOR_A_KEY = 10
SITE_NOUN = "Site"

TYPE_UNKNOWN = "type is one of shopify, wix, woocommerce or custom."
NAME_REQUIRED = f"display_name is the Site's name: 1 to {NAME_MAX_CHARS} characters, not blank."
EXTERNAL_ID_REFUSED = f"external_id is the store's own id, as text of at most {NAME_MAX_CHARS} characters."
SITE_EXISTS = "A Site of this type with this store id is already in the workspace. Nothing was created."
TOO_MANY_SITES = (f"The workspace already holds {MAX_SITES_FOR_A_KEY} Sites, the most a server key adds. "
                  "Nothing was created.")
NO_FIELDS = "No fields to update"  # the route's own sentence
STATUS_UNKNOWN = "status is active, paused or disconnected."
RULE_UNREAD = "The workspace's Sites could not be read just now, so nothing was asked or changed. Try again later."
SITE_NOT_SAVED = "The Site could not be saved just now. Try again later."
WRITE_SENTENCES = READ_SENTENCES | frozenset({TYPE_UNKNOWN, NAME_REQUIRED, EXTERNAL_ID_REFUSED, SITE_EXISTS,
                                             TOO_MANY_SITES, NO_FIELDS, STATUS_UNKNOWN, RULE_UNREAD, SITE_NOT_SAVED})


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def workspace_uuid(workspace_id: Any) -> UUID:
    return workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))


def site_uuid(said: Any) -> Optional[UUID]:
    """The Site id ``said`` names (a UUID, or its text); None for anything else."""
    if isinstance(said, UUID):
        return said
    try:
        return UUID(said) if isinstance(said, str) else None
    except ValueError:
        return None


def site_name(said: Any) -> Optional[str]:
    """A name as stored: the text stripped, when it is 1 to ``NAME_MAX_CHARS`` characters; else None."""
    if not isinstance(said, str) or not said.strip() or len(said.strip()) > NAME_MAX_CHARS:
        return None
    return said.strip()


def store_id(said: Any) -> Any:
    """The store id as stored: None for none (or blank), the text stripped; ``False`` when it is refused."""
    if said is None or (isinstance(said, str) and not said.strip()):
        return None
    if not isinstance(said, str) or len(said.strip()) > NAME_MAX_CHARS:
        return False
    return said.strip()


def _same_site_held(db: Session, workspace_id: UUID, site_type: str, external_id: Optional[str]) -> bool:
    """Whether a Site of ``site_type`` and ``external_id`` is in the workspace (its unique rule; a Site with no
    store id is never the same as another)."""
    from core.models.sites import Site

    if external_id is None:
        return False
    found = db.query(Site.id).filter(Site.workspace_id == workspace_id, Site.type == site_type,
                                     Site.external_id == external_id).first()
    return found is not None


def create_refusal(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Optional[str]:
    """Why a new Site is refused, for every caller (see the module); None when it may be made."""
    from core.models.sites import SITE_TYPES

    if params.get(TYPE) not in SITE_TYPES:
        return TYPE_UNKNOWN
    if site_name(params.get(DISPLAY_NAME)) is None:
        return NAME_REQUIRED
    external_id = store_id(params.get(EXTERNAL_ID))
    if external_id is False:
        return EXTERNAL_ID_REFUSED
    if _same_site_held(db, workspace_uuid(workspace_id), params[TYPE], external_id):
        return SITE_EXISTS
    return None


def update_refusal(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Optional[str]:
    """Why a change to a Site is refused, for every caller (see the module); None when it may be made."""
    from services.sites import USER_SETTABLE_STATUSES, get_site

    site_id = site_uuid(params.get(SITE_ID))
    if site_id is None:
        return SITE_ID_NOT_A_UUID
    name, status = params.get(DISPLAY_NAME), params.get(STATUS)
    if name is None and status is None:
        return NO_FIELDS
    if name is not None and site_name(name) is None:
        return NAME_REQUIRED
    if status is not None and status not in USER_SETTABLE_STATUSES:
        return STATUS_UNKNOWN
    return SITE_NOT_FOUND if get_site(db, workspace_uuid(workspace_id), site_id) is None else None


def _sites_held(db: Session, workspace_id: Any) -> int:
    from core.models.sites import Site

    return int(db.query(func.count(Site.id)).filter(Site.workspace_id == workspace_uuid(workspace_id)).scalar() or 0)


def refusal_for_a_key(db: Session, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[str]:
    """Why a server key's call is refused: the field checks, and a key's new Site past ``MAX_SITES_FOR_A_KEY``."""
    if action == UPDATE:
        return update_refusal(db, workspace_id, params)
    refusal = create_refusal(db, workspace_id, params)
    if refusal is None and _sites_held(db, workspace_id) >= MAX_SITES_FOR_A_KEY:
        return TOO_MANY_SITES
    return refusal


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule ``key_pre_ask`` puts a key's Site write to before anybody is asked: None when the call may go
    on, else the refusal that is its answer. Fails closed: a rule that cannot read the Sites refuses."""
    from starlette.concurrency import run_in_threadpool

    if action not in (CREATE, UPDATE):
        return None
    try:
        said = await run_in_threadpool(refusal_for_a_key, db, workspace_id, action,
                                       params if isinstance(params, dict) else {})
    except Exception:  # noqa: BLE001 — logged; fails closed: nothing is asked about a call not judged
        logger.exception("[sites] the rule for a server key's %s could not read the Sites", action)
        said = RULE_UNREAD
    return _failed(said) if said else None


def key_waits(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> bool:
    """Whether a key's call waits for a person (``key_waits.this_call_waits`` asks only on a key's turn): a new
    Site when the workspace has none (it becomes the default); a rename of the default Site. Anything else runs
    on the call. A call naming no Site it can judge waits (its rule refuses it anyway)."""
    from services.sites import get_default_site

    default = get_default_site(db, workspace_uuid(workspace_id))
    if action == CREATE:
        return default is None
    if action != UPDATE:
        return True
    if params.get(DISPLAY_NAME) is None:
        return False
    site_id = site_uuid(params.get(SITE_ID))
    return default is None or site_id is None or default.id == site_id


def _card_label(action: str, site_type: Any, params: Dict[str, Any]) -> str:
    """What the card says the call does to the Site."""
    if action == CREATE:
        return f"new {site_type} Site: the chat widget is served from it and its AI notice names it"
    changes = [f"renamed to '{site_name(params.get(DISPLAY_NAME))}'" if params.get(DISPLAY_NAME) else "",
               f"status set to {params.get(STATUS)}" if params.get(STATUS) else ""]
    return f"{site_type} Site the chat widget is served from, " + " and ".join(c for c in changes if c)


def site_targets(db: Any, workspace_id: Any, params: Any, action: Optional[str]) -> List[Any]:
    """On a server key's turn, the Site a ``platform_create_site`` or ``platform_update_site`` card names: by
    its name and type, with what the call does to it, as a found ``subject_targets.Target``. Nothing on any
    other turn, for any other action, for a call the rule refuses, or when the lookup fails (logged)."""
    if action not in (CREATE, UPDATE) or not _server_key_turn() or not isinstance(params, dict):
        return []
    from modules.tools.execution.subject_targets import NAME_CHARS, Target

    if action == CREATE:
        name = site_name(params.get(DISPLAY_NAME))
        return [Target(DISPLAY_NAME, None, SITE_NOUN, name[:NAME_CHARS],
                       _card_label(CREATE, params.get(TYPE), params))] if name else []
    from services.sites import get_site

    site_id = site_uuid(params.get(SITE_ID))
    try:
        site = get_site(db, workspace_uuid(workspace_id), site_id) if site_id is not None else None
    except Exception:  # noqa: BLE001 — logged; the card names no Site rather than failing the ask
        logger.exception("[sites] the Site a server key's change card names could not be looked up")
        return []
    if site is None:
        return []
    return [Target(SITE_ID, str(site.id), SITE_NOUN, str(site.display_name)[:NAME_CHARS],
                   _card_label(UPDATE, site.type, params))]


def _the_keys_record(action: str, answer: Dict[str, Any]) -> None:
    """Name the key in the server log beside what it made or changed (a Site has no maker column)."""
    from core.security.surface import server_key_principal

    site = answer.get("site") if isinstance(answer.get("site"), dict) else {}
    logger.info("[sites] %s ran %s on Site %s", server_key_principal(), action, site.get("id"))


def held_to_the_keys_rule(action: str) -> Callable[[Handler], Handler]:
    """Wrap a Site write: on a server key's turn the call meets ``refusal_for_a_key`` again (the run after a
    person's yes included), and its answer is read as ``site_key_view`` gives it to a key. Every other turn
    runs the handler as it is."""
    def decorate(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            given = params if isinstance(params, dict) else {}
            if not _server_key_turn():
                return await handler(db, workspace_id, given)
            try:
                refusal = refusal_for_a_key(db, workspace_id, action, given)
            except Exception:  # noqa: BLE001 — logged; fails closed: nothing is made or changed
                logger.exception("[sites] a server key's %s could not read the Sites", action)
                refusal = RULE_UNREAD
            if refusal:
                return _failed(refusal)
            answer = await handler(db, workspace_id, given)
            if answer.get("success"):
                _the_keys_record(action, answer)
            return answer_as_a_key_reads(answer, WRITE_SENTENCES)
        return wrapped
    return decorate


__all__ = ["CREATE", "EXTERNAL_ID_REFUSED", "MAX_SITES_FOR_A_KEY", "NAME_REQUIRED", "NO_FIELDS", "RULE_UNREAD",
           "SITE_EXISTS", "SITE_NOT_SAVED", "STATUS_UNKNOWN", "TOO_MANY_SITES", "TYPE_UNKNOWN", "UPDATE",
           "WRITE_SENTENCES", "create_refusal", "held_to_the_keys_rule", "key_rule", "key_waits", "refusal_for_a_key", "site_name",
           "site_targets", "site_uuid", "store_id", "update_refusal", "workspace_uuid"]
