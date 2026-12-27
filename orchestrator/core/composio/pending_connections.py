"""A pending connection settles from Composio's own record of the attempt (F258).

Connect makes a Composio sign-in link and leaves the workspace's row ``pending``.
Three listings settle such a row: ``GET /api/tools/connected`` (the Tools page),
``POST /api/tools/refresh-connections`` and ``GET /api/composio/connections``.
On 3 Oct 2026 FAL_AI and KIEAI stayed ``pending`` for good: Composio had marked
both attempts EXPIRED ("Authorization was started but not completed within 10
minutes"), and the listings only looked for an ACTIVE or INITIATED account, so an
ended attempt read as "not yet". Two of them also counted INITIATED as connected,
but Composio's INITIATED means the user hasn't finished, and only ACTIVE runs tools.

Each listing now settles the row from the app's attempts: an ACTIVE account means
``active``; otherwise a newest attempt that EXPIRED, FAILED or was made INACTIVE
means ``disconnected`` (not connected, so Connect is offered again, PRD-286 R2);
anything else, or no attempt yet, stays ``pending``.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, NamedTuple, Optional

from core.composio.auth_config_lookup import every_toolkit_account

logger = logging.getLogger(__name__)

PENDING = "pending"
CONNECTED = "active"
DISCONNECTED = "disconnected"  # PRD-286 R2, R5: an ended sign-in and a Disconnect
# PRD-286 Wave 5 (§4.7): was connected, and the provider ended the sign-in. Written only by
# core.composio.expired_connections.mark_expired; not connected (R7), so Connect signs in again.
EXPIRED = "expired"

# Composio's connected-account statuses (docs.composio.dev → Connected Accounts).
COMPOSIO_CONNECTED = "ACTIVE"
COMPOSIO_ENDED = frozenset({"EXPIRED", "FAILED", "INACTIVE"})
NO_SIGN_IN_SCHEME = "NO_AUTH"  # the one auth scheme of an app that needs no sign-in (e.g. composio_search)
# How long a Composio sign-in link works: an attempt not finished in time ends EXPIRED ("Authorization
# was started but not completed within 10 minutes", the docstring above). Auto tells the person (PRD-286 §4.6).
SIGN_IN_LINK_MINUTES = 10


class Settled(NamedTuple):
    """A pending row after settling: its status and its Composio account id."""

    status: str
    connection_id: Optional[str]


def is_pending(connection: Dict[str, Any]) -> bool:
    """Whether a workspace connection row is waiting on a Composio sign-in."""
    return (connection.get("status") or "").lower() == PENDING


def app_attempts(client: Any, entity_id: str, app_name: str, auth_config_id: Optional[str]) -> List[Any]:
    """Composio's connected accounts for this workspace's app, newest first: under the
    auth config the connect flow stored when there is one (the exact key), else every
    account for the toolkit."""
    query: Dict[str, Any] = {
        "user_ids": [entity_id],
        "toolkit_slugs": [app_name.lower()],
        "order_by": "created_at",
        "order_direction": "desc",
    }
    if auth_config_id:
        query["auth_config_ids"] = [auth_config_id]
    items = getattr(client.composio.connected_accounts.list(**query), "items", None) or []
    return sorted(items, key=lambda account: str(getattr(account, "created_at", "") or ""), reverse=True)


def _status(account: Any) -> str:
    return str(getattr(account, "status", "") or "").upper()


def _first_live(accounts: List[Any]) -> Optional[Any]:
    return next((a for a in accounts if _status(a) == COMPOSIO_CONNECTED), None)


def live_account(client: Any, entity_id: str, app_name: str, auth_config_id: Optional[str]) -> Optional[Any]:
    """The workspace's ACTIVE Composio account for the app, if any (PRD-286 R3): Connect on
    such an app needs no sign-in. The stored auth config is asked first (or the toolkit's
    first page when none is stored); when that finds none, every account of the toolkit,
    every page, is asked once more, so a live account under another config, or past the
    first page, is still found. Raises what the Composio lookups raise."""
    found = _first_live(app_attempts(client, entity_id, app_name, auth_config_id))
    return found if found is not None else _first_live(every_toolkit_account(client.composio, entity_id, app_name))


def connect_row(
    entity_manager: Any, entity: Dict[str, Any], app_name: str, account_id: str,
    on_connected: Optional[Callable[[], None]] = None,
    *,
    alias: Optional[str] = None,
) -> Settled:
    """Make the row connected to Composio's ACTIVE account. The change is conditional
    (``mark_connected``): ``on_connected`` runs only for the call that made it, never for a
    second one of the same row (PRD-286 R8)."""
    changed = (
        entity_manager.mark_connected(entity["id"], app_name, account_id, alias=alias)
        if alias is not None
        else entity_manager.mark_connected(entity["id"], app_name, account_id)
    )
    if changed and on_connected is not None:
        on_connected()
    return Settled(CONNECTED, account_id)


def needs_no_sign_in(auth_schemes: Any) -> bool:
    """Whether an app's auth schemes (the catalogue's ``auth_schemes``) say it needs no sign-in:
    ``NO_AUTH`` and nothing else, the rule ``ComposioClient.is_no_auth_app`` applies."""
    schemes = [str(s).upper() for s in auth_schemes] if isinstance(auth_schemes, list) else []
    return schemes == [NO_SIGN_IN_SCHEME]


def activate_no_sign_in(
    entity_manager: Any,
    entity_id: Any,
    app_name: str,
    *,
    commit: bool = True,
    alias: Optional[str] = None,
    scope_tier: Optional[str] = None,
    inheritable: Optional[bool] = None,
    is_default: Optional[bool] = None,
) -> None:
    """The no-sign-in activation: an app that needs no sign-in (only ``NO_AUTH``) is ``active`` at
    once. Connect and an install both make it through here. ``commit=False`` only flushes, for a
    caller inside a transaction of its own (an install), which commits it with the rest."""
    extra = {
        k: v for k, v in (
            ("alias", alias), ("scope_tier", scope_tier),
            ("inheritable", inheritable), ("is_default", is_default),
        )
        if v is not None
    }
    entity_manager.add_connection(entity_id=entity_id, app_name=app_name, status=CONNECTED, commit=commit, **extra)


def _claimed_sibling_ids(
    entity_manager: Any, entity: Dict[str, Any], app_name: str, target_alias: str,
) -> set[str]:
    """Composio account IDs already bound to other non-disconnected aliases of ``(entity, app)``."""
    getter = getattr(entity_manager, "get_entity_connections", None)
    if not callable(getter) or entity.get("id") is None:
        return set()
    app = (app_name or "").upper()
    rows = getter(str(entity["id"])) or []
    return {
        str(c["connection_id"])
        for c in rows
        if (c.get("app_name") or "").upper() == app
        and (c.get("alias") or "default").strip().lower() != target_alias
        and (c.get("status") or "").lower() == CONNECTED
        and c.get("connection_id")
    }


def settle_pending(
    entity_manager: Any, client: Any, entity: Dict[str, Any], app_name: str, auth_config_id: Optional[str],
    on_connected: Optional[Callable[[], None]] = None,
    *,
    alias: Optional[str] = None,
) -> Settled:
    """Settle one pending row from Composio's record, writing any change to the row. The
    change to ``active`` is conditional (``mark_connected``): ``on_connected`` runs only
    for the call that made it, never for a second settle of the same row (PRD-286 R8)."""
    target_alias = (alias or "default").strip().lower()
    claimed = _claimed_sibling_ids(entity_manager, entity, app_name, target_alias)
    attempts = [
        a for a in app_attempts(client, entity["composio_entity_id"], app_name, auth_config_id)
        if getattr(a, "id", None) not in claimed
    ]
    account = _first_live(attempts)
    if account is not None:
        return connect_row(entity_manager, entity, app_name, account.id, on_connected, alias=alias)
    newest = attempts[0] if attempts else None
    if newest is not None and _status(newest) in COMPOSIO_ENDED:
        if alias is not None:
            entity_manager.update_connection_status(
                entity_id=entity["id"], app_name=app_name, status=DISCONNECTED, alias=alias, connection_id=None,
            )
        else:
            entity_manager.update_connection_status(
                entity_id=entity["id"], app_name=app_name, status=DISCONNECTED, connection_id=None,
            )
        logger.info(
            "[F258] %s: Composio's attempt %s ended %s (%s); Connect is offered again",
            app_name, newest.id, _status(newest), getattr(newest, "status_reason", None) or "no reason given",
        )
        return Settled(DISCONNECTED, None)
    return Settled(PENDING, None)
