"""Pieces of the GET /api/workspaces/current answer (PRD-266 US-017c).

``api/workspaces.py`` is over AGENTS.md's 800-line limit and may not grow, so the
parts of the route's answer that are more than a field read live here:

* ``masked_settings``: the workspace settings with each integration token
  masked, as the route has always shown them (moved out unchanged);
* ``ai_providers_or_none``: the AI providers this workspace's data goes to
  (``services.ai_providers``, D23), or ``None`` when they cannot be read;
* ``caller_role``: the caller's role there, and whether they are shown the webhook address, from one
  read of the role;
* ``webhook_fields``: the workspace's webhook address and key, for a caller who is shown them.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Tuple

from sqlalchemy.orm import Session

from config import config
from core import editions
from core.auth import workspace_permission
from core.auth.super_admin import SUPER_ADMIN_ROLE
from modules.policy.roles import WorkspaceRole, workspace_has_permission
from services import ai_providers
from services.mobile.urls import MobileUrlError, web_url

logger = logging.getLogger(__name__)

# An integration value is masked when its key names a token and it is longer
# than this; the mask keeps this many characters at each end.
TOKEN_MASK_MIN_LENGTH = 8
TOKEN_MASK_KEEP = 4
TOKEN_MASK_FILL = "..."
TOKEN_KEY_MARKER = "token"

# The workspace's webhook address: the install's public address (this one when none is set), then
# this path, then the workspace's key.
LOCAL_BACKEND_URL = "http://localhost:8000"
WORKSPACE_WEBHOOK_PATH = "/api/webhooks/ws/"


def masked_settings(settings: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """A new copy of the workspace settings with every integration token masked.

    A string value under an ``integrations`` key that names a token, longer than
    8 characters, shows its first 4 and last 4 around ``...``; every other value
    is as it was. ``integrations`` is always present in the answer.
    """
    current = dict(settings or {})
    integrations = dict(current.get("integrations", {}))
    masked = {key: _masked_value(key, value) for key, value in integrations.items()}
    return {**current, "integrations": masked}


def _masked_value(key: str, value: Any) -> Any:
    """The value as the GET answer shows it: a token string is masked, anything else unchanged."""
    if isinstance(value, str) and len(value) > TOKEN_MASK_MIN_LENGTH and TOKEN_KEY_MARKER in key:
        return value[:TOKEN_MASK_KEEP] + TOKEN_MASK_FILL + value[-TOKEN_MASK_KEEP:]
    return value


def ai_providers_or_none(db: Session, workspace_id: Any) -> Optional[List[Dict[str, str]]]:
    """The workspace's AI providers, or ``None`` when they cannot be read (logged at ERROR).

    ``None`` means unknown and ``[]`` means none. A read failure never fails the
    route: the web app depends on the rest of its answer.
    """
    try:
        return ai_providers.workspace_ai_providers(db, workspace_id)
    except Exception:
        logger.exception("ai_providers could not be read for workspace %s", workspace_id)
        return None


def caller_role(db: Session, ctx: Any) -> Tuple[str, bool]:
    """The caller's role in their workspace, and whether they are shown its webhook address.

    The role is the caller's own there (their member row, else the owner by the older owner column). The
    trusted single-user lane and the super admin are shown the owner's screens; anyone who is no member
    reads as a viewer. The second answer is ``workspace_permission.may_see_webhook_address``'s, whose rule
    is that same role's permission, so the role is read once for both.
    """
    if ctx.auth_type == "anonymous" or getattr(ctx.user, "system_role", None) == SUPER_ADMIN_ROLE:
        return WorkspaceRole.OWNER.value, workspace_permission.may_see_webhook_address(db, ctx)  # reads no role
    role = workspace_permission.resolve_workspace_role(db, ctx)
    a_person = ctx.user is not None and ctx.auth_type != "sdk_key"
    shown = a_person and workspace_has_permission(role, workspace_permission.WEBHOOK_ADDRESS_PERMISSION)
    return role or WorkspaceRole.VIEWER.value, shown


def _webhook_base_url() -> str:
    """Resolve the webhook origin: explicit BACKEND_URL first, then web_url() when the API shares it."""
    configured = (config.BACKEND_URL or "").strip().rstrip("/")
    if configured and configured != LOCAL_BACKEND_URL:
        return configured
    if editions.current().api_on_public_address:
        try:
            return web_url()
        except MobileUrlError:
            pass
    return configured or LOCAL_BACKEND_URL


def webhook_fields(webhook_key: Optional[str], shown: bool) -> Dict[str, Optional[str]]:
    """The answer's ``webhook_url`` and ``webhook_key``, read from the workspace's key.

    Both values are ``None`` for a caller who is not shown the address (``shown``:
    ``core.auth.workspace_permission.may_see_webhook_address``), and when there is no key.
    """
    if not shown or not webhook_key:
        return {"webhook_url": None, "webhook_key": None}
    base = _webhook_base_url()
    return {"webhook_url": f"{base}{WORKSPACE_WEBHOOK_PATH}{webhook_key}", "webhook_key": webhook_key}


__all__ = ["ai_providers_or_none", "caller_role", "masked_settings", "webhook_fields"]
