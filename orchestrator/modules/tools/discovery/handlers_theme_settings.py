"""PRD-299 Wave 4 (settings): ``platform_get_theme_settings``, the workspace's theme settings.

The same settings ``GET /api/themes/settings`` answers (``services.themes.settings.workspace_theme_settings``,
the function that route's ``read_settings`` builds on): whether private theme uploads are allowed (the setting,
its default, the platform switch and what applies), whether members may choose their own theme, who may
install themes, whether the Marketplace offers themes, the workspace's default theme install and each
install's pinned version. Not ``canInstall``: that is the calling person's own right, and no caller of the
action installs a theme through it. Nothing is changed: changing the settings stays the route's
(``PUT /api/themes/settings``, a platform admin's step-up).

Every turn reads the same answer: nothing in it is a person's, a secret or stored failure text. A read that
fails reads as ``THEME_SETTINGS_UNREAD`` (the detail is in the log). ``workspace_id`` comes from the
executor's context, never the params.
"""
from __future__ import annotations

import logging
from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

THEME_SETTINGS_UNREAD = "The workspace's theme settings could not be read just now. Try again later."


async def get_theme_settings(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's theme settings, each with its default (see the module)."""
    from services.themes.settings import workspace_theme_settings

    workspace = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
    try:
        return {"success": True, **workspace_theme_settings(db, workspace)}
    except Exception:  # noqa: BLE001 — logged; the caller reads one plain sentence
        logger.exception("[themes] the theme settings of workspace %s could not be read", workspace)
        return {"success": False, "error": THEME_SETTINGS_UNREAD}


__all__ = ["THEME_SETTINGS_UNREAD", "get_theme_settings"]
