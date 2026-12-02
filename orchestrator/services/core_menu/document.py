"""PRD-288 US-105 (§9.4, D23): the menu document ``GET /api/menu`` serves.

``schema``, then ``sections``: core's groups (``entries.CORE_SECTIONS``) with the entries this
caller may see (``gates``), a group with none left not sent; then one section for each module the
caller may see (``services.module_host.visible.visible_modules``), in the order given. Then
``footer``: Docs, and Settings for a system admin.

A module's section in Wave 1 holds one entry, the module's own page (D23). Its icon is the
module's when that is a plain lower-case icon name, and ``box`` otherwise, so a manifest cannot
send the browser or the phone anything but a name.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from services.core_menu.entries import CORE_SECTIONS, FOOTER, MenuSection
from services.core_menu.gates import MenuAccess, entry_visible, menu_access
from services.module_host.visible import VisibleModule, visible_modules

MENU_SCHEMA = "automatos-menu/v1"
DEFAULT_MODULE_ICON = "box"
# A plain icon name: a lower-case letter, then lower-case letters, digits or hyphens.
PLAIN_ICON_NAME = re.compile(r"[a-z][a-z0-9-]*")


def _core_section(section: MenuSection, access: MenuAccess) -> Optional[Dict[str, Any]]:
    """One of core's groups with the entries the caller sees; None when none is left."""
    entries = [entry.as_dict() for entry in section.entries if entry_visible(entry, access)]
    if not entries:
        return None
    return {"id": section.id, "label": section.label, "module": None, "entries": entries}


def module_icon(icon: Optional[str]) -> str:
    """``icon`` when it is a plain lower-case icon name, else ``box``."""
    if isinstance(icon, str) and PLAIN_ICON_NAME.fullmatch(icon):
        return icon
    return DEFAULT_MODULE_ICON


def module_section(module: VisibleModule) -> Dict[str, Any]:
    """A visible module's section: its name in upper case, and one entry, its own page (D23)."""
    entry = {
        "id": module.id,
        "label": module.name,
        "short_label": module.name,
        "description": module.description,
        "href": module.href,
        "icon": module_icon(module.icon),
        "icon_key": None,
        "external": False,
        "match": [module.href],
    }
    return {
        "id": module.id,
        "label": module.name.upper(),
        "module": {"id": module.id, "name": module.name, "version": module.version,
                   "read_only": module.read_only},
        "entries": [entry],
    }


def build_menu(db: Session, ctx: RequestContext) -> Dict[str, Any]:
    """The menu for ``ctx``'s caller in ``ctx``'s workspace (§9.4).

    Raises ``gates.WorkspaceNotFound`` when the workspace has no row.
    """
    access = menu_access(db, ctx)
    core = [_core_section(section, access) for section in CORE_SECTIONS]
    sections: List[Dict[str, Any]] = [section for section in core if section is not None]
    modules = [module_section(module) for module in visible_modules(db, ctx)]
    footer = [entry.as_dict() for entry in FOOTER if entry_visible(entry, access)]
    return {"schema": MENU_SCHEMA, "sections": sections + modules, "footer": footer}
