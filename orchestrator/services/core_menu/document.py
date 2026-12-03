"""PRD-288 US-105 (§9.4, D23): the menu document ``GET /api/menu`` serves.

``schema``, then ``sections``: core's groups (``entries.CORE_SECTIONS``) with the entries this
caller may see (``gates``), a group with none left not sent; then one section for each module the
caller may see (``services.module_host.visible.visible_modules``), in the order given. Then
``footer``: Docs, and Settings for a system admin.

A module's section holds one entry for each of its pages whose ``menu`` is true, built-in or
described alike, in the manifest's order (§10.4, §11.5): its id ``<module id>/<page id>``, the page's label, no description, the page's href
(``ids.page_href``) and ``match`` that href alone. The browser's resolver lets the longest match
win (``frontend/lib/menu/active.ts``), so, when the module's own page (the one with the empty path)
has an entry, it is active on every path under it that no other entry of the section claims; when
its ``menu`` is false it has no entry, and a path under it no other entry claims has no active
entry of the section. A module with no page in the menu keeps the one entry it has
had since Wave 1, its own page (D23). Every entry's icon is the module's when that is a plain
lower-case icon name, and ``box`` otherwise, so a manifest cannot send the browser or the phone
anything but a name.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from services.core_menu.entries import CORE_SECTIONS, FOOTER, MenuSection
from services.core_menu.gates import MenuAccess, entry_visible, menu_access
from services.module_host.ids import page_href
from services.module_host.manifest import Page
from services.module_host.visible import VisibleModule, visible_modules

MENU_SCHEMA = "automatos-menu/v1"
DEFAULT_MODULE_ICON = "box"
# A page's entry id is ``<module id>/<page id>``: a page id holds no '/', so no two entries share one.
PAGE_ENTRY_SEPARATOR = "/"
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


def _own_entry(module: VisibleModule) -> Dict[str, Any]:
    """The module's own page, the one entry of a module with no page in the menu (D23)."""
    return {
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


def _page_entry(module: VisibleModule, page: Page) -> Dict[str, Any]:
    """One of the module's pages, built-in or described, as its menu entry (§10.4, §11.5)."""
    href = page_href(module.id, page.path)
    return {
        "id": f"{module.id}{PAGE_ENTRY_SEPARATOR}{page.id}",
        "label": page.label,
        "short_label": page.label,
        "description": None,
        "href": href,
        "icon": module_icon(module.icon),
        "icon_key": None,
        "external": False,
        "match": [href],
    }


def module_entries(module: VisibleModule) -> List[Dict[str, Any]]:
    """A module's entries: one for each page whose ``menu`` is true, in order; else its own page alone."""
    in_menu = [page for page in module.pages if page.menu]
    if not in_menu:
        return [_own_entry(module)]
    return [_page_entry(module, page) for page in in_menu]


def module_section(module: VisibleModule) -> Dict[str, Any]:
    """A visible module's section: its name in upper case, and its entries (``module_entries``)."""
    return {
        "id": module.id,
        "label": module.name.upper(),
        "module": {"id": module.id, "name": module.name, "version": module.version,
                   "read_only": module.read_only},
        "entries": module_entries(module),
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
