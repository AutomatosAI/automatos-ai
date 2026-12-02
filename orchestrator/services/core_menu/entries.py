"""PRD-288 US-105 (§9.4, D19): core's own menu entries, as data in one place.

Studio's menu as it is today (``frontend/lib/studio-menu.ts``): the same eleven entries with the
same ids, labels, descriptions, hrefs and groups, in the same order, and Docs and Settings at the
foot. Each entry adds what the other two lists the browser held needed:

* ``icon`` is the kebab-case lucide name of the icon Studio draws (``MessagesSquare`` is
  ``messages-square``). The browser and the phone map it to their own icon.
* ``icon_key`` is the ``navIconKey`` the classic rail reads an admin's icon choice by
  (``frontend/components/layout/sidebar.tsx``); Docs has none.
* ``short_label`` is the name the classic phone menu uses (``mobile-sidebar.tsx``), or the label
  where it uses the same one or has none.
* ``match`` lists the path prefixes the entry is active on, taken from ``resolveActiveMenuId`` so
  that the results are the same. A path is under a prefix when it equals it or continues past it
  with ``/``; a prefix that ends in ``/`` (``/missions/``) covers only the paths below it.

Who may see an entry is said by ``needs`` (``NEED_*``) and ``plan_key`` (the exposure ``nav`` key a
plan may hide it by); ``services/core_menu/gates.py`` decides.

PRD-289 Wave 1 (US-108) adds Rooms directly after Chat, served only while the install has rooms
switched on (``NEED_ROOMS``: ``config.ROOMS_ENABLED``), in every edition. Its label is ``ROOMS_LABEL``:
the product name is still open (PRD-289 D13), so renaming it in the menu is that one line.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Optional, Tuple

DOCS_URL = "https://docs.automatos.app"

# What an entry needs, beyond being a member of the workspace.
NEED_SEVERAL_PEOPLE = "several_people"          # an edition several people share (multi_person)
NEED_ALL_WORKSPACES_ADMIN = "all_workspaces_admin"  # the edition's Workspace Admin console
NEED_SYSTEM_ADMIN = "system_admin"              # caller_is_admin(ctx.user)
NEED_ROOMS = "rooms"                            # the install has rooms switched on (config.ROOMS_ENABLED)

# PRD-289: the Rooms entry's name in the menu (the web page's heading is frontend/lib/rooms/constants.ts).
ROOMS_LABEL = "Rooms"
ROOMS_HREF = "/rooms"

# The exposure ``nav`` keys a plan may hide an entry by (services/plan_tiers._nav_exposure).
PLAN_KEY_TEAM = "team"
PLAN_KEY_ANALYTICS = "analytics"

NO_NEEDS: FrozenSet[str] = frozenset()


@dataclass(frozen=True)
class MenuEntry:
    """One entry of the menu, in the §9.4 shape, with who may see it."""

    id: str
    label: str
    short_label: str
    description: Optional[str]
    href: str
    icon: str
    icon_key: Optional[str]
    match: Tuple[str, ...]
    external: bool = False
    needs: FrozenSet[str] = NO_NEEDS
    plan_key: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        """The entry as the menu document carries it: §9.4's fields only, never its gates."""
        return {
            "id": self.id,
            "label": self.label,
            "short_label": self.short_label,
            "description": self.description,
            "href": self.href,
            "icon": self.icon,
            "icon_key": self.icon_key,
            "external": self.external,
            "match": list(self.match),
        }


@dataclass(frozen=True)
class MenuSection:
    """One of core's groups: its id, its label as Studio shows it, and its entries in order."""

    id: str
    label: str
    entries: Tuple[MenuEntry, ...]


OPERATIONS = MenuSection("operations", "OPERATIONS", (
    MenuEntry("chat", "Chat", "Chat", "Your AI workspace", "/chat",
              "messages-square", "nav_chat", ("/chat",)),
    MenuEntry("rooms", ROOMS_LABEL, ROOMS_LABEL, "People and agents, together", ROOMS_HREF,
              "hash", "nav_rooms", (ROOMS_HREF,), needs=frozenset({NEED_ROOMS})),
    MenuEntry("cmd", "Command Centre", "Command Centre", "Your AI workforce at a glance", "/command-center",
              "layout-dashboard", "nav_activity", ("/command-center", "/activity")),
    MenuEntry("assign", "Assignments", "Assignments", "Plan, schedule & orchestrate", "/assignments",
              "clipboard-list", "nav_assignments", ("/assignments", "/missions/", "/playbooks")),
    MenuEntry("deliv", "Deliverables", "Deliverables", "Files, code & agent output", "/deliverables",
              "package", "nav_workspace", ("/deliverables",)),
))

WORKFORCE = MenuSection("workforce", "WORKFORCE", (
    MenuEntry("agents", "Agent Management", "Agents", "Manage AI agents and skills", "/agents",
              "bot", "nav_agents", ("/agents",)),
    MenuEntry("tools", "Tools & Integrations", "Tools", "Development and utility tools", "/tools",
              "plug-zap", "nav_tools", ("/tools",)),
    MenuEntry("kb", "Knowledge Base", "Knowledge", "Documents, databases & code", "/documents",
              "library", "nav_knowledge", ("/documents",)),
    MenuEntry("market", "Marketplace", "Marketplace", "Discover agents, playbooks", "/marketplace",
              "store", "nav_marketplace", ("/marketplace",)),
))

WORKSPACE = MenuSection("workspace", "WORKSPACE", (
    MenuEntry("team", "Team Management", "Team", "Manage workspace members", "/team",
              "users", "nav_team", ("/team",),
              needs=frozenset({NEED_SEVERAL_PEOPLE}), plan_key=PLAN_KEY_TEAM),
    MenuEntry("analytics", "Analytics", "Analytics", "Performance, costs & insights", "/analytics",
              "trending-up", "nav_analytics", ("/analytics",), plan_key=PLAN_KEY_ANALYTICS),
    MenuEntry("admin", "Workspace Admin", "Workspace Admin", "Manage all workspaces", "/admin/workspaces",
              "building-2", "nav_admin_workspaces", ("/admin",),
              needs=frozenset({NEED_ALL_WORKSPACES_ADMIN, NEED_SYSTEM_ADMIN})),
))

CORE_SECTIONS: Tuple[MenuSection, ...] = (OPERATIONS, WORKFORCE, WORKSPACE)

FOOTER: Tuple[MenuEntry, ...] = (
    MenuEntry("docs", "Docs", "Docs", None, DOCS_URL, "book-open", None, (), external=True),
    MenuEntry("settings", "Settings", "Settings", "Profile, API keys, preferences", "/settings",
              "settings", "nav_settings", ("/settings",), needs=frozenset({NEED_SYSTEM_ADMIN})),
)
