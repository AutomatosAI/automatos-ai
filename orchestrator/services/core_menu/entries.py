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

PRD-291 Wave 2 (US-201, §4.10): an entry may carry sub-entries (``children``), one level only, each
with ``id`` (``<entry id>/<slug>``), ``label``, ``href`` and ``match`` read by the same rule as an
entry's. Agent Management and Knowledge Base carry them; ``as_dict`` adds the ``children`` key only
to an entry that has some, so every other entry is served as it was. A sub-entry has no gate of its
own: it is served with its entry.

PRD-292 Wave 1 (US-104, §4.3): Command Centre carries its seven sections (``CMD_CHILDREN``), Summary
at ``/command-center`` and the others at ``/command-center/<slug>``. The entry keeps its own
``match`` (``/command-center``, ``/activity``); by the longest prefix, ``/command-center`` and an
unknown section's address mark Summary.

PRD-289 Wave 1 (US-108) adds Rooms directly after Chat, served only while the install has rooms
switched on (``NEED_ROOMS``: ``config.ROOMS_ENABLED``), in every edition. Its label is ``ROOMS_LABEL``:
the product name is still open (PRD-289 D13), so renaming it in the menu is that one line.

PRD-293 US-304 (§4.4): Settings, at the foot, is served to every member: each has at least the
You group of its sections. It carries no ``children``: its section list is drawn inside the page,
where each section has its own gate, and it is active on ``/settings`` and every address under it.

PRD-300 Wave 2 (US-207) adds Dashboards directly after Command Center, served only while the install has
dashboards switched on (``NEED_DASHBOARDS``: ``config.DASHBOARDS_ENABLED``), in every edition: while they are
off, every ``/api/dashboards`` route answers 404.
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
NEED_DASHBOARDS = "dashboards"                  # dashboards switched on (config.DASHBOARDS_ENABLED)
NEED_PDLC = "pdlc"                              # workspace has PDLC enabled (services.pdlc.prove_pr.is_pdlc_enabled)

# PRD-289: the Rooms entry's name in the menu (the web page's heading is frontend/lib/rooms/constants.ts).
ROOMS_LABEL = "Rooms"
ROOMS_HREF = "/rooms"

# PRD-300: the Dashboards entry.
DASHBOARDS_ID = "dashboards"
DASHBOARDS_LABEL = "Dashboards"
DASHBOARDS_HREF = "/dashboards"

# PRD-321 / PRD-326: the PDLC Studio entry and its section sub-entries.
PDLC_ID = "pdlc"
PDLC_LABEL = "PDLC"
PDLC_HREF = "/pdlc"

# The exposure ``nav`` keys a plan may hide an entry by (services/plan_tiers._nav_exposure).
PLAN_KEY_TEAM = "team"
PLAN_KEY_ANALYTICS = "analytics"

NO_NEEDS: FrozenSet[str] = frozenset()

# A sub-entry's id is ``<entry id>/<slug>`` (PRD-291 §4.10).
SUB_ENTRY_SEPARATOR = "/"
AGENTS_ID = "agents"
AGENTS_HREF = "/agents"
KB_ID = "kb"
KB_HREF = "/documents"
CMD_ID = "cmd"
CMD_HREF = "/command-center"
SETTINGS_ID = "settings"
SETTINGS_HREF = "/settings"
SETTINGS_DESCRIPTION = "Your profile, the workspace and the install"


@dataclass(frozen=True)
class MenuChild:
    """One sub-entry of an entry (PRD-291 §4.10): served with its entry, never gated on its own."""

    id: str
    label: str
    href: str
    match: Tuple[str, ...]

    def as_dict(self) -> Dict[str, Any]:
        """The sub-entry as the menu document carries it."""
        return {"id": self.id, "label": self.label, "href": self.href, "match": list(self.match)}


def sub_entry(parent_id: str, slug: str, label: str, href: str) -> MenuChild:
    """A sub-entry of ``parent_id`` with the id ``<parent id>/<slug>``, active on its own address."""
    return MenuChild(f"{parent_id}{SUB_ENTRY_SEPARATOR}{slug}", label, href, (href,))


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
    children: Tuple[MenuChild, ...] = ()

    def as_dict(self) -> Dict[str, Any]:
        """The entry as the menu document carries it: §9.4's fields only, never its gates.

        ``children`` is added only when the entry has sub-entries (PRD-291 §4.10).
        """
        served: Dict[str, Any] = {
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
        if not self.children:
            return served
        return {**served, "children": [child.as_dict() for child in self.children]}


@dataclass(frozen=True)
class MenuSection:
    """One of core's groups: its id, its label as Studio shows it, and its entries in order."""

    id: str
    label: str
    entries: Tuple[MenuEntry, ...]


CMD_CHILDREN: Tuple[MenuChild, ...] = (
    sub_entry(CMD_ID, "summary", "Summary", CMD_HREF),
    sub_entry(CMD_ID, "board", "Board", f"{CMD_HREF}/board"),
    sub_entry(CMD_ID, "calendar", "Calendar", f"{CMD_HREF}/calendar"),
    sub_entry(CMD_ID, "activity", "Activity", f"{CMD_HREF}/activity"),
    sub_entry(CMD_ID, "watchlist", "Watchlist", f"{CMD_HREF}/watchlist"),
    sub_entry(CMD_ID, "questions", "Questions", f"{CMD_HREF}/questions"),
    sub_entry(CMD_ID, "governance", "Governance", f"{CMD_HREF}/governance"),
)

PDLC_CHILDREN: Tuple[MenuChild, ...] = (
    MenuChild(f"{PDLC_ID}{SUB_ENTRY_SEPARATOR}apps", "Apps", PDLC_HREF, (
        PDLC_HREF, *(f"{PDLC_HREF}/{page}" for page in ("connect", "check", "build", "apps", "changes", "settings")))),
    sub_entry(PDLC_ID, "targets", "Hosting", f"{PDLC_HREF}/targets"),
    sub_entry(PDLC_ID, "reviews", "Reviews", f"{PDLC_HREF}/reviews"),
    sub_entry(PDLC_ID, "compound", "Lessons", f"{PDLC_HREF}/compound"),
    sub_entry(PDLC_ID, "trajectories", "Trajectories", f"{PDLC_HREF}/trajectories"),
)

OPERATIONS = MenuSection("operations", "OPERATIONS", (
    MenuEntry("chat", "Chat", "Chat", "Your AI workspace", "/chat",
              "messages-square", "nav_chat", ("/chat",)),
    MenuEntry("rooms", ROOMS_LABEL, ROOMS_LABEL, "People and agents, together", ROOMS_HREF,
              "hash", "nav_rooms", (ROOMS_HREF,), needs=frozenset({NEED_ROOMS})),
    MenuEntry(CMD_ID, "Command Center", "Command Center", "Your AI workforce at a glance", CMD_HREF,
              "layout-dashboard", "nav_activity", (CMD_HREF, "/activity"), children=CMD_CHILDREN),
    MenuEntry(DASHBOARDS_ID, DASHBOARDS_LABEL, DASHBOARDS_LABEL, "Live figures from your apps and agents",
              DASHBOARDS_HREF, "gauge", "nav_dashboards", (DASHBOARDS_HREF,), needs=frozenset({NEED_DASHBOARDS})),
    MenuEntry("assign", "Assignments", "Assignments", "Plan, schedule & orchestrate", "/assignments",
              "clipboard-list", "nav_assignments", ("/assignments", "/missions/", "/playbooks")),
    MenuEntry("deliv", "Deliverables", "Deliverables", "Files, code & agent output", "/deliverables",
              "package", "nav_workspace", ("/deliverables",)),
    MenuEntry(PDLC_ID, PDLC_LABEL, PDLC_LABEL, "Check your apps' changes before they go out", PDLC_HREF,
              "git-pull-request", "nav_pdlc", (PDLC_HREF,), needs=frozenset({NEED_PDLC}), children=PDLC_CHILDREN),
))

AGENTS_CHILDREN: Tuple[MenuChild, ...] = (
    sub_entry(AGENTS_ID, "roster", "Roster", AGENTS_HREF),
    sub_entry(AGENTS_ID, "org-chart", "Org Chart", f"{AGENTS_HREF}/org-chart"),
    sub_entry(AGENTS_ID, "skills", "Skills", f"{AGENTS_HREF}/skills"),
)

KB_CHILDREN: Tuple[MenuChild, ...] = (
    sub_entry(KB_ID, "documents", "Documents", KB_HREF),
    sub_entry(KB_ID, "database", "Database", f"{KB_HREF}/database"),
    sub_entry(KB_ID, "codegraph", "CodeGraph", f"{KB_HREF}/codegraph"),
    sub_entry(KB_ID, "knowledge-graph", "Knowledge Graph", f"{KB_HREF}/knowledge-graph"),
    sub_entry(KB_ID, "memory", "Memory", f"{KB_HREF}/memory"),
)

WORKFORCE = MenuSection("workforce", "WORKFORCE", (
    MenuEntry(AGENTS_ID, "Agent Management", "Agents", "Manage AI agents and skills", AGENTS_HREF,
              "bot", "nav_agents", (AGENTS_HREF,), children=AGENTS_CHILDREN),
    MenuEntry("tools", "Tools & Integrations", "Tools", "Development and utility tools", "/tools",
              "plug-zap", "nav_tools", ("/tools",)),
    MenuEntry(KB_ID, "Knowledge Base", "Knowledge", "Documents, databases & code", KB_HREF,
              "library", "nav_knowledge", (KB_HREF,), children=KB_CHILDREN),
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
    MenuEntry(SETTINGS_ID, "Settings", "Settings", SETTINGS_DESCRIPTION, SETTINGS_HREF,
              "settings", "nav_settings", (SETTINGS_HREF,)),
)
