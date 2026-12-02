"""F232 (night 6): Auto described a product it isn't.

On the local edition, night 6:
- #88: it sent the owner to "Settings > Billing & Plans", a page neither edition has.
- #89: it put a card on "ATLAS", "an agent we have for general tasks". The workspace
  never had one; ATLAS is an example name in Auto's skill.
- #92: "Automatos is a cloud-based platform … Hana can use it from her own laptop …
  her login credentials … Settings → Team Management". The local edition has no
  logins, and no Team Management.
- #99: it explained a setup step it had made up ("choose models") with computer
  vision that inspects coffee beans.

None of these is an action claim, so F187's check can't see them. This section
gives Auto the facts it kept inventing: the edition it runs in and what that
edition has, the Settings tabs, and the names of the workspace's helpers. It also
sets the rule for everything else: a page, setting, plan or feature Auto hasn't
seen in its prompt, a tool result or the owner's documents is one it doesn't know.

Cache-stable: the edition never changes and the helpers rarely do. The ATOM chat
path, which skips the sections, appends the same text (consumers/chatbot/atom_prompt.py).

F155: a public widget turn gets none of it. The owner's set-up and helpers are
not a visitor's business.
"""
from __future__ import annotations

import logging
from typing import Any, List, Optional

from modules.context.sections.base import BaseSection, SectionContext

logger = logging.getLogger(__name__)

HELPERS_SHOWN = 40
LOCAL_EDITION = (
    "This is the local edition of Automatos. It runs on the owner's own computer and is used in a browser "
    "there. It has no sign-in, accounts, teams, plans or billing, so there are no logins to give anyone "
    "and nothing runs in a cloud."
)
HOSTED_EDITION = (
    "This is the hosted edition of Automatos: each person signs in with their own account, and the "
    "workspace's plan sets how many helpers it may have."
)
# PRD-277 G-5 (enterprise): a draft; the owner sets the final wording.
ORGANISATION_EDITION = (
    "This install belongs to an organisation and runs on its own infrastructure. People sign in with "
    "their work accounts, through the organisation's own identity provider. There are no plans, credits "
    "or billing here."
)
# The Settings tabs every owner has (frontend/components/settings/SettingsPanel.tsx;
# System Settings is a platform admin's only). A test holds the two lists to the page.
# PRD-251B US-B106 added Socials (the workspace's own Socials switch), in both editions.
# PRD-261 A-07d added Appearance (Themes: install, opt in, choose), in both editions.
# PRD-266 US-005c added Phones & devices (the device list; pairing on a local install in
# paired mode), in both editions.
# Voice holds the workspace's own Auto Live switch (real-time voice calls with Auto), in
# both editions; the platform's own setup (Retell credentials, the platform-wide on/off)
# is a platform admin's, under System Settings instead.
# PRD-265 W2 added Billing (plan, credits, checkout, the ledger), in the hosted edition
# only: the local edition never bills, so there it still has no such tab (#88).
# PRD-270 US-270-05b added Automatos Cloud (where Marketplace themes sync from, the last Sync,
# Sync now), in the local edition only and only while the Sync is on: AUTOMATOS_CLOUD_URL=
# (empty) hides it, so Auto names it only then. PRD-277 US-704: an organisation's install has it too, while its
# operator has switched the Sync on (ENTERPRISE_CALLS_CLOUD_SYNC) with the URL set.
# PRD-288 US-106 (D21) added Modules (every module the install knows; a workspace manager switches one
# on or off), in both editions, after Appearance.
# Model keys holds the person's own model-provider keys (BYOK), in both editions; "API Keys" used to
# name it. API keys holds the workspace's own keys, for the widget (public) and a product's backend
# (server): hosted only, like the Widget SDK it came out of, so it is a hosted tab here.
SETTINGS_TABS = ("Orchestrator", "Webhooks", "Model keys", "Credentials", "Channels", "Notifications",
                 "Phones & devices", "Voice", "Socials", "Appearance", "Modules", "Widget SDK")
LOCAL_LEADING_TABS = ("Profile", "Session mode")
CLOUD_SYNC_TAB = "Automatos Cloud"
LOCAL_SETTINGS_TABS = (*LOCAL_LEADING_TABS, CLOUD_SYNC_TAB)
HOSTED_SETTINGS_TABS = ("API keys", "Billing")
# PRD-277 G-10: an organisation's install shows the hosted tabs but Billing and the Widget SDK.
ORGANISATION_LEFT_OUT_TABS = frozenset({"Billing", "Widget SDK"})
NO_SUCH_TAB = "There is no Billing, Plans or Team Management tab."
HOSTED_NO_SUCH_TAB = ("There is no Plans or Team Management tab: the plan, the credits and payments "
                      "are on the Billing tab.")
UNSURE = (
    "If you aren't sure Automatos has a page, a setting, a plan or a feature, say you don't know and offer "
    "to check. Never describe one you haven't seen in this prompt, a tool result or the owner's documents."
)
# Auto and any legacy ephemeral clone are the rows the Agents page leaves out (api/agents.py list_agents).
_HELPERS = (
    "SELECT name FROM agents WHERE workspace_id = CAST(:ws AS uuid) AND agent_type <> 'ephemeral' "
    "AND is_system_agent IS NOT TRUE ORDER BY id"
)


def local_settings_tabs(cloud_sync_on: bool) -> tuple[str, ...]:
    """The local edition's tabs: its own two, the shared ones, then Automatos Cloud while the Sync is on."""
    return (*LOCAL_LEADING_TABS, *SETTINGS_TABS, *((CLOUD_SYNC_TAB,) if cloud_sync_on else ()))


def hosted_settings_tabs() -> tuple[str, ...]:
    """The hosted edition's tabs: the shared ones, then its own."""
    return (*SETTINGS_TABS, *HOSTED_SETTINGS_TABS)


def organisation_settings_tabs(cloud_sync_on: bool = False) -> tuple[str, ...]:
    """An organisation's install: the hosted tabs, less Billing and the Widget SDK, then Automatos Cloud while
    its operator has switched the Sync on (PRD-277 US-704)."""
    kept = tuple(tab for tab in hosted_settings_tabs() if tab not in ORGANISATION_LEFT_OUT_TABS)
    return (*kept, *((CLOUD_SYNC_TAB,) if cloud_sync_on else ()))


def _install_facts(install: str, cloud_sync_on: bool) -> tuple[str, tuple[str, ...], str]:
    """``(description, tabs, no-such-tab sentence)`` for one ``install_description``."""
    from core import editions

    if install == editions.INSTALL_OWN_COMPUTER:
        return LOCAL_EDITION, local_settings_tabs(cloud_sync_on), NO_SUCH_TAB
    if install == editions.INSTALL_ORGANISATION:
        return ORGANISATION_EDITION, organisation_settings_tabs(cloud_sync_on), NO_SUCH_TAB
    return HOSTED_EDITION, hosted_settings_tabs(), HOSTED_NO_SUCH_TAB


def edition_facts() -> str:
    """What this install is, and the Settings tabs it has (``install_description``)."""
    from config import config
    from core import editions

    capabilities = editions.current()
    cloud_sync_on = capabilities.calls_cloud_sync and bool(str(config.AUTOMATOS_CLOUD_URL or "").strip())
    edition, tabs, no_such = _install_facts(capabilities.install_description, cloud_sync_on)
    return f"{edition} Settings has these tabs: {', '.join(tabs)}. {no_such}"


def helper_names(db: Any, workspace_id: Any) -> List[str]:
    """The workspace's helpers as its Agents page lists them, oldest first."""
    from sqlalchemy import text

    return [str(row[0]) for row in db.execute(text(_HELPERS), {"ws": str(workspace_id)}).fetchall()]


def helpers_sentence(names: List[str]) -> str:
    """Who work can go to, by name, and that nobody else exists."""
    if not names:
        return "This workspace has no helpers yet: its Agents page is empty."
    shown = names[:HELPERS_SHOWN]
    hidden = len(names) - len(shown)
    more = f", +{hidden} more (platform_list_agents lists them all)" if hidden else ""
    listed = "platform_list_agents doesn't list" if hidden else "isn't listed here"
    return (f"The helpers in this workspace (its Agents page): {', '.join(shown)}{more}. There is no other "
            f"helper: work goes to one of these, by its name, or to you, never to a name that {listed}.")


def product_facts(db: Any, workspace_id: Any) -> str:
    """The section's text; empty on a public widget turn (F155)."""
    from core.security.surface import widget_turn

    if widget_turn():
        return ""
    lines = ["## Automatos itself", edition_facts(), UNSURE]
    if db is not None and workspace_id:
        lines.append(helpers_sentence(helper_names(db, workspace_id)))
    return "\n".join(lines)


class ProductFactsSection(BaseSection):
    """The edition, its Settings tabs and the workspace's helpers, so Auto stops inventing them."""

    name: str = "product_facts"
    priority: int = 2
    # Forty names fit whole. Past the cap the budget cuts from the end, where the names are.
    max_tokens: Optional[int] = 480

    async def render(self, ctx: SectionContext) -> str:
        try:
            return product_facts(ctx.db_session, ctx.workspace_id)
        except Exception:
            logger.exception("ProductFactsSection.render failed; the prompt goes without it")
            return ""
