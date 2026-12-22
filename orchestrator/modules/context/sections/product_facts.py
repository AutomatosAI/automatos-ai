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
edition has, the Settings sections, and the names of the workspace's helpers. It also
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
from modules.context.sections.workspace_modules import TurnPerson, active_modules

logger = logging.getLogger(__name__)

HELPERS_SHOWN = 40
# The chat's kwarg to the sections: the active modules' text, read before the prompt is built (PRD-312).
ACTIVE_MODULES = "active_modules"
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
# PRD-293 §4.1: Settings is a list of sections in five groups, each at its own address
# (frontend/lib/settings/sections.ts, which a test holds these names and gates to). In list order:
# - You: every member's own, in every edition.
# - Workspace and Connections: a workspace's owners and admins change them (D29: editors and viewers
#   read them, without Billing and Credentials). Billing is there only where the install bills
#   (``editions.current().billing``, the hosted edition): the local edition never bills (#88).
# - Developer: the workspace's API keys, webhook address and widget, on the hosted edition and an
#   organisation's install, not the local one (D20).
# - Platform: the install's operator's. On the local edition its one person is the operator; on the
#   hosted edition the operator is Automatos staff, so an owner never has it. Session mode is there
#   where the install runs agents in the operator's own command-line sessions (``session_mode``),
#   Cloud sync while the install syncs Marketplace themes from Automatos Cloud.
YOU_SECTIONS = ("Profile", "Notifications", "Phones & devices", "Theme", "Look")
WORKSPACE_SECTIONS = ("Auto", "Models", "Modules", "Themes", "Workspace look", "Move workspace")
BILLING_SECTION = "Billing"
CONNECTIONS_SECTIONS = ("Channels", "Credentials", "Voice", "Socials")
DEVELOPER_SECTIONS = ("API keys", "Webhooks", "Widget")
PLATFORM_SECTIONS = ("Prompts", "Limits", "Logging", "Blocked actions", "Icons")
SESSION_MODE_SECTION = "Session mode"
CLOUD_SYNC_SECTION = "Cloud sync"
ABOUT_SECTION = "About"
SECTIONS_SENTENCE = "Settings has these sections: {}."
OPERATOR_SENTENCE = "The install's operator also has: {}."
NO_SUCH_SECTION = "There is no Billing, Plans or Team Management section."
HOSTED_NO_SUCH_SECTION = ("There is no Plans or Team Management section: the plan, the credits and payments "
                          "are on the Billing section.")
UNSURE = (
    "If you aren't sure Automatos has a page, a setting, a plan or a feature, say you don't know and offer "
    "to check. Never describe one you haven't seen in this prompt, a tool result or the owner's documents."
)
# Auto and any legacy ephemeral clone are the rows the Agents page leaves out (api/agents.py list_agents).
_HELPERS = (
    "SELECT name FROM agents WHERE workspace_id = CAST(:ws AS uuid) AND agent_type <> 'ephemeral' "
    "AND is_system_agent IS NOT TRUE ORDER BY id"
)


def owner_sections(billing: bool, developer: bool) -> tuple[str, ...]:
    """A workspace owner's sections, in list order: You, Workspace (with Billing where the install bills),
    Connections, then Developer where the edition has it (D20)."""
    return (*YOU_SECTIONS, *WORKSPACE_SECTIONS, *((BILLING_SECTION,) if billing else ()), *CONNECTIONS_SECTIONS,
            *(DEVELOPER_SECTIONS if developer else ()))


def operator_sections(session_mode: bool, cloud_sync_on: bool) -> tuple[str, ...]:
    """The install operator's Platform group, in list order: Session mode and Cloud sync only where they apply."""
    return (*PLATFORM_SECTIONS, *((SESSION_MODE_SECTION,) if session_mode else ()),
            *((CLOUD_SYNC_SECTION,) if cloud_sync_on else ()), ABOUT_SECTION)


def _listed(sections: tuple[str, ...]) -> str:
    return ", ".join(sections)


def _install_facts(capabilities: Any, cloud_sync_on: bool) -> tuple[str, str]:
    """``(description, what Settings has and what it has not)`` for this install's ``install_description``."""
    from core import editions

    platform = operator_sections(capabilities.session_mode, cloud_sync_on)
    install = capabilities.install_description
    if install == editions.INSTALL_OWN_COMPUTER:
        # Its one person is the install's operator, so the Platform group is theirs too.
        listed = SECTIONS_SENTENCE.format(_listed((*owner_sections(capabilities.billing, False), *platform)))
        return LOCAL_EDITION, f"{listed} {NO_SUCH_SECTION}"
    listed = SECTIONS_SENTENCE.format(_listed(owner_sections(capabilities.billing, True)))
    if install == editions.INSTALL_ORGANISATION:
        return ORGANISATION_EDITION, f"{listed} {OPERATOR_SENTENCE.format(_listed(platform))} {NO_SUCH_SECTION}"
    return HOSTED_EDITION, f"{listed} {HOSTED_NO_SUCH_SECTION}"


def edition_facts() -> str:
    """What this install is, and the Settings sections it has (``install_description``)."""
    from config import config
    from core import editions

    capabilities = editions.current()
    cloud_sync_on = capabilities.calls_cloud_sync and bool(str(config.AUTOMATOS_CLOUD_URL or "").strip())
    edition, settings = _install_facts(capabilities, cloud_sync_on)
    return f"{edition} {settings}"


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


def product_facts(db: Any, workspace_id: Any, person: Optional[TurnPerson] = None,
                  modules: Optional[str] = None) -> str:
    """The section's text; empty on a public widget turn (F155). ``person`` is who the turn is for: the modules they
    may see are listed (PRD-312), before the helpers' names, which a cut to the budget takes first.
    ``modules`` is that list when it was read already."""
    from core.security.surface import keyed_turn

    if keyed_turn():
        return ""
    lines = ["## Automatos itself", edition_facts(), UNSURE]
    if db is not None and workspace_id:
        listed = active_modules(db, workspace_id, person) if modules is None else modules
        lines += [*([listed] if listed else []), helpers_sentence(helper_names(db, workspace_id))]
    return "\n".join(lines)


class ProductFactsSection(BaseSection):
    """The edition, its Settings sections and the workspace's helpers, so Auto stops inventing them."""

    name: str = "product_facts"
    priority: int = 2
    # Forty names fit whole. Past the cap the budget cuts from the end, where the names are.
    # PRD-312: 200 more for the active modules (at most 600 characters), so they never cost a name.
    max_tokens: Optional[int] = 680

    async def render(self, ctx: SectionContext) -> str:
        try:
            modules = (getattr(ctx, "kwargs", None) or {}).get(ACTIVE_MODULES) or ""
            return product_facts(ctx.db_session, ctx.workspace_id, modules=modules)
        except Exception:
            logger.exception("ProductFactsSection.render failed; the prompt goes without it")
            return ""
