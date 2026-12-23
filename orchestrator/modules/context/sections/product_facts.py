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
edition has, the Settings sections, active workspace modules (PRD-312 US-312-01),
and the names of the workspace's helpers. It also sets the rule for everything else:
a page, setting, plan or feature Auto hasn't seen in its prompt, a tool result or
the owner's documents is one it doesn't know.

Cache-stable: the edition never changes and the helpers/modules rarely do. The ATOM chat
path, which skips the sections, appends the same text (consumers/chatbot/atom_prompt.py).

F155: a public widget turn gets none of it. The owner's set-up and helpers are
not a visitor's business.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, List, Optional

from modules.context.sections.base import BaseSection, SectionContext

logger = logging.getLogger(__name__)

HELPERS_SHOWN = 40
MODULES_SHOWN = 10
MODULES_MAX_CHARS = 600
MODULE_NAME_LIMIT = 60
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
# - Developer: the workspace's API keys on every edition (PRD-293 D37); its webhook address and widget on
#   the hosted edition and an organisation's install, not the local one (D20).
# - Platform: the install's operator's. On the local edition its one person is the operator; on the
#   hosted edition the operator is Automatos staff, so an owner never has it. Session mode is there
#   where the install runs agents in the operator's own command-line sessions (``session_mode``),
#   Cloud sync while the install syncs Marketplace themes from Automatos Cloud.
YOU_SECTIONS = ("Profile", "Notifications", "Phones & devices", "Appearance")
WORKSPACE_SECTIONS = ("Auto", "Models", "Modules", "Appearance", "Limits", "Move workspace")
BILLING_SECTION = "Billing"
CONNECTIONS_SECTIONS = ("Channels", "Credentials", "Voice", "Socials")
API_KEYS_SECTION = "API keys"
DEVELOPER_SECTIONS = ("Webhooks", "Widget")
PLATFORM_SECTIONS = ("Prompts", "Logging", "Blocked actions", "Icons")
SESSION_MODE_SECTION = "Session mode"
CLOUD_SYNC_SECTION = "Cloud sync"
ABOUT_SECTION = "About"
SECTIONS_SENTENCE = "Settings has these sections: {}."
# PRD-315 8.3: both groups have a section of this name, so Auto is told which is which.
APPEARANCE_SENTENCE = ("Appearance is there twice: under You, a person's own theme and look; under Workspace, the "
                       "installed themes and the look every member starts from.")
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
    Connections, then API keys (D37) and the rest of Developer where the edition has it (D20)."""
    return (*YOU_SECTIONS, *WORKSPACE_SECTIONS, *((BILLING_SECTION,) if billing else ()), *CONNECTIONS_SECTIONS,
            API_KEYS_SECTION, *(DEVELOPER_SECTIONS if developer else ()))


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
    return f"{edition} {settings} {APPEARANCE_SENTENCE}"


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


def _resolve_viewer_role(
    db: Any,
    ws_uuid: Any,
    driving_user_id: Optional[int],
    is_super_admin: bool,
) -> Optional[str]:
    """Resolve the viewer's workspace role for module visibility, with local-edition operator fallback."""
    from core import editions
    from modules.tools.discovery.handlers_module_pages import role_of_user

    if is_super_admin:
        return role_of_user(db, ws_uuid, None, True)
    if driving_user_id is not None:
        return role_of_user(db, ws_uuid, int(driving_user_id), False)
    if editions.current().install_description == editions.INSTALL_OWN_COMPUTER:
        return role_of_user(db, ws_uuid, None, True)
    return None


def _module_auto_skills(
    db: Any,
    ws_uuid: Any,
    module_ids: set[str],
    agent_id: Optional[int] = None,
) -> dict[str, List[str]]:
    """Return enabled module skill names attached to Auto (or ``agent_id``), grouped by module_id."""
    if not module_ids:
        return {}
    from core.models.core import Skill, agent_skills
    from core.models.marketplace_plugins import WorkspaceEnabledSkill
    from services.module_host.module_skills_off import MODULE_KEY, MODULE_SOURCE
    from services.orchestrator_auto_agent import auto_row

    target_agent_id = agent_id
    if target_agent_id is None:
        auto = auto_row(db, ws_uuid)
        target_agent_id = getattr(auto, "id", None) if auto is not None else None
    if target_agent_id is None:
        return {}

    rows = (
        db.query(Skill.name, Skill.skill_metadata)
        .join(WorkspaceEnabledSkill, WorkspaceEnabledSkill.skill_id == Skill.id)
        .join(agent_skills, agent_skills.c.skill_id == Skill.id)
        .filter(
            agent_skills.c.agent_id == target_agent_id,
            WorkspaceEnabledSkill.workspace_id == ws_uuid,
            Skill.workspace_id == ws_uuid,
            Skill.skill_source == MODULE_SOURCE,
            Skill.is_active.is_(True),
        )
        .order_by(Skill.id)
        .all()
    )
    grouped: dict[str, List[str]] = {}
    for name, meta in rows:
        mid = (meta or {}).get(MODULE_KEY) if isinstance(meta, dict) else None
        if mid in module_ids and isinstance(name, str) and name.strip():
            grouped.setdefault(mid, []).append(name.strip())
    return grouped


def _quoted_nonempty(values: List[str], limit: int) -> List[str]:
    """Quote untrusted strings and drop any that collapse to empty after control-char stripping."""
    from services.rooms.turn_input import quoted

    out: List[str] = []
    for value in values:
        item = quoted(value, limit)
        if item != '""':
            out.append(item)
    return out


def _module_parts(db: Any, state: Any, skills_by_mod: dict[str, List[str]]) -> List[str]:
    """Format sanitized clauses for one active workspace module."""
    from services.module_host.records.declared import declared_for
    from services.module_host.room_kinds import stored_room_kinds
    from services.rooms.turn_input import quoted

    safe_id = quoted(state.module_id, 80, unnamed="module").strip('"')
    safe_name = quoted(state.manifest.name, MODULE_NAME_LIMIT, unnamed=safe_id)
    parts = [f"{safe_id} ({safe_name})"]
    declared = declared_for(state.package)
    if declared and declared.types:
        rtypes = _quoted_nonempty([t.name for t in declared.types[:6]], 32)
        if rtypes:
            parts.append(f"records: {', '.join(rtypes)}")
    left_out = tuple(part for part, _ in getattr(state, "left_out", ()))
    rkinds = stored_room_kinds(db, state.package, state.manifest, left_out=left_out)
    if rkinds:
        rk_list = _quoted_nonempty([rk.kind for rk in rkinds[:4]], 64)
        if rk_list:
            parts.append(f"rooms: {', '.join(rk_list)}")
    mod_skills = _quoted_nonempty(skills_by_mod.get(state.module_id, [])[:4], 48)
    if mod_skills:
        parts.append(f"skills: {', '.join(mod_skills)}")
    return parts


def _fit_module_entry(parts: List[str], remaining: int, *, is_first: bool) -> Optional[str]:
    """Fit one module bullet within ``remaining`` chars, shedding trailing clauses before dropping."""
    for end in range(len(parts), 0, -1):
        candidate = "- " + " | ".join(parts[:end])
        if len(candidate) <= remaining:
            return candidate
    if is_first and remaining >= 4:
        base = "- " + parts[0]
        return base[: remaining - 1].rstrip() + "…"
    return None


def _render_active_modules(
    db: Any,
    ws_uuid: Any,
    role: str,
    agent_id: Optional[int],
) -> str:
    """Build the bounded Active Workspace Modules bullet block for ``role``."""
    from services.module_host.states import states_for_workspace
    from services.module_host.visible import is_visible

    visible = [
        s for s in states_for_workspace(db, ws_uuid)
        if is_visible(s, role) and not getattr(s, "read_only", False)
    ]
    active = sorted(visible, key=lambda s: (str(s.manifest.name or "").casefold(), str(s.module_id)))[:MODULES_SHOWN]
    if not active:
        return ""
    skills_by_mod = _module_auto_skills(db, ws_uuid, {s.module_id for s in active}, agent_id=agent_id)
    header = "Active workspace modules:"
    lines = [header]
    used = len(header)
    for idx, state in enumerate(active):
        remaining = MODULES_MAX_CHARS - used - 1
        entry = _fit_module_entry(_module_parts(db, state, skills_by_mod), remaining, is_first=(idx == 0))
        if entry is None:
            break
        lines.append(entry)
        used += 1 + len(entry)
    return "\n".join(lines) if len(lines) > 1 else ""


def _active_modules_for_session(
    db: Any,
    ws_uuid: Any,
    driving_user_id: Optional[int],
    is_super_admin: bool,
    agent_id: Optional[int],
) -> str:
    """Resolve viewer role and render active modules inside a SAVEPOINT when ``db`` is a live SQLAlchemy transaction."""
    from contextlib import nullcontext
    from sqlalchemy.orm import Session

    guard = db.begin_nested() if isinstance(db, Session) and db.in_transaction() else nullcontext()
    with guard:
        role = _resolve_viewer_role(db, ws_uuid, driving_user_id, is_super_admin)
        if not role:
            return ""
        return _render_active_modules(db, ws_uuid, role, agent_id)


def active_modules_sentence(
    db: Any,
    workspace_id: Any,
    *,
    driving_user_id: Optional[int] = None,
    is_super_admin: bool = False,
    agent_id: Optional[int] = None,
) -> str:
    """PRD-312 US-312-01: compact, sanitized summary of active workspace modules visible to the driving human.

    Returns empty string on keyed/untrusted turns, when the viewer has no workspace role,
    when no visible active (``state == 'on'``) modules exist, or if module lookup fails.
    """
    from uuid import UUID
    from core.security.room_turn import nobodys_authority
    from core.security.surface import keyed_turn

    if keyed_turn() or nobodys_authority() or db is None or not workspace_id:
        return ""
    try:
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        return _active_modules_for_session(db, ws_uuid, driving_user_id, is_super_admin, agent_id)
    except Exception:  # noqa: BLE001 — active module lookup is best-effort; omit rather than break F232 facts
        logger.warning("active_modules_sentence failed; omitting active modules", exc_info=True)
        return ""


def product_facts(
    db: Any,
    workspace_id: Any,
    *,
    driving_user_id: Optional[int] = None,
    is_super_admin: bool = False,
    agent_id: Optional[int] = None,
) -> str:
    """The section's text; empty on a public widget turn (F155)."""
    from core.security.surface import keyed_turn

    if keyed_turn():
        return ""
    lines = ["## Automatos itself", edition_facts(), UNSURE]
    if db is not None and workspace_id:
        helpers_line = helpers_sentence(helper_names(db, workspace_id))
        modules_block = active_modules_sentence(
            db, workspace_id, driving_user_id=driving_user_id, is_super_admin=is_super_admin, agent_id=agent_id,
        )
        if modules_block:
            lines.append(modules_block)
        lines.append(helpers_line)
    return "\n".join(lines)


_DEFAULT_PRODUCT_FACTS = product_facts


def _product_facts_on_own_session(
    workspace_id: Any,
    *,
    driving_user_id: Optional[int] = None,
    is_super_admin: bool = False,
    agent_id: Optional[int] = None,
) -> str:
    """Run ``product_facts`` on a dedicated short-lived Session (safe inside ``asyncio.to_thread``)."""
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        return product_facts(
            db, workspace_id, driving_user_id=driving_user_id, is_super_admin=is_super_admin, agent_id=agent_id,
        )
    finally:
        db.close()


async def product_facts_off_loop(
    db: Any,
    workspace_id: Any,
    *,
    driving_user_id: Optional[int] = None,
    is_super_admin: bool = False,
    agent_id: Optional[int] = None,
) -> str:
    """Run ``product_facts`` off the event loop on its own Session in production.

    Falls back to ``db`` directly when ``product_facts`` is monkeypatched, when ``db`` is a non-Session
    test double, or when ``db`` is bound to a single transactional test Connection/savepoint.
    """
    if product_facts is not _DEFAULT_PRODUCT_FACTS:
        try:
            return product_facts(
                db, workspace_id, driving_user_id=driving_user_id, is_super_admin=is_super_admin, agent_id=agent_id,
            )
        except TypeError:
            return product_facts(db, workspace_id)
    from sqlalchemy.engine import Engine
    from sqlalchemy.orm import Session
    from core.database.database import SessionLocal

    default_engine = SessionLocal.kw.get("bind")
    is_default_session = (
        isinstance(db, Session)
        and isinstance(getattr(db, "bind", None), Engine)
        and (default_engine is None or db.bind is default_engine)
        and not db.in_nested_transaction()
    )
    if not is_default_session:
        return product_facts(
            db, workspace_id, driving_user_id=driving_user_id, is_super_admin=is_super_admin, agent_id=agent_id,
        )
    return await asyncio.to_thread(
        _product_facts_on_own_session,
        workspace_id,
        driving_user_id=driving_user_id,
        is_super_admin=is_super_admin,
        agent_id=agent_id,
    )


class ProductFactsSection(BaseSection):
    """The edition, its Settings sections, active modules and the workspace's helpers, so Auto stops inventing them."""

    name: str = "product_facts"
    priority: int = 2
    # PRD-312 US-312-01: bumped from 480 to 680 so Active Workspace Modules (placed before helpers) never silently truncate.
    max_tokens: Optional[int] = 680

    async def render(self, ctx: SectionContext) -> str:
        if getattr(ctx, "widget_mode", False):
            return ""
        try:
            extra = getattr(ctx, "kwargs", None) or {}
            agent = getattr(ctx, "agent", None)
            agent_id = getattr(agent, "id", None) if agent is not None else None
            return await product_facts_off_loop(
                ctx.db_session,
                ctx.workspace_id,
                driving_user_id=extra.get("driving_user_id"),
                is_super_admin=bool(extra.get("is_super_admin", False)),
                agent_id=agent_id,
            )
        except Exception:
            logger.exception("ProductFactsSection.render failed; the prompt goes without it")
            return ""
