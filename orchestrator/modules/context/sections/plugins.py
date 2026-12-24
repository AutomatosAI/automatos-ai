"""
PluginsSection -- Plugin tier-1 summary and tier-2 content for the agent.

Priority 5. Renders plugin context so the LLM understands what plugin
capabilities are available. A plugin the agent holds whole as skills
(``materialized_skill_ids``) is left to SkillsSection.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from modules.context.sections.base import BaseSection, SectionContext

logger = logging.getLogger(__name__)


def _held_skill_ids(agent: Any) -> set[int]:
    """The ids of the agent's active skills: the ones SkillsSection puts in the prompt."""
    skills = getattr(agent, "skills", None) or []
    return {skill.id for skill in skills if getattr(skill, "is_active", True)}


def _not_held_as_skills(plugin_rows: Sequence[Any], agent: Any) -> list:
    """The ``(assignment, plugin)`` rows whose content the agent does not already hold as skills.

    A plugin can be assigned without its materialized skills being linked to the agent, or with
    one of them detached or switched off since; the rest of its content then reaches the prompt
    only from here, so a plugin is left out only when the agent holds every one of its skills."""
    held = _held_skill_ids(agent)
    return [
        row for row in plugin_rows
        if not row[1].materialized_skill_ids or not held.issuperset(row[1].materialized_skill_ids)
    ]


class PluginsSection(BaseSection):
    """Plugin tier-1 + tier-2 content for the agent's prompt.

    Delegates to ``PluginContextService`` for the heavy lifting:
    - ``build_tier1_summary()`` -- lightweight overview (~200 tokens)
    - ``build_tier2_content()`` -- detailed content (~2000 tokens), awaited

    Leaves out a plugin whose materialized skills the agent holds, every one.
    """

    name: str = "plugins"
    priority: int = 5
    max_tokens: Optional[int] = 2000

    async def render(self, ctx: SectionContext) -> str:
        """Render plugin tier-1 + tier-2 blocks."""
        from core.security.surface import keyed_turn, widget_agent_lock

        lock = widget_agent_lock()
        if keyed_turn() and (lock is None or lock != getattr(ctx.agent, "id", None)):
            # F155: on a widget turn, only the agent the key is locked to brings
            # its own plugins; none when any agent (Auto included) may answer it.
            return ""
        try:
            return await self._build(ctx)
        except Exception:
            logger.warning("PluginsSection.render failed", exc_info=True)
            return ""

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _build(self, ctx: SectionContext) -> str:
        """Tier 1 and tier 2 for the agent's plugins. F105 (4 Nov): tier 2 is awaited here;
        its sync wrapper blocked the event loop for up to 30 s on a plugin file fetch."""
        agent = ctx.agent
        db = ctx.db_session
        if agent is None or db is None:
            return ""

        agent_id = getattr(agent, "id", None)
        if not agent_id:
            return ""

        from core.security.surface import keyed_turn
        from core.services.plugin_context_service import PluginContextService

        plugin_svc = PluginContextService(db)
        plugin_rows = plugin_svc.get_assigned_plugins(agent_id)
        if not plugin_rows:
            return ""

        # A widget's or a server key's turn is shown no skills, so nothing is said twice there.
        shown = plugin_rows if keyed_turn() else _not_held_as_skills(plugin_rows, agent)
        if not shown:
            return ""

        parts: list[str] = []

        tier1 = plugin_svc.build_tier1_summary(shown)
        if tier1:
            parts.append(tier1)

        task_context = ctx.task_description or ""
        tier2 = await plugin_svc.build_tier2_content(
            shown, task_context=task_context
        )
        if tier2:
            parts.append(tier2)

        if not parts:
            return ""

        content = "\n\n".join(parts)

        if self.max_tokens:
            content = self.truncate(content, self.max_tokens)
        return content
