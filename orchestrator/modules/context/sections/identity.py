"""
IdentitySection — Agent name, role, persona, personality.

Priority 1 (never dropped). Renders agent name, role, persona,
personality, and response formatting guidance.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, Optional

from modules.context.sections.base import BaseSection, SectionContext

# F155: what a widget turn is told about where it is. True for every key: no
# scope lets a widget change the owner's agents, playbooks, settings or apps.
WIDGET_CHAT_NOTE = (
    "\n## Where you are\n"
    "This is a public website chat: use only the tools you are given here. The owner's "
    "agents, playbooks, settings and connected apps can't be changed from this chat."
)

logger = logging.getLogger(__name__)

# The stored prompts Auto's chat prompt is built from (PRD-294 §4.2). ``AutomatosPersonality`` reads
# each where it uses it, on the event loop; they are read here first, in the worker thread, so that
# build finds every one in the registry's cache and makes no database read of its own.
_CHAT_SLUGS = (
    "chatbot-friendly", "chatbot-professional", "chatbot-technical", "auto-base", "auto-tools",
    "auto-platform-skill", "auto-memory-rules", "auto-what-i-avoid", "auto-owner-rules", "auto-how-i-respond",
)
_EXECUTION_POLICY_SLUG = "auto-execution-policy"


def _read_chat_prompts():
    """Read Auto's chat prompts into the registry's cache; returns the execution policy's live prompt."""
    from core.services.prompt_registry import live_prompt

    for slug in _CHAT_SLUGS:
        live_prompt(slug)
    return live_prompt(_EXECUTION_POLICY_SLUG)


class IdentitySection(BaseSection):
    """Agent identity: name, role, persona, personality.

    Always included (priority 1) so the agent knows who it is
    regardless of which code path invokes the LLM.

    When ``personality=True`` (CHATBOT mode), generates the full
    personality-aware prompt via ``AutomatosPersonality`` — including
    platform skill, tool guidance, action response style, and
    self-learning instructions.  Memory is NOT included here (handled
    by ``MemorySection``).
    """

    name: str = "identity"
    priority: int = 1
    max_tokens: Optional[int] = None

    async def render(self, ctx: SectionContext) -> str:  # noqa: C901
        """Build the identity block for the system prompt.

        The stored prompt it sends (PRD-294 §4.2: "auto-execution-policy" in chat, "agent-identity"
        elsewhere) is read live for each build, in a worker thread: on a cache miss the read goes
        to the database.
        """
        try:
            from core.services.prompt_registry import live_prompt

            if ctx.kwargs.get("personality"):
                execution_policy = await asyncio.to_thread(_read_chat_prompts)
                return self._build_chatbot_identity(ctx, execution_policy.text)
            agent_identity = await asyncio.to_thread(live_prompt, "agent-identity")
            return self._build(ctx, agent_identity.text)
        except Exception:
            logger.exception("IdentitySection.render failed — returning minimal identity")
            agent_name = getattr(ctx.agent, "name", "Agent") if ctx.agent else "Agent"
            return f"You are {agent_name}, an AI agent on the Automatos platform."

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build(self, ctx: SectionContext, agent_identity: str) -> str:
        """Basic identity for non-chatbot modes (task_execution, heartbeat, etc.): ``agent_identity``,
        the live text of the stored prompt "agent-identity" (PRD-294 §4.2), filled with the agent's
        name, role, workspace, description and persona (custom prompt or DB persona relationship)."""
        agent = ctx.agent
        agent_name = getattr(agent, "name", "Agent") if agent else "Agent"
        agent_type = getattr(agent, "agent_type", "assistant") if agent else "assistant"
        description = getattr(agent, "description", None) if agent else None
        persona_text = self._get_persona_text(agent)

        return self.agent_identity(
            agent_identity,
            agent_name=agent_name, agent_type=agent_type, workspace_name=ctx.workspace_name or ctx.workspace_id,
            description_block=f"\n\n{description}" if description else "",
            persona_block=f"\n\n## Persona & Communication Style\n{persona_text}" if persona_text else "",
        )

    def agent_identity(self, text: str, **values: Any) -> str:
        """``text`` (the stored prompt "agent-identity", or a prompt test's draft) filled with ``values``, the
        contract's five names, then cut to ``max_tokens`` when the section has one."""
        from core.services.prompt_contracts import fill_prompt

        content = fill_prompt("agent-identity", text, **values)
        if self.max_tokens:
            content = self.truncate(content, self.max_tokens)
        return content

    def _build_chatbot_identity(self, ctx: SectionContext, execution_policy: str) -> str:
        """Full chatbot personality prompt via AutomatosPersonality, ending with ``execution_policy``
        (the live text of the stored prompt "auto-execution-policy", PRD-294 §4.2).

        Replaces the call to ``get_happy_system_prompt()`` in the old
        chatbot path.  Includes base identity, platform skill, tool
        guidance, action response style, and self-learning — but NOT
        memory (``MemorySection`` handles that separately).

        PRD-137 Fix #3: also appends the agent's own description and
        persona, so non-Auto agents (e.g. Shopify widget) carry their
        identity in the prompt without needing a second injection in
        ``StreamingChatService``. This makes ``IdentitySection`` the
        single owner of identity content for all modes.

        Auto's soul is its row's persona (7 Nov 2026): it is the base prompt's
        personality block, and is not appended again as a persona section.
        """
        from consumers.chatbot.personality import AutomatosPersonality
        from services.orchestrator_auto_agent import is_workspace_auto

        agent_name = ctx.kwargs.get("agent_name")
        if not agent_name:
            agent_name = getattr(ctx.agent, "name", "Agent") if ctx.agent else "Agent"

        user_name = ctx.kwargs.get("_user_name") or ctx.kwargs.get("user_name")
        orch_settings = self._orchestrator_settings(ctx)

        # F155: a widget turn is not told Auto's owner-facing platform skill (what
        # the owner can have built, installed and connected) or to learn into
        # memory (a widget turn stores none, F154); it is told where it is.
        from core.security.surface import widget_turn

        visitor = widget_turn()
        agent = ctx.agent
        persona_text = self._get_persona_text(agent)
        auto = is_workspace_auto(agent)
        parts = [
            AutomatosPersonality.get_base_system_prompt(
                user_name=user_name,
                agent_name=agent_name,
                orchestrator_settings=orch_settings or None,
                soul=persona_text if auto else None,
            ),
            *([] if visitor else [AutomatosPersonality.get_platform_skill()]),
            AutomatosPersonality.get_tool_guidance_prompt(has_tools=True),
            AutomatosPersonality.get_action_response_style(),
            AutomatosPersonality.get_anti_patterns(),
            *([] if visitor else [AutomatosPersonality.get_self_learning_instruction()]),
        ]

        # PRD-137 Fix #3: append agent's own description + persona text (Auto's is its soul, above).
        description = getattr(agent, "description", None) if agent else None
        if description and str(description).strip():
            parts.append(f"\n## Agent Description\n{str(description).strip()}")

        if persona_text and not auto:
            parts.append(f"\n## Persona & Communication Style\n{persona_text}")

        # Execution policy — always on for chatbot mode: the stored prompt's live text (PRD-294 §4.2)
        parts.append(execution_policy)
        if visitor:
            # Last, so it is the most recent thing the identity says.
            parts.append(WIDGET_CHAT_NOTE)

        # No max_tokens truncation — the full chatbot personality is essential
        return "\n".join(parts)

    @staticmethod
    def _orchestrator_settings(ctx: SectionContext) -> Dict[str, Any]:
        """The turn's orchestrator settings (mode, communication style): the caller's, else the
        workspace's (cached ``load_orchestrator_settings``), else {}."""
        from consumers.chatbot.personality import load_orchestrator_settings

        settings: Dict[str, Any] = ctx.kwargs.get("orchestrator_settings", {})
        if settings:
            return settings
        try:
            return load_orchestrator_settings(ctx.workspace_id)
        except Exception:
            logger.exception("Could not load orchestrator settings for %s; using the defaults", ctx.workspace_id)
            return {}

    @staticmethod
    def _get_persona_text(agent: Any) -> str:
        """Extract persona text from the agent record, if available."""
        if agent is None:
            return ""
        try:
            # Custom persona prompt takes precedence
            if getattr(agent, "use_custom_persona", False):
                prompt = getattr(agent, "custom_persona_prompt", None)
                if prompt and str(prompt).strip():
                    return str(prompt).strip()

            # DB persona relationship
            persona = getattr(agent, "persona", None)
            if persona is not None:
                system_prompt = getattr(persona, "system_prompt", None)
                if system_prompt and str(system_prompt).strip():
                    return str(system_prompt).strip()
        except Exception:
            logger.warning("Failed to load persona for agent %s", getattr(agent, "id", "?"), exc_info=True)
        return ""
