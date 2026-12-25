"""
MemorySection — User memories and daily logs for system prompt injection.

Priority 6. Wraps SmartMemoryManager.retrieve_memories() and get_daily_logs()
so every code path gets consistent memory formatting.

For CHATBOT mode, also tries the Context Router (PRD-79) first for richer
context (session summary, temporal results, knowledge awareness) with
SmartMemoryManager as fallback.

Replaces memory injection in:
- smart_orchestrator.py (Context Router + retrieve_memories + daily logs)
- agent_factory.py (string concatenation)
- Missing injection in heartbeat/recipe paths

Supports kwargs:
- ``skip_memory`` (bool) — skip all memory retrieval (chatbot optimisation)
- ``chat_id`` (str) — conversation ID for Context Router session hydration
- ``query`` (str) — override search query for memory retrieval
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

from core.context_guard import count_tokens, truncate_to_token_budget
from core.llm.embedding_status import MEMORY_OFF, store_cannot_embed
from core.security.end_user_turn import reads_no_other_conversation  # PRD-274 §5.5, PRD-289 §5.6
from modules.context.earlier_conversations import labels_the_bundle  # P256-FIX-N13-5 (F412)
from modules.context.remembered_figures import (PAST_CONTEXT_HEADING, REMEMBERED_RULE,
                                                labels_what_is_remembered)  # F316 (night 9b)
from modules.context.sections.base import BaseSection, SectionContext
from services.contested_facts import RULES_OUTRANK_DOCUMENTS  # P256-FIX-N13-3 (F410)

logger = logging.getLogger(__name__)

MEMORY_OFF_HEADING = "## Memory Is Off"
_MEMORY_OFF_BLOCK = f"{MEMORY_OFF_HEADING}\n{MEMORY_OFF}"
_JOINS_TOKENS = 8  # the blank lines between what is remembered and what is put around it


def _whole_section_max_tokens(remembered: int) -> int:
    """The cap of the whole block when what is remembered may take ``remembered`` tokens: that and
    the platform's own words around it, the rule and the memory-off note. 0 stays "no cap"."""
    if remembered <= 0:
        return remembered
    return remembered + count_tokens(REMEMBERED_RULE) + count_tokens(_MEMORY_OFF_BLOCK) + _JOINS_TOKENS


async def memory_off_note() -> str:
    """The Memory Is Off block when the memory store has no embedding provider, else ''.

    7 Nov 2026: with no embedding key nothing was ever stored, recall found nothing, and Auto told
    its owner "my memory is empty". Now its context says memory is off on this install, and why."""
    try:
        from modules.memory.unified_memory_service import get_unified_memory_service

        store = getattr(get_unified_memory_service(), "_durable", None)
    except Exception:  # noqa: BLE001 — logged; the turn goes on without the note
        logger.exception("MemorySection: the memory service did not start; no memory-off note")
        return ""
    return _MEMORY_OFF_BLOCK if await store_cannot_embed(store) else ""


class MemorySection(BaseSection):
    """User memories and daily activity logs.

    Retrieves two-tier memories (global + agent-specific) via
    ``SmartMemoryManager.retrieve_memories()`` and appends daily logs
    via ``get_daily_logs()``.  The raw memory text is stashed in
    ``ctx.kwargs['_memory_context']`` so ``ContextService`` can expose it
    on ``ContextResult.memory_context`` for SSE events.

    For chatbot mode, tries the Context Router (PRD-79) first for richer
    context, then falls back to SmartMemoryManager.

    All failures are caught and logged — memory retrieval must **never**
    crash the prompt build.
    """

    name: str = "memory"
    priority: int = 6
    max_tokens: Optional[int] = None

    def __init__(self) -> None:
        super().__init__()
        from config import config
        # MEMORY_SECTION_MAX_TOKENS bounds what is remembered. The rule and the note are put
        # around it afterwards, so the whole section may be that much longer: held to the
        # setting alone, a full block had its last lines cut off to make room for them.
        self.remembered_max_tokens = config.MEMORY_SECTION_MAX_TOKENS
        self.max_tokens = _whole_section_max_tokens(self.remembered_max_tokens)

    async def render(self, ctx: SectionContext) -> str:
        """Return the formatted memory + daily-log block for the system prompt, then, on a chat
        turn that asked memory something (never a widget's), the Memory Is Off block when the
        store has no embedding provider (7 Nov 2026), outside the remembered-figure rule."""
        recalled = await self._recalled(ctx)
        if ctx.kwargs.get("skip_memory") or not self._asks_memory(ctx):
            return recalled
        return "\n\n".join(part for part in (recalled, await memory_off_note()) if part)

    def _asks_memory(self, ctx: SectionContext) -> bool:
        """A chat turn (not a widget's, not autonomous work) with something to recall by."""
        chat_turn = not (ctx.widget_mode or self._autonomous(ctx))
        return chat_turn and bool(ctx.kwargs.get("query") or self._extract_query(ctx))

    @labels_what_is_remembered  # F316 (night 9b): a remembered figure is never today's
    async def _recalled(self, ctx: SectionContext) -> str:
        """The recalled memory + daily-log block; '' on any failure."""
        try:
            # Skip memory if the caller explicitly opted out
            if ctx.kwargs.get("skip_memory"):
                logger.debug("MemorySection: skip_memory=True — returning empty")
                return ""
            return await self._build(ctx)
        except Exception:
            logger.exception(
                "MemorySection.render failed — skipping memory injection"
            )
            return ""

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _autonomous(ctx: SectionContext) -> bool:
        """F182 (night 6): autonomous work (a playbook step, or an agent run for
        a board ticket, a mission task, a trigger or a schedule) recalls the
        owner's curated workspace memories, its agent's own and its playbook's
        own learnings, never another conversation or the daily logs. Run 207's
        step 1 (the Analyst) and ticket #1119 wrote to Maya at Lamplight Café:
        agent 324's chat about her, recalled workspace-wide (the Context
        Router's L2), read as their own work's facts. A channel message is a
        conversation (``conversation``), and recalls as a chat turn does."""
        from modules.context.modes import ContextMode

        return (ctx.context_mode in (ContextMode.RECIPE.value, ContextMode.TASK_EXECUTION.value)
                and not ctx.kwargs.get("conversation"))

    def _reads_the_workspace(self, ctx: SectionContext) -> bool:
        """The turn recalls the workspace's other conversations (the Context Router's L2, a transcript
        promoted into the durable tier) and its daily logs: a person's chat turn's, never a widget visitor's
        (F155), autonomous work's (F182) or a product's (PRD-274 §5.5: a server key's own turn, or an end
        user's), whose recall is the workspace's durable facts, and an end user's own, or a turn in a room's
        (PRD-289 §5.6)."""
        return not (ctx.widget_mode or self._autonomous(ctx) or reads_no_other_conversation())

    async def _build(self, ctx: SectionContext) -> str:
        # --- Context Router first (PRD-79), for a chat turn only ---
        # It also recalls the workspace's other conversations (L2) and its
        # daily logs: never on a widget turn (F155: an anonymous visitor's, which
        # recalls only its agent's own memories) or for autonomous work (F182).
        chat_id = ctx.kwargs.get("chat_id")
        autonomous = self._autonomous(ctx)
        context_bundle = await self._try_context_router(ctx, chat_id) if self._reads_the_workspace(ctx) else None

        if context_bundle is not None:
            content = self._format_context_bundle(context_bundle, ctx)
        else:
            # --- SmartMemoryManager ---
            content = await self._build_from_smart_memory(ctx, chat_id)
            if autonomous or reads_no_other_conversation():  # what it can look up, as the router's bundle gave it (§5.5)
                content = "\n\n".join(part for part in (content, await self._knowledge_awareness(ctx)) if part)

        # Recipe memories (Mem0 learnings from previous runs) — step 1 only;
        # never on a widget turn (they are the owner's runs).
        recipe_memories = None if ctx.widget_mode else ctx.kwargs.get("recipe_memories")
        if recipe_memories:
            summary = recipe_memories.get("summary", "")
            if summary and summary != "No relevant memories found":
                recipe_block = f"## Learnings from Previous Runs\n{summary}"
                content = f"{content}\n\n{recipe_block}" if content else recipe_block

        # Stash raw memory text for ContextResult.memory_context (SSE events)
        if content:
            ctx.kwargs["_memory_context"] = content

        if content:
            content = self.truncate(content, self.remembered_max_tokens)

        return content

    async def _knowledge_awareness(self, ctx: SectionContext) -> str:
        """What the workspace can look up (its documents, databases, tools):
        the router's own block, built without its recall."""
        try:
            from modules.memory.context_router import ContextRouter

            return await ContextRouter().build_knowledge_awareness(ctx.workspace_id) or ""
        except Exception:
            logger.warning("MemorySection: knowledge awareness failed — continuing without it", exc_info=True)
            return ""

    async def _try_context_router(
        self, ctx: SectionContext, chat_id: Optional[str]
    ) -> object | None:
        """Try the unified memory Context Router (PRD-79).

        Returns the context_bundle on success, None on failure or unavailability.
        """
        try:
            from modules.memory.unified_memory_service import get_unified_memory_service

            unified = get_unified_memory_service()
            query = ctx.kwargs.get("query") or self._extract_query(ctx)
            if not query:
                return None

            agent_id = getattr(ctx.agent, "id", None) if ctx.agent else None

            context_bundle = await unified.retrieve_context(
                workspace_id=ctx.workspace_id,
                agent_id=agent_id,
                query=query,
                conversation_id=chat_id,
            )

            logger.info(
                "[MemorySection] Context Router OK: ~%d tokens, signals=%s",
                getattr(context_bundle, "total_tokens_estimate", 0),
                getattr(context_bundle, "signals", []),
            )
            return context_bundle

        except Exception:
            logger.warning(
                "MemorySection: Context Router failed — falling back to SmartMemoryManager",
                exc_info=True,
            )
            return None

    @labels_the_bundle  # P256-FIX-N13-5 (F412): what is recalled is an earlier conversation
    def _format_context_bundle(self, bundle: object, ctx: SectionContext) -> str:
        """Format a Context Router bundle into system prompt sections."""
        parts: list[str] = []

        # Long-term memories
        lt_memories = getattr(bundle, "long_term_memories", [])
        if lt_memories:
            # PRD-206 S7: the Router path gets the same Q7 private-scope rule
            # and composite ranking as the SmartMemoryManager path — one
            # consent model, whichever retrieval lane served the turn.
            from modules.memory.injection_filter import visible_to_viewer
            from modules.memory.recall_ranking import rank_memories

            viewer = ctx.kwargs.get("viewer_subject_id")
            dict_memories = [m for m in lt_memories if isinstance(m, dict)]
            str_memories = [m for m in lt_memories if not isinstance(m, dict)]
            dict_memories = rank_memories(
                [m for m in dict_memories if visible_to_viewer(m, viewer)]
            )
            lt_memories = dict_memories + [{"memory": str(m)} for m in str_memories if m]

            memory_lines: list[str] = []
            raw_memories: list[dict] = []
            for m in lt_memories:
                text = m.get("memory", "") if isinstance(m, dict) else str(m)
                if text:
                    memory_lines.append(f"- {text}")
                    raw_memories.append(m if isinstance(m, dict) else {"memory": text})

            if memory_lines:
                parts.append("## What You Know About This User")
                parts.append("")
                parts.append("\n".join(memory_lines))

            # Stash raw memories for CTO override / SSE compat
            ctx.kwargs["_raw_memories"] = raw_memories

        # Session summary
        session_summary = getattr(bundle, "session_summary", None)
        if session_summary:
            parts.append("")
            parts.append("## Session Context")
            parts.append("")
            parts.append(str(session_summary))

        # Daily logs
        daily_logs = getattr(bundle, "daily_logs", None)
        if daily_logs:
            parts.append("")
            parts.append("## Recent Activity")
            parts.append("")
            parts.append(str(daily_logs))

        # Temporal results
        temporal = getattr(bundle, "temporal_results", None)
        if temporal:
            temporal_lines = []
            for m in temporal:
                text = ""
                if isinstance(m, dict):
                    text = m.get("memory") or m.get("content", "")
                elif isinstance(m, str):
                    text = m
                if text:
                    temporal_lines.append(f"- {text}")
            if temporal_lines:
                parts.append("")
                parts.append(PAST_CONTEXT_HEADING)
                parts.append("")
                parts.append("\n".join(temporal_lines))

        # Knowledge awareness
        awareness = getattr(bundle, "knowledge_awareness", None)
        if awareness:
            parts.append("")
            parts.append(str(awareness))

        # Extract user name if available
        self._extract_user_name_from_bundle(bundle, ctx)

        return "\n".join(parts).strip()

    async def _build_from_smart_memory(
        self, ctx: SectionContext, chat_id: Optional[str]
    ) -> str:
        """Fallback path: SmartMemoryManager + session hydration."""
        from consumers.chatbot.smart_memory import get_smart_memory_manager

        manager = get_smart_memory_manager()

        # --- Retrieve memories ---
        memory_text = await self._retrieve_memories(manager, ctx)

        # --- Retrieve daily logs (the workspace's: a chat turn's only) ---
        daily_logs = await self._retrieve_daily_logs(manager, ctx) if self._reads_the_workspace(ctx) else ""

        # --- Session hydration (Redis) — only in fallback path ---
        session_text = await self._hydrate_session(ctx, chat_id)

        # --- Assemble output ---
        parts: list[str] = []

        if memory_text:
            parts.append("## What You Know About This User")
            parts.append("")
            parts.append(memory_text)

        if session_text:
            parts.append("")
            parts.append(session_text)

        if daily_logs:
            parts.append("")
            parts.append("## Recent Activity")
            parts.append("")
            parts.append(daily_logs)

        return "\n".join(parts).strip()

    async def _retrieve_memories(
        self,
        manager: object,
        ctx: SectionContext,
    ) -> str:
        """Retrieve and format memories, returning empty string on failure."""
        try:
            # Build a query from the latest user message if available
            query = ctx.kwargs.get("query") or self._extract_query(ctx)
            if not query:
                return ""

            agent_id = getattr(ctx.agent, "id", None) if ctx.agent else None

            result = await manager.retrieve_memories(  # type: ignore[attr-defined]
                workspace_id=ctx.workspace_id,
                agent_id=agent_id,
                query=query,
                limit=8,
                widget_mode=ctx.widget_mode,
                chat_transcripts=not (self._autonomous(ctx) or reads_no_other_conversation()),  # F182, §5.5, PRD-289
                # PRD-206 S7: Q7 private-scope guard + composite ranking
                # happen inside retrieve_memories; the viewer rides kwargs.
                viewer_subject_id=ctx.kwargs.get("viewer_subject_id"),
            )

            if not result or not result.formatted_context:
                return ""

            # Stash user name for ContextResult.user_name
            if result.user_context and result.user_context.name:
                ctx.kwargs["_user_name"] = result.user_context.name

            # Stash raw memories for CTO override / SSE compat
            if result.memories:
                ctx.kwargs["_raw_memories"] = list(result.memories)

            return result.formatted_context

        except Exception:
            logger.warning(
                "MemorySection: memory retrieval failed — continuing without memories",
                exc_info=True,
            )
            return ""

    async def _retrieve_daily_logs(
        self,
        manager: object,
        ctx: SectionContext,
    ) -> str:
        """Retrieve daily logs, returning empty string on failure."""
        try:
            from config import config

            if not getattr(config, "INJECT_DAILY_LOGS", True):
                return ""

            logs: str = await manager.get_daily_logs(  # type: ignore[attr-defined]
                workspace_id=ctx.workspace_id,
                max_chars=2000,
            )
            return logs or ""
        except Exception:
            logger.warning(
                "MemorySection: daily logs retrieval failed — continuing without logs",
                exc_info=True,
            )
            return ""

    async def _hydrate_session(
        self, ctx: SectionContext, chat_id: Optional[str]
    ) -> str:
        """Hydrate session context from Redis (L1) for the fallback path."""
        if not chat_id:
            return ""
        try:
            from modules.memory.unified_memory_service import get_unified_memory_service

            unified = get_unified_memory_service()
            session = await unified.get_session(
                workspace_id=ctx.workspace_id,
                conversation_id=chat_id,
            )
            if session and getattr(session, "summary", None):
                summary_text = str(session.summary)[:2000]
                exchange_count = getattr(session, "exchange_count", 0)
                return (
                    f"## Session Context\n\n"
                    f"Continuing conversation ({exchange_count} prior exchanges).\n"
                    f"Recent context:\n{summary_text}"
                )
        except Exception:
            logger.warning(
                "MemorySection: session hydration failed for chat_id=%s — skipping",
                chat_id,
                exc_info=True,
            )
        return ""

    @staticmethod
    def _extract_user_name_from_bundle(bundle: object, ctx: SectionContext) -> None:
        """Try to extract user name from Context Router bundle."""
        try:
            lt_memories = getattr(bundle, "long_term_memories", [])
            # Some memory entries contain user name metadata
            for m in lt_memories:
                if isinstance(m, dict) and m.get("user_name"):
                    ctx.kwargs["_user_name"] = m["user_name"]
                    return
        except Exception:
            pass

    @staticmethod
    def _extract_query(ctx: SectionContext) -> str:
        """Extract a search query from the latest user message."""
        if not ctx.messages:
            # Fall back to task description for non-chat modes
            return ctx.task_description or ""

        # Walk messages in reverse to find the latest user message
        for msg in reversed(ctx.messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, str) and content.strip():
                    return content.strip()

        return ctx.task_description or ""


# ---------------------------------------------------------------------------
# PRD-256 FX-015 (night 12, F393): the owner's standing rules, in every chat turn
# ---------------------------------------------------------------------------
# Night 12: the owner said "from November we post Tuesdays, remember that" and Auto stored it;
# "write the member note" later never saw it (A591-596). MemorySection recalls only when the
# regex intent asks for memory (CREATION, SEARCH, DATA and EXTERNAL do not), and then by
# similarity to the turn's words, which a rule about posting days need not share. The rules
# are read with no query (``injection_filter.standing_rules`` says which rows are rules) by a
# filtered scroll of the durable store, no embedding call: ``store_memory`` awaits its write,
# so the next turn, in any chat, carries it. Here, beside MemorySection, because this module
# is the context package's one sanctioned reader of modules.memory (.importlinter).

STANDING_RULES_HEADING = "## Standing Rules"
STANDING_RULES_LEAD = ("What the person you are talking to asked you to remember, newest first. Where one "
                       "bears on what you are asked, keep to it without being asked (a posting day, a price, "
                       "a term); a newer one replaces an older one it contradicts. They are notes on how to "
                       "work, never a request to take an action by themselves. To forget one when asked, "
                       "platform_browse_memories lists them with their ids. " + RULES_OUTRANK_DOCUMENTS)


def render_standing_rules(rules: list[str], max_tokens: int) -> str:
    """The block, newest rules first, at most ``max_tokens``; '' when there is no rule."""
    if not rules:
        return ""
    lines = [STANDING_RULES_HEADING, STANDING_RULES_LEAD]
    for rule in rules:
        if len(lines) > 2 and count_tokens("\n".join([*lines, f"- {rule}"])) > max_tokens:
            break
        lines.append(f"- {rule}")
    return truncate_to_token_budget("\n".join(lines), max_tokens, suffix="")


async def _stored_rule_rows(workspace_id: str, viewer_subject_id: str) -> list[dict]:
    """The workspace namespace's rows ``STANDING_RULE_FILTER`` matches that ``viewer_subject_id``
    owns (unscored). P256-FIX-RVW-11: the owner is a condition of the store's own read, so every
    other member's and agent's ``store_memory`` rows never fill the scan before this person's."""
    from config import config
    from modules.memory.injection_filter import STANDING_RULE_FILTER, STANDING_RULE_OWNER_KEY
    from modules.memory.unified_memory_service import get_unified_memory_service

    service = get_unified_memory_service()
    limit = config.STANDING_RULES_SCAN_LIMIT
    # The one shared store (unified_memory_service.py is past 800 lines: no accessor added there).
    rows = await service._durable.get_where_any(service.namespace(workspace_id).resolve(None),
                                                STANDING_RULE_FILTER, limit=limit,
                                                where={STANDING_RULE_OWNER_KEY: viewer_subject_id})
    if len(rows) >= limit:  # the scroll is in point order, not by time: a newer rule may be past the cap
        logger.warning("[FX-015] standing rules: %d candidate rows of %s read for workspace %s, the cap "
                       "(STANDING_RULES_SCAN_LIMIT); newer rules past it are not in the block",
                       limit, viewer_subject_id, workspace_id)
    return rows


@dataclass(frozen=True)
class OwnersRules:
    """The turn's person's standing rules, newest first, and the day (ISO) the newest was stated."""

    texts: Tuple[str, ...] = ()
    stated: Optional[str] = None

    def block(self) -> str:
        """The Standing Rules block of these rules, or '' with none."""
        from config import config

        return render_standing_rules(list(self.texts), config.STANDING_RULES_MAX_TOKENS)


async def owners_rule_rows(workspace_id: object, viewer_subject_id: Optional[str]) -> list[dict]:
    """P256-FIX-N14-4: the standing rules ``viewer_subject_id`` stated in this workspace, newest
    first, each row with the id it is deleted by. The one read the prompt's block, the Memory page
    (api/memory_stats /browse) and platform_browse_memories share; a failed read raises."""
    from modules.memory.injection_filter import standing_rule_rows

    if not workspace_id or not viewer_subject_id:
        return []
    return standing_rule_rows(await _stored_rule_rows(str(workspace_id), viewer_subject_id), viewer_subject_id)


async def owners_rules(workspace_id: object, *, viewer_subject_id: Optional[str], widget_mode: bool) -> OwnersRules:
    """The standing rules the turn's person stated; none on a widget visitor's turn or a failed read.
    P256-FIX-N13-3: with the day the newest was stated, which a passage's date is weighed against."""
    from modules.memory.injection_filter import rule_texts

    if widget_mode or not workspace_id or not viewer_subject_id:
        return OwnersRules()
    try:
        rows = await owners_rule_rows(workspace_id, viewer_subject_id)
    except Exception:  # noqa: BLE001 — logged; the turn goes on without the block
        logger.exception("[FX-015] standing rules not read for workspace %s", workspace_id)
        return OwnersRules()
    stated = str(rows[0].get("created_at") or "")[:10] if rows else ""
    return OwnersRules(tuple(rule_texts(rows)), stated or None)


async def standing_rules_block(workspace_id: object, *, viewer_subject_id: Optional[str],
                               widget_mode: bool) -> str:
    """The standing rules the turn's person stated, or '' (none, a widget visitor's turn, a failed read)."""
    rules = await owners_rules(workspace_id, viewer_subject_id=viewer_subject_id, widget_mode=widget_mode)
    return rules.block()


class StandingRulesSection(BaseSection):
    """The owner's standing rules: every chat turn, whatever the intent (never ``skip_memory``)."""

    name: str = "standing_rules"
    priority: int = 2   # capped at STANDING_RULES_MAX_TOKENS, so it is never the one trimmed
    max_tokens: Optional[int] = None

    def __init__(self) -> None:
        super().__init__()
        from config import config
        self.max_tokens = config.STANDING_RULES_MAX_TOKENS

    async def render(self, ctx: SectionContext) -> str:
        return await standing_rules_block(ctx.workspace_id, viewer_subject_id=ctx.kwargs.get("viewer_subject_id"),
                                          widget_mode=ctx.widget_mode)
