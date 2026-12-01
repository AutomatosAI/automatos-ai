"""
ContextService — Single entry point for building LLM context.

Orchestrates section composition, parallel rendering, token budget
allocation, tool loading, and message formatting into a ready-to-use
``ContextResult``.

Usage::

    service = ContextService(db_session)
    result = await service.build_context(
        mode=ContextMode.TASK_EXECUTION,
        agent=agent_record,
        workspace_id="ws_123",
        messages=conversation_messages,
        task_description="Search the web and write a report",
    )
    # result.system_prompt, result.tools, result.messages → ready for LLM
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from modules.context.budget import (
    DEFAULT_BUDGETS,
    RenderedSection,
    TokenBudget,
    TokenBudgetManager,
)
from core.context_guard import count_tokens, get_context_window
from core.security.surface import widget_turn
from modules.context.modes import (
    MODE_CONFIGS,
    ContextMode,
    ModeConfig,
    excluded_tool_names,
    strip_actions_from_surface,
)
from modules.context.planning import (
    PACK_HEADER,
    PlanningContextPack,
    apply_pack_budget,
    trim_to_tokens,
)
from modules.context.ai_identity_rule import with_rule_for_mode
from modules.context.lean_mode import builds_a_lean_turn_in_lean_mode
from modules.context.result import ContextResult
from modules.context.sections import SECTION_REGISTRY, SectionContext
from core.observability.tracer import fire_assembly_trace
from modules.context.sections.conversation import ConversationSection
from modules.context.sections.skills import SKILL_BODIES_KEY, SkillsSection
from modules.context.sections.tools import ToolLoadingStrategy, ToolsSection
from modules.context.window_fit import base_budget, is_small_window, prompt_allowance, scaled_budget, small_window_budget, tool_tokens_sent

# PRD-127: Ephemeral attachments
from modules.attachments.resolver import (
    AttachmentResolver,
    VisionNotSupportedError,
    inject_parts_into_last_user_message,
)
from uuid import UUID

if TYPE_CHECKING:
    from core.llm.model_size import CallRoute

logger = logging.getLogger(__name__)

_budget_manager = TokenBudgetManager()

# PRD-201 S4: sections whose rendered content changes per-turn or per-query.
# They render AFTER the cache-stable prefix so a change in them never
# invalidates the cached static blocks (identity/skills/catalog). ``datetime``
# changes every turn (the canonical volatile block); ``memory``/``business_graph``
# are query-dependent; ``conversation`` renders no system text at all. Every
# other section is treated as cache-stable.
VOLATILE_SECTIONS = frozenset(
    {
        "datetime_context",
        "platform_actions",      # semantic routing re-ranks the catalog against each turn's query
        "documents_inventory",   # F085-B: counts move every time an agent saves a report
        "memory",
        "business_graph",
        "field_memory",
        "planning_history",
        "conversation",
    }
)


@dataclass(frozen=True)
class _Assembly:
    """What steps 3-7 of ``build_context`` produce: the rendered sections, the
    budget's choice among them, the system prompt and the tools."""

    rendered: list[RenderedSection]
    included: list[RenderedSection]
    trimmed_names: list[str]
    budget: TokenBudget
    system_prompt: str
    cacheable_prefix: Optional[str]
    prompt_tokens: int
    tools: list[dict[str, Any]]
    tool_choice: str


def _served_skill_bodies(ctx: SectionContext, sections_included: list[str]) -> list[dict[str, Any]]:
    """PRD-263 US-062: the core skill bodies that served the turn, by content hash.

    The skills section records them as it renders (its render returns text only).
    A skills section the budget dropped put no body in the prompt, so it
    records nothing in the trace.
    """
    if SkillsSection.name not in sections_included:
        return []
    return [dict(body) for body in ctx.kwargs.get(SKILL_BODIES_KEY) or []]


def _route_window(model: Optional[str], db_session: Any, route: Optional[CallRoute], default_total: int) -> int:
    """The window a build is sized to (PRD-285 §5.4).

    With no route, a route to any provider but your own server, or a model other than the route's, the
    window by name as before. On your own server, the row for the server that receives the call. A build
    that names no model (task mode: the agent row carries none, so it has always been sized at
    ``default_total``) takes that window only when it is smaller, so a larger model's build is as before.
    """
    from core.llm.model_size import is_own_server

    if route is None or not is_own_server(route.provider) or (model and model != route.model):
        return get_context_window(model or "", db_session)
    window = get_context_window(route.model, db_session, **route.window_args())
    return window if model else min(window or default_total, default_total)


class ContextService:
    """Single entry point for building LLM context.

    Every code path that calls an LLM should use this service instead of
    building prompts, loading tools, and injecting memory individually.
    """

    def __init__(self, db_session: Any = None) -> None:
        self._db_session = db_session

    @builds_a_lean_turn_in_lean_mode  # Wave 2: a lean agent's chat turn is built in the LEAN mode
    async def build_context(
        self,
        mode: ContextMode,
        agent: Any,
        workspace_id: str,
        messages: Optional[list[dict]] = None,
        task_description: Optional[str] = None,
        recipe_step: Optional[dict] = None,
        complexity_assessment: Any = None,
        tool_hints: Optional[list[str]] = None,
        widget_mode: bool = False,
        attachment_ids: Optional[list[str]] = None,  # PRD-127
        model_id: Optional[str] = None,  # PRD-127: for vision capability check
        **kwargs: Any,
    ) -> ContextResult:
        """Build a complete LLM context for the given *mode*.

        Returns an immutable ``ContextResult`` ready for the LLM call.
        Failures in individual sections are caught and logged — the build
        never crashes due to a single section error.
        """
        start = time.perf_counter()

        # --- 1. Look up mode configuration ---
        config = MODE_CONFIGS.get(mode)
        if config is None:
            logger.error(
                "[ContextService] Unknown mode %r — using CHATBOT defaults", mode
            )
            config = MODE_CONFIGS[ContextMode.CHATBOT]

        # Resolve the driving model ONCE — used for the model-aware budget
        # (PRD-201 S3), the persisted assembly trace (PRD-201 S1), and the
        # attachment vision check (PRD-127). The agent's llm_config carries the
        # model; an explicit model_id kwarg (chat) wins.
        resolved_model_id = model_id
        if not resolved_model_id and agent is not None:
            _llm_config = getattr(agent, "llm_config", {}) or {}
            resolved_model_id = _llm_config.get("model")

        # --- 2. Build SectionContext ---
        # Pass personality flag so IdentitySection can use it
        extra_kwargs = dict(kwargs)
        extra_kwargs["personality"] = config.personality

        ctx = SectionContext(
            agent=agent,
            workspace_id=workspace_id,
            workspace_name=kwargs.get("workspace_name"),
            db_session=self._db_session,
            messages=messages,
            task_description=task_description,
            recipe_step=recipe_step,
            complexity_assessment=complexity_assessment,
            tool_hints=tool_hints,
            # F155: any context built during a widget turn or for work one started
            # (a mission's task, a playbook's step: core.security.surface) is a
            # widget context, whether or not its caller says so.
            widget_mode=widget_mode or widget_turn(),
            # PRD-229: carry the mode so tool loading + the action catalog can
            # apply mode-scoped admission (ask_orchestrator is execution-only).
            context_mode=mode.value if isinstance(mode, ContextMode) else str(mode),
            kwargs=extra_kwargs,
        )

        return await self._build_from_context(
            mode, config, ctx, resolved_model_id, attachment_ids, start
        )

    async def _build_from_context(
        self, mode: ContextMode, config: ModeConfig, ctx: SectionContext,
        resolved_model_id: Optional[str], attachment_ids: Optional[list[str]], start: float,
    ) -> ContextResult:
        """Turn a built ``SectionContext`` into the ``ContextResult`` (steps 3-11)."""
        assembly = await self._render_and_assemble(mode, config, ctx, resolved_model_id)

        # --- 8. Format messages ---
        formatted_messages = self._format_messages(
            config, ctx, assembly.budget, assembly.prompt_tokens, attachment_ids
        )

        # --- 9. Compute final metadata ---
        total_token_estimate = (
            assembly.prompt_tokens
            + sum(count_tokens(m.get("content", "")) for m in formatted_messages)
        )

        # --- 10. PRD-127: Inject attachment parts into messages ---
        formatted_messages, attachment_failures = await self._inject_attachments(
            formatted_messages, attachment_ids, ctx.workspace_id, resolved_model_id, ctx.kwargs.get("llm_manager"),
        )

        elapsed_ms = (time.perf_counter() - start) * 1000

        # --- 11. The immutable result, its log line and its trace ---
        result = self._result(
            mode, ctx, assembly, formatted_messages, total_token_estimate,
            elapsed_ms, resolved_model_id, attachment_failures,
        )
        agent_id = getattr(ctx.agent, "id", "?") if ctx.agent else "?"
        self._log_build(result, agent_id, len(attachment_ids) if attachment_ids else 0)

        # PRD-201 S1: emit the assembly trace onto the observability seam. The
        # durable per-turn row (messages.context_trace) is written by the turn
        # writer from result.to_assembly_trace() regardless of TRACING_ENABLED;
        # this fire only mirrors it to Langfuse when tracing is ON. Guarded —
        # never fails a build.
        fire_assembly_trace(
            trace=result.to_assembly_trace(),
            workspace_id=ctx.workspace_id,
            metadata={"agent_id": agent_id},
        )

        return result

    async def _render_and_assemble(
        self, mode: ContextMode, config: ModeConfig, ctx: SectionContext, resolved_model_id: Optional[str],
    ) -> _Assembly:
        """Steps 3-7: render the mode's sections, fit them to the model's
        budget, assemble the system prompt and load the tools."""
        # --- 3. Instantiate sections from config ---
        sections = self._instantiate_sections(config)

        # PRD-232 US-003: one rank_actions pass per turn. The action catalog
        # (a section, step 4) and the dispatcher narrowing + shadow surface
        # (tool load, step 7) both rank the SAME turn query; this scope makes
        # the su-gated cosine ranking compute once and every surface slice its
        # own view from that one result. Outside the scope rank_actions is
        # unchanged, so nothing but real turn assembly opts in.
        from modules.tools.discovery.action_semantic_index import rank_actions_scope

        with rank_actions_scope():
            # --- 4. Render all sections in parallel ---
            rendered = await self._render_sections(sections, ctx)

            # --- 5. Load tools (before the budget: a small window sets their tokens aside, PRD-285) ---
            tools, tool_choice = await self._load_tools(config, ctx)

            # --- 6. Apply token budget (PRD-201 S3: sized to the model window) ---
            budget = await self._fitted_budget(mode, config, ctx, resolved_model_id, len(rendered), tools)
            included, trimmed_names = _budget_manager.allocate(rendered, budget)

            # --- 7. Assemble system prompt (PRD-201 S4: cache-stable ordering), the AI rule last (PRD-264) ---
            system_prompt, cacheable_prefix = self._assemble_prompt(included)
            system_prompt = with_rule_for_mode(system_prompt, mode, ctx.db_session, ctx.workspace_id, ctx.widget_mode)

        return _Assembly(
            rendered=rendered, included=included, trimmed_names=trimmed_names, budget=budget,
            system_prompt=system_prompt, cacheable_prefix=cacheable_prefix,
            prompt_tokens=count_tokens(system_prompt), tools=tools, tool_choice=tool_choice,
        )

    async def _inject_attachments(
        self, messages: list[dict[str, Any]], attachment_ids: Optional[list[str]],
        workspace_id: str, resolved_model_id: Optional[str], llm_manager: Any = None,
    ) -> tuple[list[dict[str, Any]], list[dict]]:
        """Step 10 (PRD-127): the turn's attachments, in its last user message.

        Returns the messages and the attachments that could not be loaded
        (PRD-223 S0.3). A vision error reaches the caller; any other failure
        tells the model the content did not arrive. The call's manager names its server (PRD-285 §5.7).
        """
        if not attachment_ids:
            return messages, []
        attachment_failures: list[dict] = []
        try:
            resolver = AttachmentResolver(db_session=self._db_session)
            attachment_parts, attachment_failures = await resolver.resolve(
                attachment_ids=[UUID(aid) for aid in attachment_ids],
                workspace_id=UUID(workspace_id),
                model_id=resolved_model_id or "", llm_manager=llm_manager,
            )
            if attachment_parts:
                messages = inject_parts_into_last_user_message(messages, attachment_parts)
                logger.info(
                    "[ContextService] Injected %d attachment parts into messages",
                    len(attachment_parts),
                )
            if attachment_failures:
                logger.warning(
                    "[ContextService] %d attachment(s) unavailable: %s",
                    len(attachment_failures),
                    [f.get("filename") or f.get("attachment_id") for f in attachment_failures],
                )
        except VisionNotSupportedError:
            # Re-raise vision errors — caller should handle
            raise
        except Exception as e:
            logger.error(
                "[ContextService] Attachment resolution failed: %s", e, exc_info=True
            )
            # PRD-223 S0.3: continue without the attachments, but NEVER
            # silently — the model must be told the content did not
            # arrive, or it will infer/fabricate from the filename.
            from modules.attachments.resolver import build_unavailable_marker
            attachment_failures = [
                {"attachment_id": str(aid), "filename": None, "reason": "resolution error"}
                for aid in attachment_ids
            ]
            messages = inject_parts_into_last_user_message(
                messages, [build_unavailable_marker(attachment_failures)]
            )
        return messages, attachment_failures

    @staticmethod
    def _result(
        mode: ContextMode, ctx: SectionContext, assembly: _Assembly, messages: list[dict[str, Any]],
        token_estimate: int, elapsed_ms: float, resolved_model_id: Optional[str],
        attachment_failures: list[dict],
    ) -> ContextResult:
        """Step 11: the immutable ``ContextResult``, with its assembly trace."""
        sections_included = [s.name for s in assembly.included if s.content]

        # PRD-201 S1: the per-section trace the assembler used to discard —
        # every rendered section with its priority, honest token count, whether
        # it rendered anything, and whether the budgeter trimmed it.
        _trimmed_set = set(assembly.trimmed_names)
        section_trace = [
            {
                "name": s.name,
                "priority": s.priority,
                "token_estimate": s.token_estimate,
                "rendered_nonempty": bool(s.content),
                "trimmed": s.name in _trimmed_set,
                "render_ms": s.render_ms,
            }
            for s in assembly.rendered
        ]

        return ContextResult(
            system_prompt=assembly.system_prompt,
            messages=messages,
            tools=assembly.tools,
            tool_choice=assembly.tool_choice,
            mode=mode.value if isinstance(mode, ContextMode) else str(mode),
            sections_included=sections_included,
            sections_trimmed=assembly.trimmed_names,
            token_estimate=token_estimate,
            token_budget=assembly.budget.available_for_sections,
            memory_context=ctx.kwargs.get("_memory_context"),
            user_name=ctx.kwargs.get("_user_name"),
            preparation_time_ms=elapsed_ms,
            model=resolved_model_id,
            budget_total=assembly.budget.total,
            sections=section_trace,
            injected_memory_ids=list(ctx.kwargs.get("_injected_memory_ids") or []),
            skill_bodies=_served_skill_bodies(ctx, sections_included),
            cacheable_prefix=assembly.cacheable_prefix,
            attachment_failures=attachment_failures,
        )

    @staticmethod
    def _log_build(result: ContextResult, agent_id: Any, attachment_count: int) -> None:
        """One INFO line per build: sections, trims, tokens, tools and prep time."""
        logger.info(
            "[ContextService] mode=%s agent=%s sections=%s trimmed=%s "
            "token_estimate=%d/%d tools=%d attachments=%d prep_time=%.1fms",
            result.mode, agent_id, result.sections_included, result.sections_trimmed,
            result.token_estimate, result.token_budget, len(result.tools), attachment_count,
            result.preparation_time_ms,
        )

    # ------------------------------------------------------------------
    # Planning Context Pack (PRD-164 S1, Q61)
    # ------------------------------------------------------------------

    async def build_planning_context(
        self,
        *,
        goal: str,
        workspace_id: str,
        agents: Optional[list] = None,
        include_roster: bool = True,
        max_tokens: Optional[int] = None,
        team: Optional[str] = None,
    ) -> PlanningContextPack:
        """Assemble the ONE token-budgeted planning context pack (Q61).

        Every planner on the platform — MissionPlanner, board ``plan_task``,
        AutoBrain — consumes THIS pack; none assembles planning context on its
        own. Sections come from ``MODE_CONFIGS[ContextMode.PLANNING]``:
        RAG-on-goal (PRD-157 choke point), mission summaries + task failures
        (PRD-159 recall), KG subgraph (PRD-165 graph service), and roster +
        agent performance. The cap reuses the PRD-157 token budgeter.

        ``include_roster=False`` is for callers whose prompt already presents
        a roster surface (MissionPlanner) — same assembler, one section fewer.
        Never raises: failures degrade to an empty pack.
        """
        start = time.perf_counter()
        budget_tokens = max_tokens or DEFAULT_BUDGETS[
            ContextMode.PLANNING
        ].available_for_sections

        try:
            config = MODE_CONFIGS[ContextMode.PLANNING]

            # F155: planning a widget-born mission reads what the widget key
            # may: its team lock wins, and no workspace history is recalled.
            from core.team_access import retrieval_team

            kwargs: dict[str, Any] = {"team": retrieval_team(team)}
            if include_roster:
                roster = agents if agents is not None else self._fetch_roster(workspace_id)
                if roster is not None:
                    kwargs["roster_agents"] = roster
                    kwargs["agent_performance"] = self._fetch_agent_performance(roster)

            ctx = SectionContext(
                agent=None,
                workspace_id=str(workspace_id),
                db_session=self._db_session,
                messages=None,
                task_description=goal,
                widget_mode=widget_turn(),
                kwargs=kwargs,
            )

            sections = self._instantiate_sections(config)
            rendered = await self._render_sections(sections, ctx)

            # PRD-157 budgeter caps the pack (whole-section selection + hard
            # cap), leaving headroom for the standing header + joins. Counting
            # goes through core.context_guard.count_tokens — the same single
            # definition of "how big is this" the budgeter uses.
            from core.context_guard import count_tokens

            header_tokens = count_tokens(PACK_HEADER)
            section_budget = max(
                0, budget_tokens - header_tokens - (len(rendered) + 1)
            )
            included, trimmed = apply_pack_budget(rendered, section_budget)

            section_map = {s.name: s.content for s in included if s.content}
            if not section_map:
                return PlanningContextPack(token_budget=budget_tokens)

            content = "\n\n".join([PACK_HEADER, *section_map.values()])
            # Belt-and-braces: the budget is a hard guarantee (AC3) — joins
            # and tokenizer boundary wobble must never push the pack over.
            if count_tokens(content) > budget_tokens:
                content = trim_to_tokens(content, budget_tokens)
            token_estimate = count_tokens(content)

            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.info(
                "[ContextService] planning pack ws=%s sections=%s trimmed=%s "
                "tokens=%d/%d prep_time=%.1fms",
                workspace_id,
                list(section_map.keys()),
                trimmed,
                token_estimate,
                budget_tokens,
                elapsed_ms,
            )

            # PRD-201 S1: same assembly-trace shape as build_context, so an
            # approver can later judge a plan against the pack the planner saw
            # (PRD-163 card). Guarded inside fire_assembly_trace — never fails.
            _trimmed_planning = set(trimmed)
            fire_assembly_trace(
                trace={
                    "mode": ContextMode.PLANNING.value,
                    "model": None,
                    "budget_total": budget_tokens,
                    "token_estimate": token_estimate,
                    "token_budget": budget_tokens,
                    "prep_ms": round(elapsed_ms, 1),
                    "sections": [
                        {
                            "name": s.name,
                            "priority": s.priority,
                            "token_estimate": s.token_estimate,
                            "rendered_nonempty": bool(s.content),
                            "trimmed": s.name in _trimmed_planning,
                        }
                        for s in rendered
                    ],
                    "sections_included": list(section_map.keys()),
                    "sections_trimmed": trimmed,
                    "injected_memory_ids": [],
                },
                workspace_id=workspace_id,
                metadata={"planning_pack": True},
            )

            return PlanningContextPack(
                content=content,
                sections=section_map,
                token_estimate=token_estimate,
                token_budget=budget_tokens,
                sections_included=list(section_map.keys()),
                sections_trimmed=trimmed,
            )
        except Exception:
            logger.exception(
                "[ContextService] build_planning_context failed — returning empty pack"
            )
            return PlanningContextPack(token_budget=budget_tokens)

    def _fetch_roster(self, workspace_id: str) -> Optional[list]:
        """Active workspace agents for the pack's roster section.

        Returns None (roster unknown) when no DB session is available, so the
        roster section renders nothing rather than claiming "no agents".
        """
        if self._db_session is None:
            return None
        try:
            from core.models.core import Agent

            return (
                self._db_session.query(Agent)
                .filter(
                    Agent.workspace_id == workspace_id,
                    Agent.status == "active",
                )
                .all()
            )
        except Exception:
            logger.warning(
                "[ContextService] roster fetch failed for planning pack",
                exc_info=True,
            )
            return None

    def _fetch_agent_performance(self, roster: list) -> dict:
        """Recent verification performance per agent (agent_matcher history map).

        Reuses ``_build_history_map`` — the platform's one performance scorer —
        rather than a parallel computation. Empty on any failure.
        """
        if self._db_session is None or not roster:
            return {}
        try:
            from modules.coordination.agent_matcher import _build_history_map

            agent_ids = [
                getattr(a, "id", None) for a in roster
                if getattr(a, "id", None) is not None
            ]
            if not agent_ids:
                return {}
            return _build_history_map(self._db_session, agent_ids)
        except Exception:
            logger.warning(
                "[ContextService] agent performance fetch failed for planning pack",
                exc_info=True,
            )
            return {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _instantiate_sections(config: ModeConfig) -> list[Any]:
        """Create section instances from the mode's section name list."""
        sections = []
        for name in config.sections:
            cls = SECTION_REGISTRY.get(name)
            if cls is None:
                logger.warning(
                    "[ContextService] Section '%s' not found in SECTION_REGISTRY — skipping",
                    name,
                )
                continue
            sections.append(cls())
        return sections

    @staticmethod
    async def _render_sections(
        sections: list[Any],
        ctx: SectionContext,
    ) -> list[RenderedSection]:
        """Render all sections in parallel, catching per-section failures."""

        async def _safe_render(section: Any) -> RenderedSection:
            started = time.perf_counter()
            try:
                content = await section.render(ctx)
            except Exception:
                logger.exception(
                    "[ContextService] Section '%s' render() raised — skipping",
                    section.name,
                )
                content = ""
            render_ms = round((time.perf_counter() - started) * 1000, 1)
            return RenderedSection(
                name=section.name,
                priority=section.priority,
                content=content or "",
                token_estimate=count_tokens(content or ""),
                max_tokens=section.max_tokens,
                render_ms=render_ms,
            )

        results = await asyncio.gather(
            *(_safe_render(s) for s in sections),
            return_exceptions=False,
        )
        return list(results)

    async def _fitted_budget(
        self, mode: ContextMode, config: ModeConfig, ctx: SectionContext, model: Optional[str],
        section_count: int, tools: list[dict[str, Any]],
    ) -> TokenBudget:
        """The budget for this build, sized to the window of the call's own model (PRD-285 §5.4).

        The caller's ``llm_manager`` (a ``build_context`` keyword) names the provider, workspace,
        server and output budget. On a small window the tool definitions and the prompt's allowance
        are set aside too (§5.5 rule 3), less any a model on your own server cannot use (§5.7).
        """
        from core.llm.model_size import route_of  # the LLM stack loads on first use, not with this module
        from core.llm.request_fit import checks_the_fit

        route = route_of(ctx.kwargs.get("llm_manager"))
        budget = self._get_budget(mode, config, model, self._db_session, route=route)
        if not is_small_window(mode, config, budget) or not checks_the_fit(budget.total, route):
            return budget
        tool_tokens = await tool_tokens_sent(tools, self._db_session, route)
        set_aside = tool_tokens + prompt_allowance(section_count)
        return self._get_budget(mode, config, model, self._db_session, route=route, set_aside=set_aside)

    @staticmethod
    def _get_budget(
        mode: ContextMode,
        config: ModeConfig,
        model: Optional[str] = None,
        db_session: Any = None,
        *,
        route: Optional[CallRoute] = None,
        set_aside: int = 0,
    ) -> TokenBudget:
        """Resolve the token budget for this mode, sized to the model window.

        PRD-201 S3 — ``total`` comes from the actual model context window via
        ``core.context_guard.get_context_window`` instead of a hardcoded 128k, so
        a small-window model stops silently emitting an over-budget prompt (that
        later gets emergency-compacted) and a 200k/1M-window model stops leaving
        capacity unused. A mode-level ``max_tokens`` override still wins — it is
        a deliberate per-mode cap (the pack rides inside another prompt, the
        heartbeat tick is kept lean), not the model ceiling.

        The per-mode reservations (``reserved_for_response`` /
        ``reserved_for_messages``) were sized for a 128k window; when the
        resolved window is smaller they are scaled down proportionally so
        ``available_for_sections`` never goes negative on a small model. The
        priority-≤2-never-dropped invariant lives in ``TokenBudgetManager`` and
        is untouched.

        PRD-285: on your own server the window is its own server's row
        (``_route_window``). Behind the size rules' gate (``request_fit.checks_the_fit``)
        a small window reserves the call's own output budget and sets aside the margin
        and ``set_aside`` (``modules.context.window_fit``); any other small window is
        scaled as before (``scaled_budget``).
        """
        from core.llm.request_fit import checks_the_fit

        base = base_budget(mode)
        if config.max_tokens is not None:
            # A deliberate per-mode cap keeps its designed reservations (e.g. the
            # heartbeat tick's 8000/2048) — no scaling.
            return TokenBudget(total=config.max_tokens, reserved_for_response=base.reserved_for_response,
                               reserved_for_messages=base.reserved_for_messages)
        total = _route_window(model, db_session, route, base.total) or base.total
        if 0 < total < base.total and checks_the_fit(total, route):
            # Your own server's small window: the answer, the margin, the tools and the
            # prompt's allowance come off before the sections get their share.
            return small_window_budget(base, total, route.output_budget, set_aside)
        if 0 < total < base.total:
            return scaled_budget(base, total)
        return TokenBudget(total=total, reserved_for_response=base.reserved_for_response,
                           reserved_for_messages=base.reserved_for_messages)

    @staticmethod
    def _assemble_prompt(sections: list[RenderedSection]) -> tuple[str, Optional[str]]:
        """Concatenate rendered sections into the system prompt, cache-stable.

        PRD-201 S4 — the reordering is the design work: the static, high-value
        blocks (identity, skills, the run's task context) render FIRST, and the
        volatile blocks (the query-ranked action catalog, memory excerpts, KG
        snippet, datetime) render LAST. Section *content* is unchanged; only the order
        moves, so a change in a volatile block never alters the leading bytes
        that an Anthropic ``cache_control`` breakpoint would cache.

        Returns ``(system_prompt, cacheable_prefix)`` where ``cacheable_prefix``
        is the join of the stable blocks (``None`` when there are none). Every
        consumer reads ``system_prompt`` exactly as before; only the Anthropic
        client seam reads ``cacheable_prefix`` to place the breakpoint.
        """
        stable_blocks: list[str] = []
        volatile_blocks: list[str] = []
        for section in sections:
            if not section.content:
                continue
            if section.name in VOLATILE_SECTIONS:
                volatile_blocks.append(section.content)
            else:
                stable_blocks.append(section.content)

        cacheable_prefix = "\n\n".join(stable_blocks) if stable_blocks else None
        system_prompt = "\n\n".join(stable_blocks + volatile_blocks)
        return system_prompt, cacheable_prefix

    @staticmethod
    async def _load_tools(
        config: ModeConfig,
        ctx: SectionContext,
    ) -> tuple[list[dict[str, Any]], str]:
        """Load tools using the strategy declared by the mode config.

        PRD-229: after loading, execution-only tools (ask_orchestrator) are
        stripped from the surface unless the mode is a worker execution lane —
        see ``excluded_tool_names`` and ``_strip_actions_from_surface``.
        """
        strategy_str = config.tool_loading
        try:
            strategy = ToolLoadingStrategy(strategy_str)
        except ValueError:
            logger.warning(
                "[ContextService] Unknown tool_loading strategy '%s' — using NONE",
                strategy_str,
            )
            return [], "none"

        if strategy == ToolLoadingStrategy.NONE:
            return [], "none"

        tools_section = ToolsSection()
        agent_id = getattr(ctx.agent, "id", None) if ctx.agent else None

        tools, tool_choice = await tools_section.load_tools(
            agent_id=agent_id,
            workspace_id=ctx.workspace_id,
            strategy=strategy,
            db_session=ctx.db_session,
            intent_result=ctx.kwargs.get("intent_result"),
            tool_hints=ctx.tool_hints,
            query=ctx.kwargs.get("query"),
            conversation_context=ctx.messages,
            # Surface already assembled by the entrypoint (su + PRD-221
            # page-prior threaded in) — ToolsSection uses it instead of
            # rebuilding blind.
            prebuilt_tools=ctx.kwargs.get("prebuilt_tools"),
        )
        # PRD-229: mode-scoped admission — strip execution-only tools (e.g.
        # ask_orchestrator) from the callable surface outside the execution
        # lanes. This is the AUTHORITATIVE gate (what the LLM can select); the
        # action catalog mirrors it and the handler refuses without run context.
        excluded = excluded_tool_names(ctx.context_mode)
        if excluded:
            tools = strip_actions_from_surface(tools, excluded)
        return tools, tool_choice

    @staticmethod
    def _format_messages(
        config: ModeConfig,
        ctx: SectionContext,
        budget: TokenBudget,
        prompt_tokens: int,
        attachment_ids: list[str] | None = None,
    ) -> list[dict[str, str]]:
        """Format conversation messages with budget-aware trimming."""
        if not ctx.messages:
            return []

        # Only format messages if conversation is in the mode's sections
        if "conversation" not in config.sections:
            return []

        # Budget for messages = reserved_for_messages (or remaining budget)
        message_budget = budget.reserved_for_messages
        if message_budget <= 0:
            # No explicit reservation — use whatever is left
            message_budget = max(
                0, budget.available_for_sections - prompt_tokens
            )

        conversation = ConversationSection()
        return conversation.format_messages(
            messages=ctx.messages,
            budget_tokens=message_budget if message_budget > 0 else None,
            resolved_attachment_ids=attachment_ids,
        )
