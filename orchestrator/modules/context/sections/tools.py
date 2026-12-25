"""
ToolsSection — Unified tool loading with five strategies.

Priority 3. Does NOT contribute text to the system prompt (render() returns
empty string). Instead, provides ``load_tools()`` which the ContextService
calls to populate ``ContextResult.tools`` and ``ContextResult.tool_choice``.

Strategies:
    FULL           — All assigned tools (core + dispatcher + composio).
    FILTERED       — The tools every chat turn holds, and what SmartToolRouter adds for
                     this one; only the router's own choice on your own model server.
    DISPATCHER_ONLY — Only the platform_execute dispatcher schema.
    READ_ONLY      — The check-in lane (PRD-268): read platform actions plus
                     platform_suggest_next_step, each first-class.
    NONE           — Empty tool list, tool_choice="none".

Replaces:
- get_tools_for_agent() in tool_router.py
- smart_tool_router.route() in chatbot path
- inline to_dispatcher_schema() calls in heartbeat
- Tool assembly in agent_factory.py
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import Any, Optional

from modules.context.sections.base import BaseSection, SectionContext

logger = logging.getLogger(__name__)


class ToolLoadingStrategy(str, Enum):
    """How tools are assembled for a given context mode."""

    FULL = "full"
    FILTERED = "filtered"
    DISPATCHER_ONLY = "dispatcher_only"
    READ_ONLY = "read_only"
    NONE = "none"


# Names SmartToolRouter keeps on every turn, whatever it makes of the message.
_EVERY_TURN_PREFIXES = ("platform_", "telemetry_")


def _tool_name(tool: dict[str, Any]) -> str:
    return tool.get("function", {}).get("name", "")


def _tool_block_is_steady(own_server: bool) -> bool:
    """Whether the tools of a chat turn stay the same from turn to turn. They lead the request,
    so a tool more or less makes the provider read everything after them again, at full price.
    Not on your own model server: its window is small, and every tool is counted into it."""
    from modules.tools.turn_narrowing import enum_is_cache_stable

    return not own_server and enum_is_cache_stable()


def _steady_tools(
    all_tools: list[dict[str, Any]], router: Any, result: Any,
) -> tuple[list[dict[str, Any]], str]:
    """The tools the router never drops while it offers any, then those it chose for this turn
    alone. A tool outside that first group (the database ones, a command, a web request) is
    offered only when the router chooses it, and comes last, so it moves nothing before it."""
    every_turn = router.CORE_TOOLS | router._always_include_names()
    steady = [
        tool for tool in all_tools
        if _tool_name(tool) in every_turn or _tool_name(tool).startswith(_EVERY_TURN_PREFIXES)
    ]
    held = {_tool_name(tool) for tool in steady}
    tools = steady + [tool for tool in result.filtered_tools if _tool_name(tool) not in held]
    if not tools:
        return [], "none"
    return tools, "auto" if result.tool_choice == "none" else result.tool_choice


def _pinned_names(registry: Any) -> set[str]:
    """The promoted actions that carry their own schema with nothing ranked in."""
    from modules.tools.tool_router import _first_class_names

    return _first_class_names(None, {action.name for action in registry.get_all() if action.promoted})


class ToolsSection(BaseSection):
    """Unified tool loading across all context modes.

    Tools are NOT part of the system prompt text — they go into
    ``ContextResult.tools``.  The ``render()`` method returns an empty
    string; callers should invoke ``load_tools()`` separately.
    """

    name: str = "tools"
    priority: int = 3
    max_tokens: Optional[int] = None  # Not rendered into system prompt

    async def render(self, ctx: SectionContext) -> str:
        """Tools don't contribute to the system prompt text."""
        return ""

    # ------------------------------------------------------------------
    # Public API — called by ContextService, not by render()
    # ------------------------------------------------------------------

    async def load_tools(
        self,
        agent_id: Optional[int],
        workspace_id: str,
        strategy: ToolLoadingStrategy,
        db_session: Any = None,
        intent_result: Any = None,
        tool_hints: Optional[list[str]] = None,
        query: Optional[str] = None,
        conversation_context: Optional[list[dict]] = None,
        prebuilt_tools: Optional[list[dict[str, Any]]] = None,
        own_server: bool = False,
    ) -> tuple[list[dict[str, Any]], str]:
        """Load tool schemas and determine tool_choice.

        ``own_server``: the call goes to your own model server, whose window every
        tool takes room in; FILTERED then offers only what the router keeps.

        ``prebuilt_tools``: a surface the entrypoint already assembled via
        get_tools_for_agent_async — with ``is_super_admin`` and the PRD-221
        ``page_actions`` prior threaded in, which this section cannot resolve
        on its own. Non-empty → authoritative (no rebuild; the double build
        was both a ~seconds-per-turn cost and the reason page-prior/su never
        reached the LLM). Empty/None → build here as before (an empty list
        means the entrypoint's build failed — tool_router returns [] on
        error — so rebuilding is the resilient choice).

        Returns:
            (tool_schemas, tool_choice) — ready for ContextResult.
        """
        try:
            if strategy == ToolLoadingStrategy.NONE:
                return [], "none"

            if strategy == ToolLoadingStrategy.DISPATCHER_ONLY:
                return await self._load_dispatcher_only(query=query, workspace_id=workspace_id, db_session=db_session)

            if strategy == ToolLoadingStrategy.READ_ONLY:
                return self._load_read_only(workspace_id, db_session)

            if strategy == ToolLoadingStrategy.FULL:
                return await self._load_full(
                    agent_id,
                    workspace_id,
                    db_session,
                    query=query,
                    prebuilt_tools=prebuilt_tools,
                )

            if strategy == ToolLoadingStrategy.FILTERED:
                tools, tool_choice = await self._load_filtered(
                    agent_id,
                    workspace_id,
                    db_session,
                    intent_result=intent_result,
                    tool_hints=tool_hints,
                    query=query,
                    conversation_context=conversation_context,
                    prebuilt_tools=prebuilt_tools,
                    own_server=own_server,
                )
                # F302/F312 (night 9): whatever the router kept, Auto holds the
                # workspace's database and Knowledge Graph routes first-class.
                from modules.tools.data_routes import with_data_routes

                return await with_data_routes(tools, workspace_id, db_session), tool_choice

            logger.warning("Unknown ToolLoadingStrategy %r — returning empty tools", strategy)
            return [], "none"

        except Exception:
            logger.exception(
                "ToolsSection.load_tools failed (strategy=%s) — returning empty tools",
                strategy,
            )
            return [], "auto"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _load_dispatcher_only(
        self,
        query: Optional[str] = None,
        workspace_id: Optional[str] = None,
        db_session: Any = None,
    ) -> tuple[list[dict[str, Any]], str]:
        """Return only the platform_execute dispatcher schema.

        PRD-138 US-009: when a query is supplied AND SEMANTIC_TOOL_ROUTING
        is on, narrow the dispatcher's action.enum to top-K relevant
        actions. Falls back to the full enum on any error. Ranking is
        awaited on this loop — never bridged through a helper thread.
        """
        from modules.tools.discovery.action_registry import get_action_registry, hidden_scope
        from modules.tools.tool_router import (
            _apply_dispatcher_always_include,
            _narrow_dispatcher_actions_async,
        )

        from modules.tools.discovery.hidden_categories import exclude_kwargs, hidden_categories_for_workspace

        registry = get_action_registry()
        # PRD-251B US-B106 (B3): the categories this workspace is not shown (Socials
        # while it is off for it) leave the ranking and the enum alike.
        hidden = hidden_categories_for_workspace(workspace_id, db_session)
        # Shared narrowing contract (PR-B): ranking when possible, and the
        # configured fallback posture (open-full / closed-pins) when not —
        # this lane (heartbeat et al.) previously always failed open wide.
        allowed_names, _reason, from_pins = await _narrow_dispatcher_actions_async(
            query, is_admin=False, is_super_admin=False, workspace_id=workspace_id, **exclude_kwargs(hidden)
        )
        # P228-RVW-4: on a real heartbeat tick the enum is the ranked semantic
        # top-K (SEMANTIC_TOOL_ROUTING on), where platform_fleet_status has no
        # reserved slot — so the standing loop could silently lose its live
        # floor-state read. Union the always-include set onto any narrowed list
        # (open-full/None already exposes everything). Mirrors the page-prior
        # union; gated/unknown names can never be forced in.
        allowed_names = _apply_dispatcher_always_include(allowed_names)
        # The pinned promoted actions ride beside the dispatcher with their own schemas; every
        # other promoted action has no schema here, so it stays in the enum like any action.
        beside = _pinned_names(registry)
        if from_pins and allowed_names:
            beside = beside - set(allowed_names)
        schema = registry.to_dispatcher_schema(
            exclude_admin=True,
            exclude_promoted=False,
            allowed_names=allowed_names,
            exclude_names=beside,
            **exclude_kwargs(hidden),
        )
        from modules.tools.first_class_tools import with_first_class

        with hidden_scope(hidden):
            return with_first_class([schema], workspace_id, db_session), "auto"

    @staticmethod
    def _load_read_only(
        workspace_id: Optional[str],
        db_session: Any = None,
    ) -> tuple[list[dict[str, Any]], str]:
        """PRD-268 US-C02c (§6.2.3): the check-in lane's surface, from the registry alone.

        Each platform action labelled read, plus ``platform_suggest_next_step``, as a
        first-class tool (the rule is ``offered_in_a_check_in``). Never built through
        ``get_tools_for_agent``, which adds the agent's Composio, plugin and workspace
        tools, and never the ``platform_execute`` dispatcher. The categories the workspace
        is not shown stay out, as on every other surface. A registry that cannot be read
        loads no tools, and the model is told to call none.
        """
        from modules.tools.discovery.action_registry import get_action_registry
        from modules.tools.discovery.check_in_lane import offered_in_a_check_in
        from modules.tools.discovery.hidden_categories import hidden_categories_for_workspace, without_hidden

        try:
            hidden = hidden_categories_for_workspace(workspace_id, db_session)
            actions = without_hidden(get_action_registry().get_all(), hidden)
            tools = [action.to_openai_schema() for action in actions if offered_in_a_check_in(action)]
        except Exception:
            logger.exception("ToolsSection: the check-in tools could not be loaded (workspace=%s)", workspace_id)
            return [], "none"
        return tools, ("auto" if tools else "none")

    async def _load_full(
        self,
        agent_id: Optional[int],
        workspace_id: str,
        db_session: Any = None,
        query: Optional[str] = None,
        prebuilt_tools: Optional[list[dict[str, Any]]] = None,
    ) -> tuple[list[dict[str, Any]], str]:
        """Return all assigned tools (core + platform dispatcher + composio).

        PRD-138 US-009: thread the query down to get_tools_for_agent_async
        so the platform_execute dispatcher's action enum narrows when the
        flag is on. A non-empty ``prebuilt_tools`` surface (already built by
        the entrypoint, with su/page-prior context) is used as-is.
        """
        return prebuilt_tools or await self._agents_tools(agent_id, workspace_id, db_session, query), "auto"

    @staticmethod
    async def _agents_tools(
        agent_id: Optional[int], workspace_id: str, db_session: Any, query: Optional[str],
    ) -> list[dict[str, Any]]:
        """Every tool the agent holds, built here because the entrypoint brought no surface."""
        from modules.tools.tool_router import get_tools_for_agent_async

        return await get_tools_for_agent_async(
            agent_id=agent_id,
            db_session=db_session,
            workspace_id=workspace_id,
            query=query,
        )

    async def _load_filtered(
        self,
        agent_id: Optional[int],
        workspace_id: str,
        db_session: Any = None,
        intent_result: Any = None,
        tool_hints: Optional[list[str]] = None,
        query: Optional[str] = None,
        conversation_context: Optional[list[dict]] = None,
        prebuilt_tools: Optional[list[dict[str, Any]]] = None,
        own_server: bool = False,
    ) -> tuple[list[dict[str, Any]], str]:
        """The turn's tools and tool_choice: what SmartToolRouter keeps, on top of the
        tools every turn holds while the tool block is to stay the same (``_steady_tools``)."""
        # Step 1: the tool surface. A non-empty prebuilt surface from the
        # entrypoint is authoritative — it was built with is_super_admin and
        # the PRD-221 page-actions prior, which don't reach this section.
        # Otherwise load here (PRD-138 US-009: pass query so the
        # platform_execute dispatcher's enum narrows even before
        # SmartToolRouter sees the list — both filters compose).
        all_tools = prebuilt_tools or await self._agents_tools(agent_id, workspace_id, db_session, query)

        if not all_tools:
            return [], "none"

        # Step 2: Apply smart filtering if we have context for it
        if query or conversation_context or tool_hints:
            try:
                from consumers.chatbot.smart_tool_router import get_smart_tool_router

                router = get_smart_tool_router()
                result = await router.route(
                    query=query or "",
                    available_tools=all_tools,
                    conversation_context=conversation_context,
                    tool_hints=tool_hints,
                    agent_id=agent_id,
                    workspace_id=workspace_id,
                )

                if _tool_block_is_steady(own_server):
                    return _steady_tools(all_tools, router, result)

                if not result.should_include_tools:
                    # Even when SmartToolRouter says no tools, always
                    # include platform_* tools so the agent can answer
                    # self-awareness queries (PRD-64).
                    platform_tools = [
                        t for t in all_tools
                        if _tool_name(t).startswith(_EVERY_TURN_PREFIXES)
                    ]
                    if platform_tools:
                        return platform_tools, "auto"
                    return [], "none"

                return result.filtered_tools, result.tool_choice

            except Exception:
                logger.warning(
                    "SmartToolRouter.route() failed — falling back to full tool set",
                    exc_info=True,
                )

        # Fallback: return all tools unfiltered
        return all_tools, "auto"
