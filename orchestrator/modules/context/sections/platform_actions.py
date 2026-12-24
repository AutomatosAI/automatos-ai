"""
PlatformActionsSection — Markdown catalog of available platform_execute actions.

Priority 5. Renders the action registry's summary so every code path
gets the same action catalog injected into the system prompt.

When ``config.SEMANTIC_TOOL_ROUTING`` is enabled and a ``query`` is supplied
through ``ctx.kwargs``, the section first asks ``ActionSemanticIndex`` to
rank actions by similarity and renders only the top-K (PRD-138 US-004). Any
failure in that path falls back to the full catalog so prompt assembly
never breaks because of the index.

A promoted action is called directly only while its own schema is attached
to the turn. While the tool block is kept the same from turn to turn that is
the pinned ones alone: every other promoted action is a name in the
``platform_execute`` enum, so it is described here, with its parameters,
among the actions called through ``platform_execute``.

Replaces inline injection in:
- smart_orchestrator.py
- agent_factory.py
- heartbeat_service.py
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any, Iterable, Optional, Set

from modules.context.sections.base import BaseSection, SectionContext

logger = logging.getLogger(__name__)


def with_socials_actions(query: str, ranked: list, hidden: Optional[Iterable[str]]) -> list:
    """F380: the ranked actions, and a social-post brief's Socials actions after them
    (``modules.tools.discovery.socials_prior``). Imported lazily, like the registry."""
    from modules.tools.discovery.socials_prior import with_socials_actions as _with

    return _with(query, ranked, hidden)


def _hidden_kwargs(hidden: Optional[Iterable[str]]) -> dict:
    """PRD-251B US-B106: the registry's / index's ``exclude_categories`` keyword, only while
    anything is hidden. Imported lazily, like the registry itself (the registrar cycle)."""
    from modules.tools.discovery.hidden_categories import exclude_kwargs

    return exclude_kwargs(hidden)


def _visible_chains(chains: list, registry: Any, hidden: Optional[Iterable[str]]) -> list:
    """PRD-251B US-B106: the chains with no action in a hidden category — a chain that
    steps through Socials is not one this workspace can run."""
    blocked = set(hidden or ())
    if not blocked:
        return chains

    def shown(name: str) -> bool:
        action = registry.get(name)
        return action is None or action.category not in blocked

    return [(primary, score, actions) for primary, score, actions in chains if all(shown(a) for a in actions)]


def _tool_block_is_stable() -> bool:
    """Whether the tools attached to a turn are the same whatever it asks: the pins alone."""
    from modules.tools.turn_narrowing import enum_is_cache_stable

    return enum_is_cache_stable()


def _attached_pins(registry: Any) -> Set[str]:
    """The promoted actions that carry their own schema on every turn."""
    from modules.tools.tool_router import _promotion_pins

    pins = _promotion_pins()
    return {action.name for action in registry.get_all() if action.promoted and action.name in pins}


def _called_directly(registry: Any) -> Set[str]:
    """The promoted actions a ranked or keyed turn calls by their own name: the pins while the
    tool block is stable; else any of them, for one that ranks in is then attached."""
    if _tool_block_is_stable():
        return _attached_pins(registry)
    return {action.name for action in registry.get_all() if action.promoted}


def _catalog(
    registry: Any, names: Optional[Iterable[str]], *, attached: Set[str],
    exclude_names: Optional[Iterable[str]], hidden: Optional[Iterable[str]],
) -> str:
    """The summary of ``names`` (every action when None), those in ``attached`` as tools called
    directly and the rest as actions of ``platform_execute``. PRD-143: never the su tier."""
    wanted = None if names is None else set(names)
    actions = [
        dataclasses.replace(action, promoted=action.name in attached)
        for action in registry.get_all() if wanted is None or action.name in wanted
    ]
    return registry._format_actions_summary(
        actions,
        exclude_admin=True,
        exclude_promoted=False,
        include_super_admin=False,
        exclude_names=list(exclude_names or ()),
        **_hidden_kwargs(hidden),
    )


def _a_keys_actions() -> Iterable[str]:
    """The actions the current key's turn may call: a server key's by its scopes (PRD-299), a
    widget's by its key's (F155)."""
    from core.security.surface import server_key_scopes, server_key_turn, widget_scopes

    if server_key_turn():
        from core.security.server_key_scopes import allowed_actions

        return allowed_actions(server_key_scopes())
    from core.security.widget_scopes import allowed_tools

    return allowed_tools(widget_scopes())


class PlatformActionsSection(BaseSection):
    """Markdown catalog of available platform_execute actions.

    Renders ``ActionRegistry``'s markdown summary, grouped by category.  If the registry is
    unavailable or raises, the section degrades to an empty string so the
    rest of the prompt is unaffected.
    """

    name: str = "platform_actions"
    priority: int = 5
    max_tokens: Optional[int] = None

    def __init__(self) -> None:
        super().__init__()
        from config import config
        self.max_tokens = config.PLATFORM_ACTIONS_MAX_TOKENS

    async def render(self, ctx: SectionContext) -> str:
        """Return the platform-action catalog for the system prompt.

        Decision tree:

        - SEMANTIC_TOOL_ROUTING flag off → full ``_build()`` dump
        - flag on but no/empty query → full ``_build()`` dump
        - flag on + TOOL_ROUTING_GRAPH on → try graph routing, fall back to embedding
        - flag on + query present → try ``_build_filtered(query)`` and
          fall back to full ``_build()`` if it returns ``None``
        """
        try:
            # PRD-229: mode-scoped admission — the action catalog mirrors the
            # callable-surface gate, so execution-only tools (ask_orchestrator)
            # are omitted from the prompt catalog outside the execution lanes.
            from modules.context.modes import excluded_tool_names
            exclude_names = list(excluded_tool_names(ctx.context_mode))

            # PRD-251B US-B106 (B3, off means invisible): the categories this workspace
            # is not shown — Socials while it is off for it — leave every catalog below.
            from modules.tools.discovery.hidden_categories import hidden_categories_for_workspace

            hidden = hidden_categories_for_workspace(ctx.workspace_id, ctx.db_session)

            from core.security.surface import keyed_turn

            if keyed_turn():
                return self._build_widget(exclude_names=exclude_names, hidden=hidden)

            query = ""
            if ctx.kwargs:
                raw = ctx.kwargs.get("query", "")
                if isinstance(raw, str):
                    query = raw.strip()

            if query and self._semantic_routing_enabled():
                routed = await self._routed(query, ctx, exclude_names, hidden)
                if routed:
                    return routed

            # PR-B (tool-surface review): when narrowing couldn't decide and
            # the operator chose closed-pins, render the tiny pins card
            # instead of the ~4k-token full catalog. Flag-off keeps the full
            # dump (operator explicitly chose the wide surface).
            if self._semantic_routing_enabled() and self._fallback_mode_closed():
                pins_text = self._build_pins_text(exclude_names=exclude_names, hidden=hidden)
                if pins_text:
                    return pins_text

            return self._build(exclude_names=exclude_names, hidden=hidden)
        except Exception:
            logger.exception(
                "PlatformActionsSection.render failed — skipping action catalog"
            )
            return ""

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _routed(
        self, query: str, ctx: SectionContext, exclude_names: list, hidden: Optional[Iterable[str]],
    ) -> Optional[str]:
        """The narrowed catalog for ``query``: the graph's chains first (flag-gated, additive
        over the embedding path; a failure falls through to it), then the embedding's
        top-K. None when neither decides."""
        if self._graph_routing_enabled():
            try:
                graph_result = await self._build_graph_filtered(query, ctx, exclude_names=exclude_names, hidden=hidden)
                if graph_result:
                    return graph_result
            except Exception as e:  # noqa: BLE001 — the embedding path answers instead
                logger.warning("Graph routing failed, falling back to embedding: %s", e)
        return await self._build_filtered(
            query, exclude_names=exclude_names, workspace_id=ctx.workspace_id, hidden=hidden
        )

    _PREAMBLE = (
        "## Platform Actions\n\n"
        "Use `platform_execute(action, params)` to call these actions.\n"
        "A tool that has its own function schema is called directly by name "
        "instead, never through `platform_execute`.\n"
        "If a call fails, check the error and retry with corrected parameters "
        "— do not guess or fabricate results.\n\n"
    )

    def _semantic_routing_enabled(self) -> bool:
        """Read the feature flag from the canonical config singleton."""
        from config import config

        return bool(getattr(config, "SEMANTIC_TOOL_ROUTING", False))

    def _top_k(self) -> int:
        """Return the configured top-K with a safe default."""
        from config import config

        try:
            return int(getattr(config, "SEMANTIC_TOOL_ROUTING_TOP_K", 15))
        except (TypeError, ValueError):
            return 15

    def _graph_routing_enabled(self) -> bool:
        """Read the graph routing feature flag from canonical config."""
        from config import config

        return bool(getattr(config, "TOOL_ROUTING_GRAPH", False))

    async def _build_graph_filtered(
        self, query: str, ctx: SectionContext, exclude_names: Optional[list] = None,
        hidden: Optional[Iterable[str]] = None,
    ) -> Optional[str]:
        """Render actions via graph-based chain ranking.

        Returns the filtered markdown string with chain hints on success,
        or ``None`` if the graph returns no results (caller falls back to
        embedding path). Never raises — exceptions propagate to the caller's
        try/except in ``render()``.
        """
        from modules.tools.discovery.graph_router import get_graph_router
        from modules.tools.discovery.action_registry import get_action_registry

        agent_id = ctx.kwargs.get("agent_id") if ctx.kwargs else None
        router = get_graph_router()
        top_k = self._top_k()
        registry = get_action_registry()
        direct = _called_directly(registry)
        # PRD-177 S5: per-tenant graph — scope reads to this workspace. The
        # learned edges are the tenant's own; never read another workspace's.
        chains = await router.rank_chains(
            query,
            workspace_id=ctx.workspace_id,
            agent_id=agent_id,
            top_k=top_k,
            exclude_promoted=not _tool_block_is_stable(),
        )

        if not chains:
            return None
        chains = _visible_chains(chains, registry, hidden)
        if not chains:
            return None

        # Collect unique action names from all chains (preserving rank order)
        action_names = with_socials_actions(query, list(dict.fromkeys(  # F380: a post's actions, always
            name for _, _, chain in chains for name in chain
        )), hidden)

        # Build chain hints for multi-action sequences
        hints = self._build_chain_hints(chains)

        catalog = _catalog(registry, action_names, attached=direct,
                           exclude_names=[*(exclude_names or ()), *sorted(direct)], hidden=hidden)

        if not catalog:
            return None

        parts = []
        if hints:
            parts.append(hints)
        parts.append(self._PREAMBLE + catalog)
        content = "\n\n".join(parts)

        if self.max_tokens:
            content = self.truncate(content, self.max_tokens)
        return content

    def _build_chain_hints(
        self, chains: list
    ) -> str:
        """Render chain hint block for multi-action sequences.

        Only includes chains with length > 1. Returns empty string if all
        chains are single-action.
        """
        multi_chains = [
            (primary, score, actions)
            for primary, score, actions in chains
            if len(actions) > 1
        ]
        if not multi_chains:
            return ""

        lines = ["## Likely Platform Action Chains"]
        for _primary, _score, actions in multi_chains:
            sequence = " then ".join(f"`{a}`" for a in actions)
            lines.append(f"- call {sequence}")
        return "\n".join(lines)

    def _fallback_mode_closed(self) -> bool:
        """One source of truth: the router's fallback-mode reader."""
        try:
            from modules.tools.tool_router import _fallback_mode_closed
            return _fallback_mode_closed()
        except Exception:
            return False

    _WIDGET_PREAMBLE = (
        "## Platform Actions\n\n"
        "Use `platform_execute(action, params)` to call these actions; they are the "
        "only platform actions this chat may use.\n"
        "If a call fails, check the error and retry with corrected parameters "
        "— do not guess or fabricate results.\n\n"
    )

    def _build_widget(self, exclude_names: Optional[list] = None, hidden: Optional[Iterable[str]] = None) -> str:
        """F155, PRD-299: a key's turn's catalog — only the actions its key's scopes grant (a
        widget's, core.security.widget_scopes; a server key's, core.security.server_key_scopes),
        the same set the executor allows. A server key that is granted none is told of none."""
        from core.security.surface import server_key_turn
        from modules.tools.discovery.action_registry import get_action_registry

        granted = sorted(name for name in _a_keys_actions() if name.startswith("platform_"))
        if server_key_turn() and not granted:
            return ""
        registry = get_action_registry()
        catalog = _catalog(registry, granted, attached=_called_directly(registry),
                           exclude_names=exclude_names, hidden=hidden)
        return self._WIDGET_PREAMBLE + catalog if catalog else ""

    def _build_pins_text(self, exclude_names: Optional[list] = None, hidden: Optional[Iterable[str]] = None) -> str:
        """The closed-pins fallback card: pins + the discovery pointer.

        ~10 lines instead of the ~4k-token catalog. The model keeps a way
        into EVERYTHING via platform_find_tools, so shipping less text here
        loses no capability.
        """
        try:
            from modules.tools.discovery.action_registry import get_action_registry
            from modules.tools.tool_router import _fallback_pins

            pins = _fallback_pins()
            if not pins:
                return ""
            registry = get_action_registry()
            catalog = _catalog(registry, pins, attached=_called_directly(registry),
                               exclude_names=exclude_names, hidden=hidden)
            if not catalog:
                return ""
            return (
                self._PREAMBLE
                + catalog
                + "\n\nNeed another ACTION? Search the full catalog with "
                "`platform_find_tools(query=...)` — every platform action is "
                "reachable through it. For a QUESTION about the business, a "
                "document or how the product works, search the workspace's "
                "documents with `search_knowledge` first.\n"
            )
        except Exception:
            logger.warning(
                "PlatformActionsSection._build_pins_text failed", exc_info=True
            )
            return ""

    def _build(self, exclude_names: Optional[list] = None, hidden: Optional[Iterable[str]] = None) -> str:
        from modules.tools.discovery.action_registry import get_action_registry

        # PRD-232 US-014: this is the UNNARROWED catalog, paired with the unnarrowed
        # platform_execute enum (all eligible actions EXCEPT the first-class pins).
        # The config PINS attach as their own first-class OpenAI schemas (self-
        # documenting), so keep them OUT here. But every OTHER promoted action now
        # lives in the dispatcher enum — so it MUST be documented here, or the model
        # sees a bare enum name with no description/params (the "reachable like any
        # action" contract).
        registry = get_action_registry()
        pins = _attached_pins(registry)
        catalog = _catalog(registry, None, attached=pins,
                           exclude_names=[*(exclude_names or ()), *sorted(pins)], hidden=hidden)

        if not catalog:
            logger.warning(
                "PlatformActionsSection: ActionRegistry returned empty summary"
            )
            return ""

        content = self._PREAMBLE + catalog

        if self.max_tokens:
            content = self.truncate(content, self.max_tokens)

        return content

    async def _build_filtered(
        self, query: str, exclude_names: Optional[list] = None,
        workspace_id: Optional[str] = None, hidden: Optional[Iterable[str]] = None,
    ) -> Optional[str]:
        """Render only the top-K actions ranked against ``query``.

        Returns the filtered markdown string on success, or ``None`` if any
        step fails so ``render()`` can fall back to the full catalog. Never
        raises.

        ``workspace_id`` scopes the shared per-turn rank_actions memo (PRD-232
        US-003) so this catalog render reuses the same cosine ranking the
        dispatcher narrowing already computed for the turn.
        """
        try:
            # Lazy imports avoid a circular dep with the action registrar.
            from modules.tools.discovery.action_registry import get_action_registry
            from modules.tools.discovery.action_semantic_index import (
                get_action_semantic_index,
            )

            index = get_action_semantic_index()
            registry = get_action_registry()
            direct = _called_directly(registry)
            stable = _tool_block_is_stable()
            top_k = self._top_k()
            # PRD-143: Auto context path — su tier pinned out explicitly. An attached pin
            # describes itself, so the places it takes in the ranking go to the next actions.
            ranked = await index.rank_actions(
                query,
                top_k=top_k + len(direct) if stable else top_k,
                exclude_admin=True,
                exclude_promoted=not stable,
                include_super_admin=False,
                workspace_id=workspace_id,
                **_hidden_kwargs(hidden),
            )
            if not ranked:
                logger.debug(
                    "PlatformActionsSection: semantic index returned no matches "
                    "for query — falling back to full catalog"
                )
                return None

            # F380: a brief for a social post always shows the actions that make one.
            top_names = with_socials_actions(
                query, [name for name, _score in ranked if name not in direct][:top_k], hidden)
            catalog = _catalog(registry, top_names, attached=direct,
                               exclude_names=[*(exclude_names or ()), *sorted(direct)], hidden=hidden)
            if not catalog:
                return None

            content = self._PREAMBLE + catalog
            if self.max_tokens:
                content = self.truncate(content, self.max_tokens)
            return content
        except Exception:
            logger.warning(
                "PlatformActionsSection._build_filtered failed — falling back to "
                "full catalog",
                exc_info=True,
            )
            return None
