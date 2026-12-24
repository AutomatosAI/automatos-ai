"""
Tool Router — Shared Tool Execution Layer
==========================================

Generic tool execution functions used by ALL consumers (chatbot, recipe,
trigger, API).  Promoted from consumers/chatbot/tool_router.py so that
non-chatbot consumers can import without cross-consumer dependencies.

Handles:
- Getting tools from modules.tools.ToolRegistry
- Executing tools via modules.tools.UnifiedToolExecutor
- Formatting results for frontend and LLM
- Capability-based action filtering (PRD-37)
- Execution-time validation (defense in depth)
"""

import asyncio
import concurrent.futures
import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Coroutine, Dict, Iterable, List, Optional, Set, Tuple
from uuid import UUID, uuid4

# Import from submodules directly to avoid circular import
# (modules/tools/__init__.py imports from this file)
from modules.tools.registry import ToolCategory, get_tool_registry as registry_get_tool_registry
from modules.tools.execution import UnifiedToolExecutor
from modules.tools.execution.card_raised import holds_the_signal, signals_unless_it_asked, the_model_reads_the_card
from modules.tools.execution.held_context import holds_the_callers_context, the_callers_context
from modules.tools.discovery.owner_only import the_card_decides
from modules.tools.execution.owner_reasons import OWNER_REASON, intent_gate_error, intent_refused
from modules.tools.formatting.result_formatter import ToolResultFormatter
from modules.tools.discovery.signal_recorder import ToolSignal, get_tool_signal_recorder
from modules.tools.partner.offer import offers_partner_tools  # PRD-275
from modules.tools.telemetry.offer import offers_telemetry_tools  # PRD-311 Wave 3
from modules.tools.mcp_out.registry import offers_mcp_tools  # PRD-295 S2.1
from core.database.database import SessionLocal
from core.composio.client import composio_available, composio_unavailable_reason

# Capability-based filtering imports (PRD-37)
try:
    from modules.tools.services.action_capability_filter import (
        ActionCapabilityFilter,
        get_action_capability_filter,
        ActionFilterResult,
    )
    CAPABILITY_FILTER_AVAILABLE = True
except ImportError:
    CAPABILITY_FILTER_AVAILABLE = False

logger = logging.getLogger(__name__)

# =============================================================================
# INTERNAL HELPERS
# =============================================================================


def _get_executor_for_request(db_session):
    """
    Create a new UnifiedToolExecutor per request using the shared registry.
    Avoids mutating a global executor's db_session (race conditions).
    Registry remains singleton; executors are per-request.
    """
    registry = registry_get_tool_registry()
    return UnifiedToolExecutor(db_session, registry=registry)


def _new_trace_id() -> str:
    return uuid4().hex[:12]


def _summarize_args(args: Any) -> str:
    if isinstance(args, dict):
        keys = list(args.keys())
        return f"dict keys={keys[:12]}{'...' if len(keys) > 12 else ''}"
    if isinstance(args, list):
        return f"list len={len(args)}"
    return f"{type(args).__name__}"


# A deliberate STOP, not a fault: its copy is in ``message``, never "Unknown error".
STOP_MARKERS: Tuple[str, ...] = (
    "requires_confirmation",   # PRD-143 S15 — a confirmation ask
    "onboarding_restricted",   # PRD-230 D6 — one package during onboarding
    "over_quota",              # PRD-230 D9 — the honest plan conversation
)


def select_failure_message(result: Dict[str, Any]) -> str:
    """The message a failed tool result should show the LLM.

    ``error`` wins when present. Otherwise, for a deliberate STOP, the handler's
    ``message`` is surfaced — gated on an explicit marker so no arbitrary
    handler text can leak. Everything else stays "Unknown error".

    Live-test 2026-08-29: D6's one-package copy and D9's over-quota plan
    conversation both live in ``message``, so Auto was handed the literal string
    "Unknown error" and INVENTED a cause for the user ("I need the Shopify
    connection active first"). D9's contract is explicitly "never a silent
    block" — dropping the message made it precisely that.
    """
    if not isinstance(result, dict):
        return "Unknown error"
    error = result.get("error")
    if error:
        return str(error)
    if any(result.get(marker) for marker in STOP_MARKERS):
        message = result.get("message")
        if message:
            return str(message)
    return "Unknown error"


def _is_fatal_dependency_error(error: Optional[str]) -> bool:
    if not error:
        return False
    lowered = error.lower()
    return "composio openai sdk not available" in lowered or "composio-openai" in lowered


# =============================================================================
# PRD-233 S2: Composio degrade seam — honest without a key
# =============================================================================
#
# One predicate (core.composio.client.composio_available), one discovery
# exclusion point (_offerable_candidates, called from _get_tools_for_agent_core
# before any access check) and one refusal shape (_integrations_unavailable_result,
# returned by the execution entries below before any session/executor work).
# With a key configured every helper here is a pass-through — SaaS unchanged.
# This is deliberately NOT fail-open: an unavailable integration is refused
# with an explicit error, never re-routed to another tool.

INTEGRATIONS_UNAVAILABLE = "integrations_unavailable"
_composio_exclusion_logged = False


def _is_composio_tool_name(tool_name: Optional[str]) -> bool:
    name = tool_name or ""
    return name == "composio_execute" or name.startswith("composio_")


def _is_composio_tool(tool: Any) -> bool:
    if _is_composio_tool_name(getattr(tool, "name", None)):
        return True
    meta = getattr(tool, "metadata", None)
    return isinstance(meta, dict) and meta.get("integration_type") == "composio"


# F070: per-source NL2SQL tools registered by DatabaseToolIntegration. They sit
# in the process-global ToolRegistry with no workspace, so a source connected in
# one workspace put `query_<its name>_database` into EVERY workspace's Auto — the
# other tenant's source name included — and the unified executor has no route to
# them, so every call is "Unknown tool: …". Night 3: Auto reached for one and
# then asked the owner which table held the data. Never offered-then-erroring,
# the same rule as a Composio tool without Composio. The generic, workspace-
# scoped `query_database` / `smart_query_database` are NOT this class.
_UNROUTABLE_EXECUTOR_CLASSES = frozenset({"DatabaseToolIntegration"})


def _is_unroutable(tool: Any) -> bool:
    return getattr(tool, "executor_class", None) in _UNROUTABLE_EXECUTOR_CLASSES


def _offerable_candidates(candidates: List[Any], trace_id: str) -> List[Any]:
    """The candidates that can actually run: never a tool the executor has no
    route to (F070), and no Composio tool when Composio is unavailable. Returns
    the SAME list object when nothing is dropped."""
    global _composio_exclusion_logged
    if any(_is_unroutable(t) for t in candidates):
        unroutable = [t.name for t in candidates if _is_unroutable(t)]
        candidates = [t for t in candidates if not _is_unroutable(t)]
        logger.debug(
            f"[tool-trace {trace_id}] {len(unroutable)} unroutable tool(s) not offered: {unroutable[:6]}"
        )
    if composio_available():
        return candidates
    kept = [t for t in candidates if not _is_composio_tool(t)]
    dropped = len(candidates) - len(kept)
    if dropped:
        message = (
            f"[tool-trace {trace_id}] {dropped} Composio tool(s) not offered — "
            f"integrations unavailable: {composio_unavailable_reason()}"
        )
        if _composio_exclusion_logged:
            logger.debug(message)
        else:
            logger.info(message)
            _composio_exclusion_logged = True
    return kept


def _integrations_unavailable_result(tool_name: str, trace: str) -> Dict[str, Any]:
    """The explicit refusal for a direct Composio call without Composio."""
    reason = composio_unavailable_reason()
    logger.warning(f"[tool-trace {trace}] {tool_name} refused — integrations unavailable: {reason}")
    return {
        "success": False,
        "error": (
            f"Integrations are disabled on this server ({reason}). "
            "Configure COMPOSIO_API_KEY and restart the backend — the catalogue "
            "syncs automatically on boot."
        ),
        "error_type": INTEGRATIONS_UNAVAILABLE,
        "error_code": INTEGRATIONS_UNAVAILABLE,
        "tool": tool_name,
        "data": None,
    }


# =============================================================================
# PRD-138 US-009: Semantic narrowing of platform_execute action enum
# =============================================================================


def _semantic_routing_enabled() -> bool:
    """Read the SEMANTIC_TOOL_ROUTING flag from the canonical config singleton."""
    try:
        from config import config
        return bool(getattr(config, "SEMANTIC_TOOL_ROUTING", False))
    except Exception:
        return False


def _semantic_routing_top_k() -> int:
    """Configured top_k with safe default (matches PlatformActionsSection)."""
    try:
        from config import config
        return int(getattr(config, "SEMANTIC_TOOL_ROUTING_TOP_K", 15))
    except (ImportError, TypeError, ValueError):
        return 15


def _run_coroutine_blocking(coro: Coroutine) -> Any:
    """Run an async coroutine from a sync caller, even when an event loop is
    already running on this thread.

    get_tools_for_agent is sync (called both at module-load and from inside
    async chatbot/agent paths), but ActionSemanticIndex.rank_actions is
    async because the embedding manager is. When we're inside a running
    loop we can't ``asyncio.run`` directly, so we ship the coroutine to a
    helper thread that owns its own loop. Coroutines aren't bound to a
    specific loop until they're awaited, so this transfer is safe.
    """
    try:
        asyncio.get_running_loop()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    except RuntimeError:
        return asyncio.run(coro)


async def _rank_actions_for_dispatcher_async(
    query: str,
    top_k: int,
    exclude_admin: bool,
    exclude_promoted: bool,
    include_super_admin: bool = False,
    workspace_id: Optional[str] = None,
    exclude_categories: Optional[Iterable[str]] = None,
) -> Optional[List[str]]:
    """Return the top-K action names for ``query`` from ActionSemanticIndex,
    or None on any failure (caller falls back to the full enum).

    Async-native: awaits rank_actions on the CALLER'S loop — no thread
    bridge, so a slow embedding upstream can neither freeze the event loop
    nor strand httpx clients on ephemeral loops. rank_actions itself bounds
    the live query embed (SEMANTIC_TOOL_ROUTING_EMBED_TIMEOUT_S) and returns
    [] on timeout, which lands in the full-enum fallback here.

    PRD-143: include_super_admin defaults False (fail-closed) — su actions
    are never ranked for an operator caller.

    Empty results also return None — the dispatcher's allowed_names=[] path
    falls back to the full enum, but routing through None is cleaner here:
    we never want a callable schema with zero actions, so we let the
    no-narrowing branch handle it instead of the empty-list defensive
    fallback in to_dispatcher_schema.
    """
    try:
        from modules.tools.discovery.action_semantic_index import (
            get_action_semantic_index,
        )
        from modules.tools.discovery.hidden_categories import exclude_kwargs

        index = get_action_semantic_index()
        # PRD-251B US-B106: a hidden category (Socials while it is off for the
        # workspace) is out of the ranking and of the lexical shortlist alike.
        ranked = await index.rank_actions(
            query,
            top_k=top_k,
            exclude_admin=exclude_admin,
            exclude_promoted=exclude_promoted,
            include_super_admin=include_super_admin,
            workspace_id=workspace_id,
            **exclude_kwargs(exclude_categories),
        )
        if ranked:
            return [name for name, _score in ranked]
        # PRD-238 S11: the embed timed out or matched nothing above the floor.
        # A lexical shortlist keeps the enum small; only when even that is
        # empty does the caller fall back to the full enum.
        return _lexical_shortlist(
            index, query, top_k, exclude_admin, exclude_promoted, include_super_admin, exclude_categories
        )
    except Exception as exc:
        logger.warning(
            "_rank_actions_for_dispatcher failed (query=%r): %s — "
            "trying the lexical shortlist",
            (query or "")[:80],
            exc,
        )
        try:
            from modules.tools.discovery.action_semantic_index import get_action_semantic_index

            return _lexical_shortlist(
                get_action_semantic_index(), query, top_k, exclude_admin, exclude_promoted, include_super_admin,
                exclude_categories,
            )
        except Exception:  # noqa: BLE001 — full-enum fallback stays the last resort
            return None


def _lexical_shortlist(
    index: Any,
    query: str,
    top_k: int,
    exclude_admin: bool,
    exclude_promoted: bool,
    include_super_admin: bool,
    exclude_categories: Optional[Iterable[str]] = None,
) -> Optional[List[str]]:
    """PRD-238 S11: names from the index's lexical ranking, or None when empty.

    Only a real, non-empty list of action names counts — an index without a
    lexical ranking (or one answering anything else) leaves the caller on its
    full-enum fallback exactly as before.
    """
    from modules.tools.discovery.hidden_categories import exclude_kwargs

    ranker = getattr(index, "lexical_rank", None)
    if not callable(ranker):
        return None
    names = ranker(
        query,
        top_k=top_k,
        exclude_admin=exclude_admin,
        exclude_promoted=exclude_promoted,
        include_super_admin=include_super_admin,
        **exclude_kwargs(exclude_categories),
    )
    if not isinstance(names, (list, tuple)):
        return None
    kept = [n for n in names if isinstance(n, str) and n]
    if not kept:
        return None
    logger.info(
        "[tool-router] semantic narrowing unavailable — lexical shortlist narrowed to %d action(s)",
        len(kept),
    )
    return kept


def _rank_actions_for_dispatcher(
    query: str,
    top_k: int,
    exclude_admin: bool,
    exclude_promoted: bool,
    include_super_admin: bool = False,
    workspace_id: Optional[str] = None,
    exclude_categories: Optional[Iterable[str]] = None,
) -> Optional[List[str]]:
    """Sync compatibility entry — bridges to the async core.

    Only for genuinely-sync callers (module-load, scripts). Async code must
    await _rank_actions_for_dispatcher_async directly instead of paying the
    thread bridge.
    """
    try:
        return _run_coroutine_blocking(
            _rank_actions_for_dispatcher_async(
                query,
                top_k=top_k,
                exclude_admin=exclude_admin,
                exclude_promoted=exclude_promoted,
                include_super_admin=include_super_admin,
                workspace_id=workspace_id,
                exclude_categories=exclude_categories,
            )
        )
    except Exception as exc:
        logger.warning(
            "_rank_actions_for_dispatcher failed (query=%r): %s — "
            "falling back to full enum",
            (query or "")[:80],
            exc,
        )
        return None


def _narrow_dispatcher_actions_async_inputs(
    query: Optional[str],
) -> Optional[str]:
    """Shared gate for the narrowing paths: a reason string when narrowing
    must be skipped, None when ranking should run."""
    if not _semantic_routing_enabled():
        return "flag SEMANTIC_TOOL_ROUTING=False"
    if not query:
        return "no query supplied"
    return None


def _fallback_pins() -> List[str]:
    """The configured pin set for closed-pins fallback (CSV, whitespace-safe)."""
    try:
        from config import config
        raw = str(getattr(config, "TOOL_FALLBACK_PINS", "") or "")
    except Exception:
        raw = ""
    return [p.strip() for p in raw.split(",") if p.strip()]


def _promotion_pins() -> Set[str]:
    """PRD-232 US-014 (§6.2): the config pin set that ALWAYS attaches first-class
    (CSV, whitespace-safe). The list lives in config, never hardcoded here."""
    try:
        from config import config
        raw = str(getattr(config, "TOOL_ROUTING_PROMOTION_PINS", "") or "")
    except Exception:
        raw = ""
    return {p.strip() for p in raw.split(",") if p.strip()}


def _first_class_names(
    allowed_names: Optional[List[str]],
    promoted_names: Set[str],
) -> Set[str]:
    """PRD-232 US-014: the promoted actions that attach FIRST-CLASS this turn —
    the config pins PLUS whatever promoted actions ranked into the surface
    (``allowed_names``, which now includes promoted since narrowing ranks the full
    set). Intersected with ``promoted_names`` so a pin that is NOT a promoted action
    is never put in the dispatcher's ``exclude_names`` (which would strand it —
    excluded from the enum yet with no first-class schema).

    Every other promoted action stays reachable, but by which path depends on
    whether the enum is narrowed:
      * un-narrowed (``allowed_names is None`` — no query / fallback): the enum is
        the full eligible set (``exclude_promoted=False``), so a non-first-class
        promoted action IS a dispatcher enum member.
      * narrowed steady state (``allowed_names`` is the ranked top-K): a promoted
        action that ranked in becomes first-class (never a bare enum entry); one
        that did NOT rank in is neither first-class NOR an enum member this turn —
        it is reachable via ``platform_find_tools`` (a pinned discovery seam), the
        way the LLM pulls in any action the ranker did not surface."""
    pins = _promotion_pins() & promoted_names
    from modules.tools.turn_narrowing import enum_is_cache_stable

    if enum_is_cache_stable():
        # F025: which actions attach FIRST-CLASS changed with the query (30, 31,
        # then 33 tools across three turns), so the tool array's bytes moved even
        # with a stable enum — and the tool array is the head of the cached
        # prefix. In cache-stable mode only the pins attach, which is the same
        # set every turn. A promoted action that ranked in is not stranded: the
        # enum is the full eligible set in this mode, so it stays callable
        # through the dispatcher, and the late system line names it.
        return pins
    ranked_promoted = {n for n in (allowed_names or ()) if n in promoted_names}
    return pins | ranked_promoted


def _hidden_categories(workspace_id: Any, session_used: Any) -> Tuple[str, ...]:
    """PRD-251B US-B106 (B3, off means invisible): the categories this workspace is not
    shown — Socials while it is off for it — resolved once per tool load."""
    from modules.tools.discovery.hidden_categories import hidden_categories_for_workspace

    return hidden_categories_for_workspace(workspace_id, session_used)


def _hidden_scope(hidden: Tuple[str, ...]):
    """The registry's turn scope for the hidden categories (PRD-251B US-B106); none with a
    stand-in registry that has no scope."""
    from contextlib import nullcontext

    try:
        from modules.tools.discovery.action_registry import hidden_scope
    except ImportError:
        return nullcontext()
    return hidden_scope(hidden)


def _exclude_kwargs(hidden: Tuple[str, ...]) -> Dict[str, Tuple[str, ...]]:
    """The registry's / index's ``exclude_categories`` keyword, only while anything is hidden."""
    from modules.tools.discovery.hidden_categories import exclude_kwargs

    return exclude_kwargs(hidden)


def _fallback_mode_closed() -> bool:
    """True when TOOL_FALLBACK_MODE=closed-pins (PR-B; default open-full)."""
    try:
        from config import config
        return str(getattr(config, "TOOL_FALLBACK_MODE", "open-full")).strip().lower() == "closed-pins"
    except Exception:
        return False


def _fallback_narrowing(reason: str) -> Tuple[Optional[List[str]], Optional[str], bool]:
    """What ships when narrowing CAN'T decide (no query / rank fail / timeout).

    open-full (default): (None, reason, False) — today's fail-open full enum.
    closed-pins: the pin set, marked from_pins=True so the dispatcher build
    may admit promoted pins (platform_find_tools et al.) into the enum. A
    slow embed stops meaning maximum context.
    """
    if _fallback_mode_closed():
        pins = _fallback_pins()
        if pins:
            return pins, f"closed-pins ({reason})", True
    return None, reason, False


async def _narrow_dispatcher_actions_async(
    query: Optional[str],
    is_admin: bool,
    is_super_admin: bool,
    workspace_id: Optional[str] = None,
    exclude_categories: Optional[Iterable[str]] = None,
) -> Tuple[Optional[List[str]], Optional[str], bool]:
    """Resolve (allowed_names, narrow_reason, from_pins) for the dispatcher
    enum — async-native (awaits ranking on the caller's loop).

    from_pins marks a closed-pins fallback surface: the allow-list may then
    contain promoted names that to_dispatcher_schema should admit. A flag-off
    operator choice is always honored as open-full.

    ``workspace_id`` scopes the shared per-turn rank_actions memo (PRD-232
    US-003) so this narrowing and the prompt catalog reuse one cosine ranking.
    ``exclude_categories`` (PRD-251B US-B106) keeps a hidden category — Socials
    while it is off for the workspace — out of the allow-list.
    """
    skip_reason = _narrow_dispatcher_actions_async_inputs(query)
    if skip_reason is not None:
        if skip_reason.startswith("flag "):
            return None, skip_reason, False
        return _fallback_narrowing(skip_reason)
    allowed = await _rank_actions_for_dispatcher_async(
        query=query,
        top_k=_semantic_routing_top_k(),
        exclude_admin=not is_admin,
        # PRD-232 US-014: rank the FULL surface (promoted included) so a promoted
        # action that ranks in can attach first-class; the loader splits allowed
        # into first-class (pins + ranked promoted) vs the dispatcher enum.
        exclude_promoted=False,
        include_super_admin=is_super_admin,
        workspace_id=workspace_id,
        exclude_categories=exclude_categories,
    )
    if allowed is None:
        return _fallback_narrowing("rank_actions returned empty or raised")
    # PRD-248 S4: the decision engine may rerank the ranked allow-list — shadow
    # logs its cut beside this one and changes nothing; live replaces it above
    # the floor and falls open to it on any miss. Off is byte-identical.
    allowed = await _apply_decision_rerank(query, allowed, is_admin, is_super_admin, workspace_id, exclude_categories)
    return allowed, None, False


def _wide_ranker(
    index: Any,
    query: str,
    is_admin: bool,
    is_super_admin: bool,
    workspace_id: Optional[str],
    exclude_categories: Optional[Iterable[str]],
) -> Any:
    """PRD-248 S4: the wide ranking the decision engine judges. When the embedding times
    out or matches nothing, it judges the lexical shortlist the narrowing itself falls
    back to (a None score marks the source): the embedding-outage turn is where a judge
    helps most. A hidden category (PRD-251B US-B106) is in neither."""
    from modules.tools.discovery.hidden_categories import exclude_kwargs

    async def rank_wide(n: int):
        ranked = await index.rank_actions(
            query,
            top_k=n,
            exclude_admin=not is_admin,
            exclude_promoted=False,
            include_super_admin=is_super_admin,
            workspace_id=workspace_id,
            **exclude_kwargs(exclude_categories),
        )
        if ranked:
            return ranked
        names = _lexical_shortlist(index, query, n, not is_admin, False, is_super_admin, exclude_categories) or []
        return [(name, None) for name in names]

    return rank_wide


async def _apply_decision_rerank(
    query: Optional[str],
    allowed: Optional[List[str]],
    is_admin: bool,
    is_super_admin: bool,
    workspace_id: Optional[str],
    exclude_categories: Optional[Iterable[str]] = None,
) -> Optional[List[str]]:
    """PRD-248 S4: run ``decision_rerank.narrow_with_decisions`` over the
    production index, registry and engine. Lazy and fail-open — any error
    returns ``allowed`` unchanged, and a dial that reads as off costs one
    cached settings read."""
    try:
        from core.llm.decisions import MODE_OFF, get_decision_engine
        from modules.tools.discovery import decision_rerank, jev_union

        engine = get_decision_engine()
        dials = engine.dials()
        if jev_union.offered_mode(dials.tool_rerank_mode) == MODE_OFF or not query or not allowed:
            return allowed
        from modules.tools.discovery import get_action_registry
        from modules.tools.discovery.action_semantic_index import get_action_semantic_index

        index = get_action_semantic_index()
        registry = get_action_registry()
        rank_wide = _wide_ranker(index, query, is_admin, is_super_admin, workspace_id, exclude_categories)

        def describe(name: str) -> str:
            action = registry.get(name)
            return (getattr(action, "description", "") or "") if action is not None else ""

        return await decision_rerank.narrow_with_decisions(
            query=query,
            allowed=allowed,
            mode=jev_union.offered_mode(dials.tool_rerank_mode),  # P256-FIX-N14-8: the experiment's flag
            rank_wide=rank_wide,
            describe=describe,
            decide=engine.decide,
            record_shadow=engine.record_shadow,
            top_k=_semantic_routing_top_k(),
            candidates_n=dials.rerank_candidates,
            min_probability=dials.rerank_min_probability,
            min_keep=dials.rerank_min_keep,
            workspace_id=workspace_id,
        )
    except Exception as exc:  # noqa: BLE001 — the seam never narrows a turn by accident
        logger.debug("[tool-rerank] unavailable — embedding cut kept: %s", exc, exc_info=True)
        return allowed


def _page_action_passes_gate(
    name: str, is_admin: bool, is_super_admin: bool
) -> bool:
    """True iff a page-manifest action clears the SAME role gate as ranking.

    Uses the ActionDefinition metadata directly (admin_only / super_admin_only),
    so page-prior exposure can never surface a gated tool to an unauthorized
    principal (PRD-143 fail-closed). Unknown/unregistered names are dropped.
    """
    try:
        from modules.tools.discovery import get_action_registry
        action = get_action_registry().get(name)
    except Exception:
        return False
    if action is None:
        return False
    if getattr(action, "super_admin_only", False) and not is_super_admin:
        return False
    if getattr(action, "admin_only", False) and not is_admin:
        return False
    return True


def _apply_page_prior(
    narrowing: Tuple[Optional[List[str]], Optional[str], bool],
    page_actions: Optional[List[str]],
    is_admin: bool,
    is_super_admin: bool,
) -> Tuple[Optional[List[str]], Optional[str], bool]:
    """Union gate-cleared page actions into the narrowed enum (PRD-221 S4).

    - No page actions, or a full-enum narrowing (allowed is None → every action
      already exposed): returned unchanged.
    - Otherwise the gate-passing page actions are appended to the ranked
      allow-list (dedup, order-stable) and the result is capped at
      ``TOOL_ROUTING_ENUM_CAP`` to bound prompt cost. from_pins passes through.
    """
    allowed, reason, from_pins = narrowing
    if not page_actions or allowed is None:
        return narrowing
    cleared = [
        n for n in page_actions
        if _page_action_passes_gate(n, is_admin, is_super_admin)
    ]
    if not cleared:
        return narrowing
    merged = list(allowed)
    seen = set(merged)
    for name in cleared:
        if name not in seen:
            merged.append(name)
            seen.add(name)
    try:
        from config import config
        cap = int(getattr(config, "TOOL_ROUTING_ENUM_CAP", 40))
    except (ImportError, TypeError, ValueError):
        cap = 40
    if cap > 0 and len(merged) > cap:
        merged = merged[:cap]
    return merged, (reason or "page_prior"), from_pins


def _apply_named_prior(
    narrowing: Tuple[Optional[List[str]], Optional[str], bool],
    query: Optional[str],
    is_admin: bool,
    is_super_admin: bool,
    hidden: Tuple[str, ...] = (),
) -> Tuple[Optional[List[str]], Optional[str], bool]:
    """The actions the query names first in the narrowed enum (``modules/tools/named_actions.py``),
    gate-filtered as ranking is, and never one of the workspace's hidden categories (the query may
    be a person's own words): a Playbook step that says "call platform_X" is offered X. A full
    enum, or a query that names no action, is left as it is before anything else is read: a
    failure here empties the whole tool list (``get_tools_for_agent`` logs it and returns none)."""
    from modules.tools.named_actions import named_in, with_named_first

    if narrowing[0] is None or not named_in(query):
        return narrowing
    from config import config
    from modules.tools.discovery import get_action_registry

    def passes(name: str) -> bool:
        action = get_action_registry().get(name)
        shown = action is not None and getattr(action, "category", None) not in hidden
        return shown and _page_action_passes_gate(name, is_admin, is_super_admin)

    return with_named_first(narrowing, query, passes, int(config.TOOL_ROUTING_ENUM_CAP))


def _apply_onboarding_prior(
    narrowing: Tuple[Optional[List[str]], Optional[str], bool],
    session,
    workspace_id: Optional[Any],
    is_admin: bool,
    is_super_admin: bool,
) -> Tuple[Optional[List[str]], Optional[str], bool]:
    """Union the onboarding spine's actions into the narrowed enum while the
    workspace is mid-onboarding (PRD-222, live-test 2026-08-29).

    The OnboardingSection instructs Auto to call these actions by name, but the
    semantic ranking keys on the user's latest text — and onboarding turns are
    exactly the ones with no tool-shaped text ("Yes please."). Same fold, gate
    filter, and cap as the PRD-221 page prior. Fail-soft: any load error leaves
    the narrowing untouched.
    """
    allowed, _reason, _from_pins = narrowing
    if allowed is None or not workspace_id or session is None:
        return narrowing
    try:
        from core.models.workspaces import Workspace
        from services import onboarding_state

        ws = session.query(Workspace).filter(Workspace.id == workspace_id).first()
        if ws is None or not onboarding_state.is_onboarding_active(ws):
            return narrowing
        from modules.tools.discovery.actions_onboarding import ONBOARDING_PRIOR_ACTIONS

        merged = _apply_page_prior(
            narrowing, ONBOARDING_PRIOR_ACTIONS, is_admin, is_super_admin
        )
        pinned = [a for a in ONBOARDING_PRIOR_ACTIONS if a in (merged[0] or [])]
        logger.info(
            "[tool-router] onboarding prior applied — %d/%d spine actions in enum: %s",
            len(pinned), len(ONBOARDING_PRIOR_ACTIONS), pinned,
        )
        return merged[0], "onboarding_prior", merged[2]
    except Exception:
        # WARNING, not debug (2026-08-29): this handler was invisible in prod,
        # so a failing prior looked identical to a prior that correctly no-oped
        # — and onboarding losing its tools is exactly the symptom we then
        # cannot explain from logs. Fail-soft behaviour is unchanged.
        logger.warning(
            "[tool-router] onboarding prior FAILED — onboarding tools not pinned",
            exc_info=True,
        )
        return narrowing


def _dispatcher_always_include() -> List[str]:
    """Action names the dispatcher_only surface (the heartbeat orchestrator)
    must keep reachable regardless of the semantic top-K ranking (P228-RVW-4).

    CSV in config (``HEARTBEAT_DISPATCHER_ALWAYS_INCLUDE``), whitespace-safe —
    the same shape as ``_fallback_pins``. Empty/unset → no always-include.
    """
    try:
        from config import config
        raw = str(getattr(config, "HEARTBEAT_DISPATCHER_ALWAYS_INCLUDE", "") or "")
    except Exception:
        raw = ""
    return [p.strip() for p in raw.split(",") if p.strip()]


def _apply_dispatcher_always_include(
    allowed: Optional[List[str]],
) -> Optional[List[str]]:
    """Union the always-include set onto a NARROWED dispatcher allow-list so
    heartbeat-critical read tools survive the semantic top-K narrowing
    (P228-RVW-4 — the signal-tool-routing-drop class).

    - ``allowed is None`` (open-full / flag-off / fallback): returned unchanged —
      the full enum already exposes every action.
    - A narrowed list: each always-include name that is registered AND clears the
      non-admin role gate (``_page_action_passes_gate``, the same fail-closed
      check page-prior uses) is appended (dedup, order-stable). A gated or
      unknown name is never forced in. Reachability then no longer depends on an
      unasserted ranking result: the tool is in the enum every tick.
    """
    if allowed is None:
        return allowed
    pins = _dispatcher_always_include()
    if not pins:
        return allowed
    merged = list(allowed)
    seen = set(merged)
    for name in pins:
        if name in seen:
            continue
        # The dispatcher_only surface always resolves as non-admin
        # (_load_dispatcher_only passes is_admin=False), so gate on that — a
        # gated/unregistered name can never be forced into the enum.
        if not _page_action_passes_gate(name, is_admin=False, is_super_admin=False):
            continue
        merged.append(name)
        seen.add(name)
    return merged


def _narrow_dispatcher_actions_sync(
    query: Optional[str],
    is_admin: bool,
    is_super_admin: bool,
    workspace_id: Optional[str] = None,
    exclude_categories: Optional[Iterable[str]] = None,
) -> Tuple[Optional[List[str]], Optional[str], bool]:
    """Sync twin of _narrow_dispatcher_actions_async (thread bridge)."""
    skip_reason = _narrow_dispatcher_actions_async_inputs(query)
    if skip_reason is not None:
        if skip_reason.startswith("flag "):
            return None, skip_reason, False
        return _fallback_narrowing(skip_reason)
    allowed = _rank_actions_for_dispatcher(
        query=query,
        top_k=_semantic_routing_top_k(),
        exclude_admin=not is_admin,
        # PRD-232 US-014: rank the full surface (promoted included) — see the async twin.
        exclude_promoted=False,
        include_super_admin=is_super_admin,
        workspace_id=workspace_id,
        exclude_categories=exclude_categories,
    )
    if allowed is None:
        return _fallback_narrowing("rank_actions returned empty or raised")
    return allowed, None, False


def _resolve_relative_date_window_utc(intent: str) -> Optional[tuple[datetime.date, datetime.date]]:
    """
    Resolve common relative date phrases to an (after_date, before_date) window in UTC.

    NOTE: before_date is exclusive (like Gmail's `before:`).
    """
    t = (intent or "").lower()
    if not t:
        return None

    today = datetime.now(timezone.utc).date()
    start_of_week = today - timedelta(days=today.weekday())  # Monday start (UTC)
    tomorrow = today + timedelta(days=1)

    # Order matters: match more specific phrases first.
    if "this week" in t:
        return (start_of_week, tomorrow)
    if "last week" in t or "previous week" in t:
        return (start_of_week - timedelta(days=7), start_of_week)
    if "yesterday" in t:
        return (today - timedelta(days=1), today)
    if "today" in t:
        return (today, tomorrow)
    if "past 7 days" in t or "last 7 days" in t:
        return (today - timedelta(days=7), tomorrow)

    return None


_AFTER_BEFORE_DATE_RE = re.compile(r"\b(after|before):\d{4}[/-]\d{1,2}[/-]\d{1,2}\b", re.IGNORECASE)


def _rewrite_query_after_before(query: str, after_date: datetime.date, before_date: datetime.date) -> str:
    """
    Replace any existing after:/before: date filters in a query string and append the resolved window.
    Preserves other query terms.
    """
    q = (query or "").strip()
    q = _AFTER_BEFORE_DATE_RE.sub("", q)
    q = re.sub(r"\s+", " ", q).strip()
    window = f"after:{after_date:%Y/%m/%d} before:{before_date:%Y/%m/%d}"
    return f"{q} {window}".strip() if q else window


# =============================================================================
# PUBLIC: Get tools for an agent
# =============================================================================


def _resolve_workspace_id_from_agent(
    session_used,
    agent_id: Optional[int],
    workspace_id: Optional[Any],
    trace_id: str,
) -> Optional[Any]:
    """Resolve workspace_id from the agent row when not provided (needed for
    Composio gating and workspace-admin resolution)."""
    if agent_id is None or workspace_id is not None:
        return workspace_id
    try:
        from core.models import Agent as AgentModel
        agent_row = session_used.query(AgentModel).filter(AgentModel.id == agent_id).first()
        if agent_row and getattr(agent_row, "workspace_id", None):
            workspace_id = agent_row.workspace_id
            logger.info(f"[tool-trace {trace_id}] Resolved workspace_id from agent {agent_id} for tool list gating")
    except Exception as exc:
        logger.warning(f"[tool-trace {trace_id}] Failed to resolve workspace_id for agent {agent_id}: {exc}")
    return workspace_id


def _resolve_workspace_admin(
    session_used,
    workspace_id: Optional[Any],
    is_admin: bool,
    trace_id: str,
) -> bool:
    """PRD-122 fix: auto-resolve admin status from workspace owner role when
    no explicit is_admin was passed (heartbeat, agent factory paths).

    PRD-143: this fallback may flip is_admin ONLY — is_super_admin is never
    derived from workspace roles (su trap #2, PRD-143 §9)."""
    from core.security.surface import keyed_turn

    if keyed_turn():  # F155, PRD-299: a key's turn (a widget's, a server key's) is offered no admin tier
        return False
    if is_admin or not workspace_id or session_used is None:
        return is_admin
    try:
        from core.workspaces.models import WorkspaceMember
        has_admin = (
            session_used.query(WorkspaceMember)
            .filter(
                WorkspaceMember.workspace_id == workspace_id,
                WorkspaceMember.role.in_(("owner", "admin")),
                WorkspaceMember.is_active.is_(True),
            )
            .first()
        )
        if has_admin:
            logger.info(f"[tool-trace {trace_id}] Workspace {workspace_id} has admin/owner — including admin tools")
            return True
    except Exception as exc:
        logger.debug(f"[tool-trace {trace_id}] Could not resolve workspace admin status: {exc}")
    return is_admin


def _offers_built_in_module_tools(core):
    """PRD-297 US-201: lazy wrapper so importing modules.tools never creates a cycle with services.module_host."""
    import functools

    @functools.wraps(core)
    def wrapped(**kwargs):
        from services.module_host.built_in.tools import with_built_in_module_tools

        return with_built_in_module_tools(
            core(**kwargs), kwargs.get("session_used"), kwargs.get("agent_id"), kwargs.get("workspace_id"),
        )
    return wrapped


@_offers_built_in_module_tools  # PRD-297 US-201: built-in tools of modules the agent works with
@offers_telemetry_tools  # PRD-311 Wave 3: native read-only telemetry tools for authorized datasources
@offers_mcp_tools  # PRD-295 S2.1: dual-granted remote/in-VPC MCP-Out tools join the agent's tools
@offers_partner_tools  # PRD-275: the tools of the partner packs the agent lists join its tools
def _get_tools_for_agent_core(
    *,
    agent_id: Optional[int],
    session_used,
    workspace_id: Optional[Any],
    is_admin: bool,
    is_super_admin: bool,
    query: Optional[str],
    narrowing: Tuple[Optional[List[str]], Optional[str]],
    trace_id: str,
    start_time: float,
    driving_user_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Shared body for get_tools_for_agent / get_tools_for_agent_async.

    Callers resolve workspace_id / is_admin and compute ``narrowing`` =
    (allowed_names, narrow_reason) FIRST — sync callers via the thread
    bridge, async callers by awaiting on their own loop — so this body
    stays loop-free. The session is owned (and closed) by the caller.
    """
    try:
        registry = registry_get_tool_registry(db_session=session_used)
        all_candidates = registry.get_all_tools(active_only=True)
        # PRD-233 S2: without Composio its tools are not offered at all —
        # excluded here, ahead of access checks — never offered-then-erroring.
        all_candidates = _offerable_candidates(all_candidates, trace_id)
        filtered_tools = all_candidates
        denied: List[Dict[str, Any]] = []

        if agent_id is not None:
            filtered_tools = []
            for tool in all_candidates:
                allowed, reason = registry.validate_tool_access(
                    agent_id=agent_id,
                    tool_name=tool.name,
                    db=session_used,
                    workspace_id=workspace_id
                )
                if allowed:
                    filtered_tools.append(tool)
                else:
                    denied.append({"tool": tool.name, "reason": reason})

        # Convert to OpenAI function format
        openai_tools = []
        for tool in filtered_tools:
            schema = tool.to_openai_format()

            # Enrich composio_execute with available actions from cache
            if tool.name == "composio_execute" and agent_id is not None:
                try:
                    from core.models.composio_cache import AgentAppAssignment, ComposioActionCache

                    # Get assigned apps for this agent
                    assignments = (
                        session_used.query(AgentAppAssignment)
                        .filter(
                            AgentAppAssignment.agent_id == agent_id,
                            AgentAppAssignment.is_active == True,
                            AgentAppAssignment.app_type == "EXTERNAL"
                        )
                        .all()
                    )

                    app_names = [a.app_name for a in assignments if a.app_name]

                    # Workspace inheritance: only an agent with no assignments at
                    # all (F040 — one switched all off inherits nothing)
                    from core.composio.agent_apps import inherits_workspace_apps

                    if not app_names and workspace_id and inherits_workspace_apps(session_used, agent_id):
                        try:
                            from core.composio.entity_manager import EntityManager
                            manager = EntityManager(session_used)
                            entity = manager.get_entity_by_workspace(workspace_id)
                            if entity:
                                app_names = [
                                    (c.get("app_name") or "").upper()
                                    for c in manager.get_entity_connections(str(entity["id"]))
                                    if c.get("status") == "active"  # PRD-286 R7: connected only
                                ]
                                if app_names:
                                    logger.info(f"[tool-trace {trace_id}] Agent {agent_id} inheriting {len(app_names)} workspace apps")
                        except Exception:
                            logger.warning(f"[tool-trace {trace_id}] Workspace app inheritance lookup failed")

                    if app_names:
                        from core.composio.workspace_action_switches import (
                            disabled_actions_by_app,
                            is_action_disabled,
                        )

                        disabled_by_app = (
                            disabled_actions_by_app(session_used, workspace_id, app_names)
                            if workspace_id
                            else {}
                        )

                        # Get top actions for these apps from cache
                        actions = (
                            session_used.query(ComposioActionCache)
                            .filter(
                                ComposioActionCache.app_name.in_(app_names),
                            )
                            .order_by(ComposioActionCache.app_name, ComposioActionCache.display_name)
                            .limit(100)
                            .all()
                        )

                        if actions:
                            # Group by app, omitting workspace switched-off actions (PRD-318 US-101)
                            actions_by_app = {}
                            for action in actions:
                                app = action.app_name
                                app_upper = str(app or "").upper()
                                if is_action_disabled(disabled_by_app.get(app_upper, set()), app_upper, action.action_name):
                                    continue
                                if app not in actions_by_app:
                                    actions_by_app[app] = []

                                # Use display_name for readability, fallback to action_name
                                desc = action.description or ""
                                actions_by_app[app].append(f"  - {action.action_name}: {desc[:80]}")

                            if actions_by_app:
                                # Build enriched description
                                action_list = []
                                for app in sorted(actions_by_app.keys()):
                                    action_list.append(f"\n{app} actions:")
                                    action_list.extend(actions_by_app[app][:10])  # Max 10 per app

                                enriched_desc = (
                                    schema["description"] +
                                    "\n\nAvailable actions (use exact action_name):" +
                                    "\n".join(action_list)
                                )

                                schema["description"] = enriched_desc
                                logger.info(f"[tool-trace {trace_id}] Enriched composio_execute with {sum(len(v) for v in actions_by_app.values())} actions from {len(actions_by_app)} apps")

                except Exception as e:
                    logger.warning(f"[tool-trace {trace_id}] Failed to enrich composio_execute: {e}")

            openai_tools.append({
                "type": "function",
                "function": schema
            })

        # PRD-64: Single dispatcher for platform actions (reduces 58 schemas → 1)
        # PRD-138 US-009: Narrow the dispatcher's action.enum to the top-K
        # semantically relevant actions when a query is supplied AND
        # SEMANTIC_TOOL_ROUTING is on. Closes the steering-vs-enforcement gap
        # from Phase 1 (prompt-text-only filtering) — same fallback pattern as
        # PlatformActionsSection.
        action_registry = None
        # PRD-232 US-014: the promoted actions attaching FIRST-CLASS this turn
        # (pins + ranked promoted). Initialised before the try so the first-class
        # block below still has a safe value if the dispatcher build raised.
        first_class_names: Optional[Set[str]] = None
        try:
            from modules.tools.discovery import get_action_registry
            action_registry = get_action_registry()

            # Narrowing was resolved by the public entry (sync bridge or
            # native await) BEFORE this loop-free body ran.
            allowed_names, narrow_reason, from_pins = narrowing

            # PRD-232 US-014 (§6.2): promotion-as-prior. First-class = config pins
            # ∪ the promoted actions that ranked into the surface (allowed_names now
            # ranks the full set). Everything else promoted lives in the dispatcher
            # enum (exclude_promoted=False), reachable like any action — instead of
            # 47 promoted schemas attaching unconditionally every turn.
            all_actions = action_registry.get_all()
            promoted_names = {a.name for a in all_actions if a.promoted}
            first_class_names = _first_class_names(allowed_names, promoted_names)

            # Normally the first-class actions are dropped from the enum (no
            # duplication). EXCEPTION: the closed-pins fallback (from_pins) — its
            # curated pin list IS the intended minimal enum surface, and several
            # pins are promoted config pins; excluding them would collapse the
            # narrowed enum into the full-enum defensive fallback (the opposite of
            # the mode's intent). So in that fallback, keep the pins in the enum.
            enum_exclude_names = first_class_names
            if from_pins and allowed_names:
                enum_exclude_names = first_class_names - set(allowed_names)

            dispatcher_schema = action_registry.to_dispatcher_schema(
                exclude_admin=not is_admin,
                exclude_promoted=False,  # US-014: non-first-class promoted stay in the enum
                allowed_names=allowed_names,
                include_super_admin=is_super_admin,
                # closed-pins fallback pins include promoted names
                # (platform_find_tools et al.) — admit them into the enum.
                allow_promoted_in_allowlist=from_pins,
                # first-class actions are attached directly, not duplicated in the enum
                exclude_names=enum_exclude_names,
            )
            openai_tools.append(dispatcher_schema)
            dispatcher_count = len([a for a in all_actions if a.name not in first_class_names])

            if allowed_names is not None:
                enum_size = len(
                    dispatcher_schema["function"]["parameters"]
                    ["properties"]["action"].get("enum", [])
                )
                logger.info(
                    f"[tool-trace {trace_id}] dispatcher enum narrowed to "
                    f"{enum_size} actions via ActionSemanticIndex "
                    f"(query={(query or '')[:60]!r}, full={dispatcher_count})"
                )
            else:
                logger.info(
                    f"[tool-trace {trace_id}] dispatcher enum NOT narrowed: "
                    f"reason={narrow_reason}; full={dispatcher_count} actions"
                )

            # PRD-143 S14: persist the selection outcome instead of log-only —
            # counter + stash on the existing ToolSignalRecorder so the
            # platform_execute dispatch can attach hit/fallback telemetry.
            get_tool_signal_recorder().record_selection(
                workspace_id=workspace_id,
                agent_id=agent_id,
                narrowed=allowed_names is not None,
                reason=narrow_reason,
                allowed_names=allowed_names,
                # PRD-232 US-011b: the query lets the recorder persist the narrowed
                # surface as a __tool_shown__ row for the nightly shown-vs-used decay.
                query=query,
            )
        except Exception as e:
            logger.debug(f"[tool-trace {trace_id}] Platform actions unavailable: {e}")

        # PRD-122 + PRD-232 US-014: first-class schemas for the PINNED and RANKED
        # promoted actions only. They get their own OpenAI tool schemas instead of
        # going through the platform_execute dispatcher — the LLM can call them
        # directly. Every other promoted action stays reachable via the dispatcher
        # enum. The execution path at unified_executor.py routes platform_* calls
        # correctly regardless of how the schema was defined.
        try:
            if not action_registry:
                raise RuntimeError("action_registry not initialized")
            promoted_schemas = action_registry.to_first_class_schemas(
                exclude_admin=not is_admin,
                include_super_admin=is_super_admin,
                first_class_names=first_class_names,
            )
            openai_tools.extend(promoted_schemas)
            logger.info(f"[tool-trace {trace_id}] Added {len(promoted_schemas)} promoted action schemas")
        except Exception as e:
            logger.debug(f"[tool-trace {trace_id}] Promoted schemas unavailable: {e}")

        elapsed_ms = int((time.time() - start_time) * 1000)
        logger.info(
            f"[tool-trace {trace_id}] Loaded {len(openai_tools)} tools "
            f"(agent_id={agent_id}, denied={len(denied)}, "
            f"candidates={len(all_candidates)}, {elapsed_ms}ms)"
        )
        if denied:
            sample = denied[:10]
            logger.info(f"[tool-trace {trace_id}] Denied sample: {sample}")
        return openai_tools
    except Exception as e:
        logger.error(f"[tool-trace {trace_id}] Error loading tools from registry: {e}")
        return []


_GET_TOOLS_DOC = """
    Get tools from modules.tools.ToolRegistry in OpenAI function format.
    SINGLE SOURCE OF TRUTH — no duplicate definitions.

    Args:
        query: Optional natural-language query (typically the latest user
            turn). When provided AND SEMANTIC_TOOL_ROUTING is on, the
            platform_execute dispatcher's action.enum is narrowed via
            ActionSemanticIndex to the top-K most relevant actions —
            closes the prompt-vs-schema gap from PRD-138 Phase 1 (US-008).
            On any error, empty rank, or embed timeout
            (SEMANTIC_TOOL_ROUTING_EMBED_TIMEOUT_S), falls back to the
            full enum.
        is_super_admin: PRD-143 — True ONLY when the driving principal is
            literally system_role == 'super_admin'. Fail-closed default:
            super_admin_only actions are excluded from the dispatcher enum,
            first-class schemas, and semantic ranking. Unlike ``is_admin``,
            this is NEVER auto-resolved from workspace roles or autonomy.
    """


def get_tools_for_agent(
    agent_id: Optional[int] = None,
    db_session=None,
    workspace_id: Optional[Any] = None,
    is_admin: bool = False,
    query: Optional[str] = None,
    is_super_admin: bool = False,
    driving_user_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    session_used = db_session or SessionLocal()
    trace_id = _new_trace_id()
    start_time = time.time()
    try:
        workspace_id = _resolve_workspace_id_from_agent(session_used, agent_id, workspace_id, trace_id)
        is_admin = _resolve_workspace_admin(session_used, workspace_id, is_admin, trace_id)
        hidden = _hidden_categories(workspace_id, session_used)
        narrowing = _narrow_dispatcher_actions_sync(
            query, is_admin, is_super_admin,
            workspace_id=str(workspace_id) if workspace_id is not None else None,
            **_exclude_kwargs(hidden),
        )
        # PARITY WITH THE ASYNC TWIN (live-test 2026-08-29). The async entry
        # applies the page prior (PRD-221 S4) and the onboarding prior
        # (PRD-222/#647) after narrowing; this sync entry applied NEITHER, so
        # any caller routed here got an unpinned surface — onboarding's own
        # tools missing from the dispatcher enum while the section was still
        # telling Auto to call them by name. Two entry points into one
        # composition, only one hardened, is the same shape as the stripped
        # dispatcher (#654). Both priors are gate-filtered and capped inside,
        # and both no-op when their preconditions are absent.
        # (PRD-232 integration: narrowing stays workspace-keyed — US-003's single
        # ranking pass is scoped per tenant — and the #662 priors apply on top.)
        narrowing = _apply_page_prior(narrowing, None, is_admin, is_super_admin)
        narrowing = _apply_named_prior(narrowing, query, is_admin, is_super_admin, hidden)
        narrowing = _apply_onboarding_prior(
            narrowing, session_used, workspace_id, is_admin, is_super_admin
        )
        # PRD-251B US-B106: the registry leaves the hidden categories out of every listing.
        with _hidden_scope(hidden):
            return _get_tools_for_agent_core(
                agent_id=agent_id,
                session_used=session_used,
                workspace_id=workspace_id,
                is_admin=is_admin,
                is_super_admin=is_super_admin,
                query=query,
                narrowing=narrowing,
                trace_id=trace_id,
                start_time=start_time,
                driving_user_id=driving_user_id,
            )
    except Exception as e:
        logger.error(f"[tool-trace {trace_id}] Error loading tools from registry: {e}")
        return []
    finally:
        if db_session is None:
            session_used.close()


async def _maybe_log_shadow_surface(
    query: Optional[str],
    is_admin: bool,
    is_super_admin: bool,
    shipped_tools: List[Dict[str, Any]],
    trace_id: str,
    workspace_id: Optional[str] = None,
) -> None:
    """PR-C eval data (tool-surface review): log — never ship — what the
    relevance-gated surface WOULD have been for this turn.

    One line per turn: how many first-class promoted schemas would survive
    the hybrid cap vs the ~44 shipped today, and the floored enum size. The
    rank call shares the turn's deduped/cached query embed, so this costs a
    cosine pass, not a network call. Any failure is swallowed — shadow may
    never affect a live turn.
    """
    try:
        from config import config
        if not getattr(config, "TOOL_SURFACE_SHADOW", False) or not query:
            return
        from modules.tools.discovery import get_action_registry
        from modules.tools.discovery.action_semantic_index import (
            get_action_semantic_index,
        )

        ranked = await get_action_semantic_index().rank_actions(
            query=query,
            top_k=_semantic_routing_top_k(),
            exclude_admin=not is_admin,
            exclude_promoted=False,  # the would-be surface spans promoted too
            include_super_admin=is_super_admin,
            workspace_id=workspace_id,
        )
        registry = get_action_registry()
        cap = int(getattr(config, "TOOL_SURFACE_HYBRID_CAP", 6))
        would_first_class = [
            n for n, _ in ranked
            if getattr(registry.get(n), "promoted", False)
        ][: max(cap, 0)]
        logger.info(
            "[tool-shadow %s] shipped_tools=%d would_first_class=%d "
            "would_enum=%d names=%s",
            trace_id,
            len(shipped_tools),
            len(would_first_class),
            len(ranked),
            would_first_class,
        )
    except Exception:
        logger.debug("[tool-shadow %s] failed", trace_id, exc_info=True)


def _prepare_async_surface_inputs(
    session_used: Any,
    agent_id: Optional[int],
    workspace_id: Optional[Any],
    is_admin: bool,
    trace_id: str,
) -> Tuple[Optional[Any], bool, Any, Optional[str]]:
    ws = _resolve_workspace_id_from_agent(session_used, agent_id, workspace_id, trace_id)
    admin = _resolve_workspace_admin(session_used, ws, is_admin, trace_id)
    hidden = _hidden_categories(ws, session_used)
    from modules.tools.turn_narrowing import clear_narrowed_actions

    clear_narrowed_actions()
    return ws, admin, hidden, (str(ws) if ws is not None else None)


async def get_tools_for_agent_async(
    agent_id: Optional[int] = None,
    db_session=None,
    workspace_id: Optional[Any] = None,
    is_admin: bool = False,
    query: Optional[str] = None,
    is_super_admin: bool = False,
    page_actions: Optional[List[str]] = None,
    driving_user_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    session_used = db_session or SessionLocal()
    trace_id = _new_trace_id()
    start_time = time.time()
    try:
        workspace_id, is_admin, hidden, ws_key = _prepare_async_surface_inputs(
            session_used, agent_id, workspace_id, is_admin, trace_id
        )
        narrowing = await _narrow_dispatcher_actions_async(
            query, is_admin, is_super_admin, workspace_id=ws_key, **_exclude_kwargs(hidden)
        )
        narrowing = _apply_page_prior(narrowing, page_actions, is_admin, is_super_admin)
        narrowing = _apply_named_prior(narrowing, query, is_admin, is_super_admin, hidden)
        narrowing = _apply_onboarding_prior(
            narrowing, session_used, workspace_id, is_admin, is_super_admin
        )
        with _hidden_scope(hidden):
            tools = _get_tools_for_agent_core(
                agent_id=agent_id, session_used=session_used, workspace_id=workspace_id,
                is_admin=is_admin, is_super_admin=is_super_admin, query=query,
                narrowing=narrowing, trace_id=trace_id, start_time=start_time,
                driving_user_id=driving_user_id,
            )
        tools = _apply_tier_exposure(session_used, workspace_id, tools, trace_id)
        await _maybe_log_shadow_surface(
            query, is_admin, is_super_admin, tools, trace_id, workspace_id=ws_key
        )
        return tools
    except Exception as e:
        logger.error(f"[tool-trace {trace_id}] Error loading tools from registry: {e}")
        return []
    finally:
        if db_session is None:
            session_used.close()


def _apply_tier_exposure(
    session, workspace_id: Optional[Any], tools: List[Dict[str, Any]], trace_id: str
) -> List[Dict[str, Any]]:
    """Trim the assembled tool surface to the workspace tier's capability
    families (PRD-222 US-024). The single seam where per-turn platform tool
    schemas are gated by plan.

    FAIL-OPEN, enforced at every step: a missing workspace_id or an empty plan
    returns the surface unchanged here; a NON-EMPTY but unresolvable plan (a
    stale/renamed/stray value such as a legacy 'starter' row) is failed open by
    ``filter_tools_by_plan`` itself, which trims only KNOWN tiers — so a lookup
    fault can never HIDE a tool. Any exception below is likewise swallowed to the
    full surface. Only a CONFIRMED gated tier trims. This also keeps the
    mock-based unit suite (no real workspace row) on the full surface.
    """
    if not tools or workspace_id is None:
        return tools
    try:
        from core.models.workspaces import Workspace
        from services.plan_tiers import filter_tools_by_plan

        ws = session.query(Workspace).filter(Workspace.id == workspace_id).first()
        plan = getattr(ws, "plan", None)
        if not plan:
            return tools
        # A non-empty but unresolvable plan does NOT reach a trim: filter_tools_by_plan
        # returns the surface unchanged for any plan not in PLAN_TIERS (true fail-open).
        trimmed = filter_tools_by_plan(tools, plan)
        if len(trimmed) != len(tools):
            logger.info(
                f"[tool-trace {trace_id}] tier exposure: {len(tools)}→{len(trimmed)} "
                f"tool schemas for plan={plan} (families trimmed)"
            )
        return trimmed
    except Exception:
        logger.warning(
            f"[tool-trace {trace_id}] tier exposure filter failed — full surface kept",
            exc_info=True,
        )
        return tools


get_tools_for_agent.__doc__ = (
    _GET_TOOLS_DOC
    + """
    Sync entry — for genuinely-sync callers only (module-load, scripts).
    When invoked while an event loop is running, the semantic ranking pays
    a thread bridge. Async code must use get_tools_for_agent_async.
    """
)
get_tools_for_agent_async.__doc__ = (
    _GET_TOOLS_DOC
    + """
    Async-native entry — the hot chat/agent paths. The narrowing embed is
    awaited on the caller's loop (no thread bridge, no loop freeze) and is
    time-bounded so a degraded embedding upstream costs at most
    SEMANTIC_TOOL_ROUTING_EMBED_TIMEOUT_S before the full-enum fallback.
    """
)


# =============================================================================
# PUBLIC: Execute a tool
# =============================================================================


async def execute_tool(
    tool_name: str,
    tool_args: Dict[str, Any],
    agent_id: int = 1,
    workspace_id: Optional[UUID] = None,
    trace_id: Optional[str] = None,
    caller_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Execute a tool via modules.tools.UnifiedToolExecutor.
    SINGLE ENTRY POINT for all tool execution.

    Uses cached executor to avoid re-initializing tool registry on every call.
    """
    from core.database.database import SessionLocal

    trace = trace_id or _new_trace_id()
    # PRD-233 S2: a direct Composio call without Composio is refused here —
    # explicit error, no session, no executor, no re-route to another tool.
    if _is_composio_tool_name(tool_name) and not composio_available():
        return _integrations_unavailable_result(tool_name, trace)
    db_session = SessionLocal()
    try:
        if workspace_id is None and agent_id:
            try:
                from core.models import Agent as AgentModel
                agent_row = db_session.query(AgentModel).filter(AgentModel.id == agent_id).first()
                if agent_row and agent_row.workspace_id:
                    workspace_id = agent_row.workspace_id
                    logger.info(f"[tool-trace {trace}] Resolved workspace_id from agent {agent_id}")
                else:
                    logger.warning(f"[tool-trace {trace}] Agent workspace_id missing for agent={agent_id}")
            except Exception as exc:
                logger.warning(f"[tool-trace {trace}] Failed to resolve workspace_id: {exc}")

        executor = _get_executor_for_request(db_session)

        logger.info(
            f"[tool-trace {trace}] execute_tool start tool={tool_name} "
            f"agent={agent_id} workspace={workspace_id} args={_summarize_args(tool_args)}"
        )
        result = await executor.execute_tool(
            tool_name,
            tool_args,
            agent_id,
            workspace_id=workspace_id,
            trace_id=trace,
            caller_context=caller_context,
        )
        db_session.commit()
        logger.info(
            f"[tool-trace {trace}] execute_tool done tool={tool_name} "
            f"success={bool(result.get('success'))}"
        )
        return result
    except Exception as e:
        db_session.rollback()
        logger.error(f"[tool-trace {trace}] execute_tool error tool={tool_name}: {e}")
        raise
    finally:
        db_session.close()


# =============================================================================
# PUBLIC: ToolRouter class — execute + format results
# =============================================================================


class ToolRouter:
    """
    Routes tool execution and formats results.
    Generic — no chatbot-specific logic.
    """

    def __init__(self):
        self.formatter = ToolResultFormatter

    def _filter_frontend_docs_by_scope(
        self,
        frontend_data: Dict[str, Any],
        agent_id: Optional[int],
        workspace_id: Optional[UUID],
    ) -> Dict[str, Any]:
        """PRD-157 S5: drop document widgets the answering agent can't access: a scoped agent must not surface
        ``[View Document]`` links for documents outside its workspace/team. Documents with no id are kept. When
        the agent's team cannot be looked up no linked document is kept; any other error leaves the data unchanged.
        """
        if not isinstance(frontend_data, dict):
            return frontend_data
        docs = frontend_data.get("documents")
        if not docs or workspace_id is None:
            return frontend_data
        doc_ids = [d.get("document_id") for d in docs if isinstance(d, dict) and d.get("document_id") is not None]
        if not doc_ids:
            return frontend_data
        try:
            from core.database.database import SessionLocal
            from modules.rag.retrieval_filters import build_retrieval_filters, allowed_document_ids
            from modules.tools.discovery.handlers_documents import TeamUnread, _resolve_agent_team

            db = SessionLocal()
            try:
                team = _resolve_agent_team(db, agent_id)
                filters = build_retrieval_filters(workspace_id=str(workspace_id), team=team)
                allowed = allowed_document_ids(db, doc_ids, filters)
            except TeamUnread:
                allowed = set()
            finally:
                db.close()
        except Exception:
            logger.warning("[PRD-157 S5] doc-widget scope filter failed; leaving data unchanged", exc_info=True)
            return frontend_data

        kept = [
            d for d in docs
            if not (isinstance(d, dict) and d.get("document_id") is not None)
            or str(d.get("document_id")) in allowed
        ]
        if len(kept) != len(docs):
            logger.info(
                "[PRD-157 S5] suppressed %d out-of-scope document widget(s)",
                len(docs) - len(kept),
            )
            frontend_data = {**frontend_data, "documents": kept}
        return frontend_data

    @signals_unless_it_asked     # PRD-263 US-018: an ask sends the routing graph no failure
    @holds_the_callers_context   # P256-FIX-RVW-2: the validation path keeps the caller's context
    async def execute_and_format(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        agent_id: int = 1,
        workspace_id: Optional[UUID] = None,
        original_intent: Optional[str] = None,
        caller_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Execute a tool and return formatted results.

        Returns:
            {
                'success': bool,
                'frontend_data': dict,  # For artifact viewer
                'llm_context': str,     # For LLM injection
                'raw_result': dict      # Original result
            }
        """
        trace_id = _new_trace_id()
        logger.info(
            f"[tool-trace {trace_id}] ToolRouter execute_and_format "
            f"tool={tool_name} agent={agent_id} workspace={workspace_id} args={_summarize_args(tool_args)}"
        )

        try:
            # Deterministic guard: if the user asked for a relative date range,
            # and the tool call includes after:/before: date filters, rewrite them
            # based on current UTC dates to prevent stale/hallucinated years.
            if original_intent and tool_name == "composio_execute" and isinstance(tool_args, dict):
                try:
                    window = _resolve_relative_date_window_utc(original_intent)
                    if window:
                        after_d, before_d = window
                        params = tool_args.get("params") or tool_args.get("parameters")
                        if isinstance(params, dict):
                            q = params.get("query")
                            if isinstance(q, str):
                                params["query"] = _rewrite_query_after_before(q, after_d, before_d)
                except Exception as exc:
                    logger.debug(f"[tool-trace {trace_id}] Relative date rewrite skipped: {exc}")

            # Use validation wrapper for Composio tools to prevent calling unassigned actions
            is_composio = tool_name.startswith("composio_") or tool_name == "composio_execute"
            if is_composio and original_intent:
                result = await execute_tool_with_validation(
                    tool_name=tool_name,
                    tool_args=tool_args if isinstance(tool_args, dict) else {},
                    original_intent=original_intent,
                    agent_id=agent_id,
                    workspace_id=workspace_id,
                    allow_destructive=False,
                )
            else:
                result = await execute_tool(
                    tool_name,
                    tool_args if isinstance(tool_args, dict) else {},
                    agent_id,
                    workspace_id=workspace_id,
                    trace_id=trace_id,
                    caller_context=caller_context,
                )

            # Check success (support multiple executor result shapes)
            success = (
                bool(result.get("success"))
                or result.get("status") == "success"
                or bool(result.get("results"))
            )

            # PRD-141 US-019: fold this outcome into the routing graph via the
            # batched recorder (non-blocking enqueue; no DB / no task per call).
            self._record_tool_signal(
                tool_name, success, agent_id, workspace_id, caller_context, tool_args
            )

            if success:
                frontend_data = self.formatter.format_for_frontend(result, tool_name)
                # PRD-157 S5: suppress document widgets/links the answering agent
                # is not scoped to see (out-of-workspace or out-of-team).
                frontend_data = self._filter_frontend_docs_by_scope(
                    frontend_data, agent_id, workspace_id
                )
                llm_context = self.formatter.format_for_llm(result, tool_name)

                logger.info(f"[tool-trace {trace_id}] {tool_name} succeeded")
                logger.info(f"[tool-trace {trace_id}] frontend_data keys: {list(frontend_data.keys()) if frontend_data else 'EMPTY'}")
                return {
                    "success": True,
                    "frontend_data": frontend_data,
                    "llm_context": llm_context,
                    "raw_result": result,
                    "fatal_error": False,
                    "error_type": None,
                }

            # PRD-143 S15: a confirmation stop is not an opaque failure — the
            # executor's message (action + permission level) must reach the
            # LLM so Auto can relay the ask instead of "Unknown error".
            #
            # PRD-230 (live-test 2026-08-29): the same is true of the two
            # package STOPS, which carry their copy in ``message`` and were
            # therefore rendered to Auto as literally "Unknown error":
            #   * onboarding_restricted — D6, one package during onboarding
            #   * over_quota           — D9, the honest plan conversation
            # D9's whole contract is "never a silent block, always the honest
            # conversation"; losing the message made it exactly the silent
            # block it forbids, and Auto — given no reason — invented one for
            # the user ("I need the Shopify connection active first").
            # Gated on explicit markers, so no arbitrary handler text leaks.
            error = select_failure_message(result)
            error_type = result.get("error_type")
            fatal_error = bool(result.get("fatal")) or _is_fatal_dependency_error(error)
            llm_error = (
                "Tool execution failed due to a server configuration issue. Please restart the backend and try again."
                if fatal_error
                else error
            )
            logger.warning(f"[tool-trace {trace_id}] {tool_name} failed: {error}")
            # PRD-193 S3 (P2-12): an approval ask is not an opaque failure —
            # when the S1 gate attached a grant, emit the tool_approval card
            # payload so the HUMAN gets an affordance beside the S15 prose
            # (which stays the model's view, above). Best-effort: a formatter
            # fault never changes the envelope shape.
            ask_frontend_data: Dict[str, Any] = {}
            if result.get("requires_confirmation") and result.get("grant_id") is not None:
                try:
                    ask_frontend_data = self.formatter.format_for_frontend(result, tool_name)
                except Exception:
                    logger.debug(
                        f"[tool-trace {trace_id}] tool_approval card formatting skipped",
                        exc_info=True,
                    )
                    ask_frontend_data = {}
            from modules.tools.untrusted_output import EXTERNAL_SOURCE_KEY, MCP_KEY

            is_external_failure = (
                not fatal_error
                and not any(result.get(marker) for marker in STOP_MARKERS)
                and (bool(result.get(EXTERNAL_SOURCE_KEY)) or isinstance(result.get(MCP_KEY), dict))
            )
            failure_llm_context = (
                self.formatter.format_for_llm(result, tool_name)
                if is_external_failure
                else f"Tool {tool_name} failed: {llm_error}"
            )
            envelope = {
                "success": False,
                "frontend_data": ask_frontend_data,
                "llm_context": failure_llm_context,
                "raw_result": result,
                "fatal_error": fatal_error,
                "error_type": error_type,
            }
            # PRD-174 §4.2 — errors-as-data: give the model a stable
            # {code, message_for_model, remediation, retryable} block so it can
            # adapt (escalate / approve / drop a field) instead of seeing an
            # opaque failure. A policy deny already carries policy_error; this
            # backfills everything else. Additive + flag-gated (OFF = unchanged).
            return self._maybe_add_error_envelope(envelope, result)

        except Exception as e:
            error_msg = str(e)
            fatal_error = _is_fatal_dependency_error(error_msg)
            llm_error = (
                "Tool execution failed due to a server configuration issue. Please restart the backend and try again."
                if fatal_error
                else error_msg
            )
            logger.error(f"[tool-trace {trace_id}] {tool_name} exception: {error_msg}")
            # PRD-141 US-019: a thrown tool is a failure outcome too.
            self._record_tool_signal(
                tool_name, False, agent_id, workspace_id, caller_context, tool_args
            )
            envelope = {
                "success": False,
                "frontend_data": {},
                "llm_context": f"Tool {tool_name} error: {llm_error}",
                "raw_result": {"success": False, "error": error_msg},
                "fatal_error": fatal_error,
                "error_type": "dependency_missing" if fatal_error else None,
            }
            # PRD-174 §4.2 — errors-as-data (see above); backfill on the thrown path too.
            return self._maybe_add_error_envelope(envelope, {"success": False, "error": error_msg})

    @staticmethod
    @the_model_reads_the_card   # PRD-256 FX-004: an ask whose card is raised is not "failed"
    def _maybe_add_error_envelope(
        envelope: Dict[str, Any], raw_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Backfill the errors-as-data ``policy_error`` block while the plane enforces.

        Additive: the returned dict keeps every existing key; it only adds
        ``policy_error`` (a ``{code, message_for_model, remediation, retryable}``
        payload derived from the failing result). Off or watching ⇒ returned unchanged,
        so today's callers see byte-for-byte the same shape. Never raises.
        """
        try:
            from modules.policy import enforcement_active

            if not enforcement_active():
                return envelope
            from modules.policy.errors import ensure_error_envelope

            # Preserve a policy_error the raw result already carries (a gate deny).
            source = dict(raw_result) if isinstance(raw_result, dict) else {}
            source.setdefault("success", False)
            enriched = ensure_error_envelope(source)
            if "policy_error" in enriched:
                envelope["policy_error"] = enriched["policy_error"]
        except Exception:
            logger.debug("[tool_router] error-envelope backfill skipped", exc_info=True)
        return envelope

    @staticmethod
    @holds_the_signal   # PRD-263 US-018: sent when the call's answer is known, never for an ask
    def _record_tool_signal(
        tool_name: str,
        success: bool,
        agent_id: Optional[int],
        workspace_id: Optional[UUID],
        caller_context: Optional[Dict[str, Any]],
        parameters: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Enqueue a routing-graph signal. Best-effort: never raises into the
        tool hot path. ``prior_action`` (the previous tool in the turn) is read
        from caller_context when the caller threads it through.

        PRD-177 S1 (F016): the batched recorder learns the RESOLVED composio
        action (SLACK_SEND_MESSAGE), not the collapsed ``composio_execute`` node
        — same resolution as the ToolExecutionLog path, so both learning paths
        agree on per-action nodes."""
        try:
            from modules.tools.execution.telemetry import resolve_action_name

            action_name = resolve_action_name(tool_name, parameters or {})
            prior_action = caller_context.get("prior_action") if isinstance(caller_context, dict) else None
            get_tool_signal_recorder().record(
                ToolSignal(
                    action_name=action_name,
                    success=bool(success),
                    agent_id=agent_id,
                    workspace_id=str(workspace_id) if workspace_id else None,
                    prior_action=prior_action,
                )
            )
        except Exception:
            pass  # telemetry is best-effort; never break a tool call

    def truncate_for_llm(
        self,
        result: Dict[str, Any],
        tool_name: str = "unknown",
        max_chars: int = 3000,
    ) -> str:
        """Truncate tool results for LLM context."""
        return self.formatter.format_for_llm(result, tool_name, max_chars)


# Module-level singleton
_tool_router: Optional[ToolRouter] = None


def get_tool_router() -> ToolRouter:
    """Get or create the global ToolRouter instance."""
    global _tool_router
    if _tool_router is None:
        _tool_router = ToolRouter()
    return _tool_router


# =============================================================================
# CAPABILITY-BASED FILTERING (PRD-37)
# =============================================================================


async def get_filtered_composio_actions(
    intent: str,
    enabled_apps: List[str],
    db_session=None,
    include_destructive: bool = False,
    max_actions: int = 15,
) -> Dict[str, Any]:
    """
    Get Composio actions filtered by capability for a given intent.

    This is the core of the capability-based filtering system:
    1. Extracts capabilities from intent text
    2. Filters actions from local metadata (no API calls)
    3. Excludes destructive actions unless explicitly allowed
    4. Returns ranked, relevant actions

    Args:
        intent: User's intent text (e.g., "send a message to #general")
        enabled_apps: List of Composio app IDs user has enabled
        db_session: Optional database session
        include_destructive: Whether to include destructive actions
        max_actions: Maximum number of actions to return

    Returns:
        Dict with filtered actions and metadata
    """
    # PRD-233 S2: without Composio there is nothing to filter — say why.
    if not composio_available():
        reason = composio_unavailable_reason()
        logger.info(f"Capability filter skipped — integrations unavailable: {reason}")
        return {
            "success": False,
            "error": reason,
            "error_code": INTEGRATIONS_UNAVAILABLE,
            "actions": [],
            "capabilities": [],
        }

    if not CAPABILITY_FILTER_AVAILABLE:
        logger.warning("Capability filter not available, returning empty result")
        return {
            "success": False,
            "error": "Capability filter not available",
            "actions": [],
            "capabilities": []
        }

    trace_id = _new_trace_id()
    session_used = db_session or SessionLocal()

    try:
        filter_service = get_action_capability_filter(session_used)

        result = await filter_service.get_actions_for_intent(
            intent=intent,
            enabled_apps=enabled_apps,
            include_destructive=include_destructive,
            max_actions=max_actions
        )

        logger.info(
            f"[tool-trace {trace_id}] Capability filter: "
            f"intent='{intent[:50]}...' caps={result.extracted_capabilities} "
            f"matched={result.filtered_count}/{result.total_available} "
            f"fallback={result.fallback_used}"
        )

        # Convert to dict for API response
        actions_data = [
            {
                "action_id": a.action_id,
                "app_id": a.app_id,
                "capabilities": a.capabilities,
                "relevance_score": a.relevance_score,
                "description": a.description,
                "destructive": a.destructive,
                "requires_confirmation": a.requires_confirmation
            }
            for a in result.actions
        ]

        return {
            "success": True,
            "intent": result.intent,
            "extracted_capabilities": result.extracted_capabilities,
            "total_available": result.total_available,
            "filtered_count": result.filtered_count,
            "fallback_used": result.fallback_used,
            "actions": actions_data
        }

    except Exception as e:
        logger.error(f"[tool-trace {trace_id}] Capability filter error: {e}")
        return {
            "success": False,
            "error": str(e),
            "actions": [],
            "capabilities": []
        }
    finally:
        if db_session is None:
            session_used.close()


def _destructive_fail_closed(intent: Optional[str], allow_destructive: bool) -> bool:
    """Should an UNVERIFIABLE action be denied? (PRD-177 S3 / F018)

    True when the fail-closed flag is on, the caller has not explicitly
    authorized destructive actions, and the intent text reads as destructive.
    In that case an action we cannot classify (filter unavailable / errored /
    unsynced) must fail CLOSED rather than fail open.
    """
    if allow_destructive:
        return False
    try:
        from config import config

        if not bool(getattr(config, "COMPOSIO_DESTRUCTIVE_FAIL_CLOSED", True)):
            return False
    except Exception:
        pass  # default to fail-closed behavior if config can't be read
    try:
        from modules.tools.capabilities.taxonomy import intent_is_destructive

        return intent_is_destructive(intent)
    except Exception:
        return False


def validate_action_for_intent(
    action_id: str,
    intent: str,
    db_session=None,
    allow_destructive: bool = False,
) -> Tuple[bool, str]:
    """
    Validate that an action is eligible for execution given an intent.

    This is the EXECUTION-TIME validation gate (per GPT-5.2 recommendation).
    Called before executing any Composio action to ensure the action
    matches the original intent's capabilities.

    Args:
        action_id: The Composio action ID to validate
        intent: The original user intent
        db_session: Optional database session
        allow_destructive: Whether destructive actions are allowed

    Returns:
        (eligible, reason) tuple
    """
    if not CAPABILITY_FILTER_AVAILABLE:
        # PRD-177 S3 (F018): cannot classify — fail CLOSED for destructive intent.
        if _destructive_fail_closed(intent, allow_destructive):
            logger.warning(
                "Capability filter unavailable and intent reads destructive — "
                "failing CLOSED (confirmation required)"
            )
            return False, (
                "Cannot verify this action (capability filter unavailable) and "
                "the request looks destructive — confirmation required."
            )
        logger.warning("Capability filter not available, allowing non-destructive action")
        return True, "Capability filter not available (non-destructive, allowing)"

    session_used = db_session or SessionLocal()

    try:
        filter_service = get_action_capability_filter(session_used)

        eligible, reason = filter_service.check_action_eligibility(
            action_id=action_id,
            intent=intent,
            allow_destructive=allow_destructive
        )

        if not eligible:
            logger.warning(
                f"Action validation failed: action={action_id} "
                f"intent='{intent[:30]}...' reason={reason}"
            )

        return eligible, reason

    except Exception as e:
        # PRD-177 S3 (F018): a validation error means we cannot classify — fail
        # CLOSED for destructive intent rather than silently permitting damage.
        error_str = str(e)
        if "does not exist" in error_str or "UndefinedTable" in error_str:
            logger.debug(f"Action validation skipped (table not created): {e}")
        else:
            logger.warning(f"Action validation error: {e}")
        if _destructive_fail_closed(intent, allow_destructive):
            logger.warning(
                "Action validation errored and intent reads destructive — "
                "failing CLOSED (confirmation required)"
            )
            return False, (
                "Could not verify this action and the request looks destructive "
                "— confirmation required before running."
            )
        # Non-destructive intent: allow so a transient error doesn't block work.
        return True, "Validation skipped (non-destructive, allowing)"
    finally:
        if db_session is None:
            session_used.close()


async def execute_tool_with_validation(
    tool_name: str,
    tool_args: Dict[str, Any],
    original_intent: str,
    agent_id: int = 1,
    workspace_id: Optional[UUID] = None,
    allow_destructive: bool = False,
) -> Dict[str, Any]:
    """
    Execute a tool with intent-based validation.

    This wraps execute_tool() with an additional validation layer
    that checks if the action matches the original intent's capabilities.

    Args:
        tool_name: Tool to execute
        tool_args: Tool arguments
        original_intent: The original user intent (for validation)
        agent_id: Agent ID
        workspace_id: Workspace ID
        allow_destructive: Whether to allow destructive actions

    Returns:
        Tool execution result (with validation info)
    """
    trace_id = _new_trace_id()

    # Only validate Composio actions
    is_composio = tool_name.startswith("composio_") or tool_name == "composio_execute"

    # PRD-233 S2: nothing to validate when the integration cannot run at all —
    # refused ahead of the F018 gate (strictly more closed; the gate itself is
    # untouched and still fails closed for destructive intent when Composio is up).
    if is_composio and not composio_available():
        return _integrations_unavailable_result(tool_name, trace_id)

    if is_composio and original_intent:
        # The action the call names in its arguments, else the one in a
        # composio_<ACTION> tool name. F139 (night 4, B7): the generic wrapper's
        # own name came first, so composio_execute({"action": "DROPBOX_READ_FILE"})
        # was checked as the action "execute" and refused as unknown.
        action_id = None
        if isinstance(tool_args, dict):
            action_id = tool_args.get("action") or tool_args.get("action_name")
        if not action_id and tool_name.startswith("composio_") and tool_name != "composio_execute":
            action_id = tool_name.replace("composio_", "")

        # F459 (night 18): in a person's chat a send is decided by their click on its card, not their words.
        if action_id and not the_card_decides(action_id, the_callers_context()):
            eligible, reason = validate_action_for_intent(action_id=action_id, intent=original_intent,
                                                          allow_destructive=allow_destructive)

            if not eligible:
                logger.warning(
                    f"[tool-trace {trace_id}] Execution blocked by validation: "
                    f"tool={tool_name} action={action_id} reason={reason}"
                )
                return {
                    "success": False,
                    "error": intent_gate_error(action_id, reason),  # F459: the gate's, never the app's
                    "error_type": "validation_blocked", "blocked_by": "capability_validation",
                    OWNER_REASON: intent_refused(action_id),  # P256-FIX-N17-10 (F449): what the owner reads
                    "action_id": action_id, "intent": original_intent[:100],
                }

    # Proceed with normal execution, in the router call's context: the owner's-click gate reads it (P256-FIX-RVW-2)
    return await execute_tool(tool_name=tool_name, tool_args=tool_args, agent_id=agent_id, workspace_id=workspace_id,
                              trace_id=trace_id, caller_context=the_callers_context())


def get_capability_filter_stats(db_session=None) -> Dict[str, Any]:
    """
    Get statistics about the capability filter system.

    Returns info about classified actions, coverage, etc.
    """
    if not CAPABILITY_FILTER_AVAILABLE:
        return {"available": False, "error": "Capability filter not available"}

    session_used = db_session or SessionLocal()

    try:
        filter_service = get_action_capability_filter(session_used)
        stats = filter_service.get_statistics()
        stats["available"] = True
        return stats
    except Exception as e:
        return {"available": False, "error": str(e)}
    finally:
        if db_session is None:
            session_used.close()
