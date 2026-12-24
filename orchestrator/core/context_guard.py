"""
Context Window Guard
====================

Monitors token usage before each LLM call and auto-compacts the conversation
when it approaches the model's context limit.

Strategy:
1. Count tokens in the full message payload (system + user + assistant + tool)
2. Resolve a model-aware compaction threshold + kept-turns from the context
   window (_thresholds_for_model): bigger windows compact later and keep more
   turns; small windows compact earlier and keep fewer
3. If below the threshold → pass through unchanged; above → compact: summarize
   older turns, keep recent context

Compaction shortens the request, not the record: a chat's turns are stored in memory as they
happen (the chat's own turn end), so nothing is written from here.

This prevents context_length_exceeded errors and keeps conversations going
indefinitely without manual truncation.

Usage:
    guard = ContextGuard()
    messages, was_compacted = await guard.check_and_compact(
        messages=llm_messages,
        model_name="gpt-4",
        llm_manager=agent_runtime.llm_manager,
        workspace_id="ws123",
        agent_id=1,
    )
"""

import asyncio
import functools
import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from tiktoken import Encoding

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Token counting (reuses tiktoken, already a project dependency)
# ---------------------------------------------------------------------------

# The one encoding the platform counts tokens with. The API image fetches it at build
# time into TIKTOKEN_CACHE_DIR (orchestrator/Dockerfile, PRD-262 US-033), so counting
# needs no internet. An encoding requested anywhere in orchestrator/ must be in that
# fetch too: tests/test_prd262_offline_boot.py holds the two lists together.
TOKENIZER_ENCODING = "cl100k_base"

# F105: how many texts' token counts are kept (count_tokens), and from what length: under it, encoding costs
# about as little as the lookup. A chat turn counts its tool list, its prompt's sections and its messages several
# times, and the next turn counts most of them again. Kept by the text's hash, never the text.
TOKEN_COUNT_CACHE_SIZE = 4096
TOKEN_COUNT_CACHE_MIN_CHARS = 200
_token_counts: "OrderedDict[bytes, int]" = OrderedDict()
_token_counts_lock = threading.Lock()


@functools.lru_cache(maxsize=1)
def get_tokenizer() -> Optional["Encoding"]:
    """The tiktoken encoding, loaded on first use and then kept (PRD-262 US-033).

    Never at import: tiktoken downloads an encoding it has no cached copy of, through
    ``requests.get`` with no timeout, so a module-level load hung ``import main`` for
    minutes on a host whose egress drops packets, or killed it outright. None when
    tiktoken is missing or the encoding cannot load; the counters below then estimate
    about 4 characters per token. That outcome is cached too, so the failure is logged
    once and a dead network is never retried on every count.
    """
    try:
        import tiktoken

        return tiktoken.get_encoding(TOKENIZER_ENCODING)
    except Exception:
        logger.exception("[ContextGuard] tiktoken unavailable — estimating ~4 characters per token")
        return None


def _encoded(encoding: "Encoding", text: str) -> List[int]:
    """``text``'s tokens. A control token's name in it (``<|endoftext|>``) is text like any other: tiktoken
    refuses it by default, and one message or document that quotes it would stop every count it is part of."""
    return encoding.encode(text, disallowed_special=())


def _count_key(text: str) -> Optional[bytes]:
    """What ``text``'s count is kept under; None for one too short to keep."""
    if len(text) < TOKEN_COUNT_CACHE_MIN_CHARS:
        return None
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()


def _kept_count(key: Optional[bytes]) -> Optional[int]:
    """The count kept under ``key``, now the most recently used; None when there is none."""
    if key is None:
        return None
    with _token_counts_lock:
        counted = _token_counts.get(key)
        if counted is not None:
            _token_counts.move_to_end(key)
        return counted


def _keep_count(key: Optional[bytes], counted: int) -> None:
    """Keep a text's count, dropping the least recently used past the cache's size."""
    if key is None:
        return
    with _token_counts_lock:
        _token_counts[key] = counted
        _token_counts.move_to_end(key)
        while len(_token_counts) > TOKEN_COUNT_CACHE_SIZE:
            _token_counts.popitem(last=False)


def count_tokens(text: str) -> int:
    """Count tokens in a text string. A long text is encoded once while its count is kept (a bounded LRU
    shared by every thread)."""
    if not text:
        return 0
    encoding = get_tokenizer()
    if encoding is None:
        return max(1, len(text) // 4)  # rough fallback: ~4 chars per token
    key = _count_key(text)
    counted = _kept_count(key)
    if counted is None:
        counted = len(_encoded(encoding, text))
        _keep_count(key, counted)
    return counted


def truncate_to_token_budget(
    text: str,
    max_tokens: int,
    *,
    suffix: str = "\n... (truncated)",
) -> str:
    """Truncate ``text`` to at most ``max_tokens`` tokens on a token boundary.

    The single token-aware truncation primitive for the whole platform — it
    lands on a token boundary rather than mid-word/mid-JSON (what a raw
    ``text[: max_tokens * 4]`` char slice does). Lives here, beside
    ``count_tokens``, so the context assembler (PRD-201 S2) and the RAG budgeter
    share one definition of "how big is this" without the context module having
    to import the heavier ``modules.rag`` package. ``modules.rag.budget``
    re-exports this name for its existing callers. Falls back to a ~4-chars/token
    estimate only when tiktoken is unavailable.
    """
    if not text or max_tokens <= 0:
        return text
    encoding = get_tokenizer()
    if encoding is None:
        limit = max_tokens * 4
        return text if len(text) <= limit else text[:limit] + suffix
    key = _count_key(text)
    counted = _kept_count(key)
    if counted is not None and counted <= max_tokens:
        return text
    tokens = _encoded(encoding, text)
    _keep_count(key, len(tokens))
    if len(tokens) <= max_tokens:
        return text
    return encoding.decode(tokens[:max_tokens]) + suffix


def count_message_tokens(messages: List[Dict[str, Any]]) -> int:
    """
    Estimate total tokens across all messages.

    Accounts for role/content overhead (~4 tokens per message for OpenAI format).
    """
    total = 0
    for msg in messages:
        total += 4  # message overhead (role, separators)
        content = msg.get("content", "")
        if isinstance(content, str):
            total += count_tokens(content)
        elif isinstance(content, list):
            # Multi-part content (vision, etc.)
            for part in content:
                if isinstance(part, dict) and part.get("text"):
                    total += count_tokens(part["text"])
        # Tool calls in assistant messages
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            total += count_tokens(json.dumps(tool_calls))
    total += 2  # reply priming
    return total


def count_tool_tokens(tools: Optional[List[Dict[str, Any]]]) -> int:
    """Estimate tokens consumed by the tools/functions parameter.

    F105: encoding the serialized tool list took up to 3.6 s on every chat turn, and the
    list is nearly the same every turn. Its count is kept like any long text's
    (``count_tokens``), so a repeat costs the serialization and the hash, never the encoding.
    """
    return count_tokens(json.dumps(tools)) if tools else 0


def _count_payload(
    tools: Optional[List[Dict[str, Any]]], messages: List[Dict[str, Any]]
) -> Tuple[int, int]:
    """(tool tokens, message tokens) of one model call's payload: CPU work, so the guard
    runs it in a worker thread (F105)."""
    return count_tool_tokens(tools), count_message_tokens(messages)


def estimate_turn_budget(
    llm_manager: Any, messages: Optional[List[Dict[str, Any]]]
) -> Dict[str, Any]:
    """PRD-192 S3: the turn's budget-admission estimate at a tool-loop boundary.

    Estimator (locked): prompt tokens of the assembled context + the configured
    output cap, priced later by ``modules.policy.pricing`` against the driving
    model. Returns the three ``caller_context`` keys the policy chokepoint
    lifts into ``ToolCall`` (``model_id`` / ``est_input_tokens`` /
    ``est_output_tokens``) — or ``{}`` when the runtime exposes no model (the
    gate then admits on spend-to-date alone, exactly as before). Shared by the
    chat and agent lanes so the two callers can never drift. Never raises: an
    estimator fault must not touch the tool hot path.
    """
    try:
        cfg = getattr(llm_manager, "config", None)
        model_id = getattr(cfg, "model", None) if cfg is not None else None
        if not model_id:
            return {}
        provider = getattr(getattr(cfg, "provider", None), "value", None)
        return {
            "model_id": model_id,
            "est_input_tokens": int(count_message_tokens(messages or [])),
            "est_output_tokens": int(getattr(cfg, "max_tokens", None) or 0),
            **({"model_provider": provider} if provider else {}),  # PRD-285 §5.8: priced by its route
        }
    except Exception:
        logger.debug("[PRD-192 S3] turn budget estimate skipped", exc_info=True)
        return {}


# ---------------------------------------------------------------------------
# Model context window lookup
# ---------------------------------------------------------------------------

# Default for models not in the DB registry. Modern models are 128K+;
# using a low fallback (e.g. 8K) causes the guard to aggressively strip
# tools and compact messages when it shouldn't.
_DEFAULT_CONTEXT_WINDOW = 128_000


# F105: how many models' context windows are kept, and for how long (get_context_window).
# Every chat turn read its model's window from the registry on the caller's session, on the
# event loop: for the context budget, and again before each model call of the turn. A
# window is global (the registry is not per workspace) and changes only when the registry
# is synced or an admin edits a model, so a read is kept for a few minutes.
CONTEXT_WINDOW_CACHE_SIZE = 128
CONTEXT_WINDOW_CACHE_TTL_SECONDS = 300
_context_windows: "OrderedDict[str, Tuple[int, float]]" = OrderedDict()
_context_window_lock = threading.Lock()

# PRD-285 §5.4: the server an own_server call goes to, when the caller does not say (read from the
# workspace's key). A caller holding a built manager says (core.llm.model_size.CallRoute).
FROM_THE_KEY = object()
_OWN_KEY_SEPARATOR = "\x00"  # never in a model name, so a server's key never meets a name's


def get_context_window(model_name: str, db_session=None, *, provider: Any = None, workspace_id: Any = None,
                       serving: Any = FROM_THE_KEY, own_key: Optional[bool] = None) -> int:
    """
    Look up the context window for a model from the model registry DB.

    Falls back to a safe 128K default if the model isn't registered.

    PRD-285 §5.4: on ``own_server`` (``provider``) the window is the ``context_window`` of the row
    for the server that receives the call: ``serving`` (a workspace, or None for the install's), or
    when not given the server ``workspace_id``'s key sends to. On Azure the window of the deployment
    ``workspace_id`` named, for a call on its own key (``own_key``: the call's ``is_byok``, else as the
    resolver would pick), when it states one (``core.llm.deployment_window``, PRD-287 US-204). Any
    other provider, or none, reads by name as before, and that read never answers with an
    ``own_server`` row or a workspace's deployment.

    F105: the registry's answer (the window, or the default for a model it does not
    hold) is kept per model for ``CONTEXT_WINDOW_CACHE_TTL_SECONDS`` in a bounded LRU
    shared by every thread, so a turn reads the registry at most once per model and
    window. A read that fails is never kept: the next call reads again. An ``own_server``
    window is kept per server and model, and only when its row was found.
    """
    if not model_name:
        return _DEFAULT_CONTEXT_WINDOW

    if db_session and provider is not None and _names_own_server(provider):
        return _own_server_context_window(db_session, model_name, workspace_id, serving)

    from core.llm.deployment_window import deployment_window

    named = deployment_window(db_session, model_name, provider, workspace_id, own_key)
    if named:
        return named

    if db_session:
        kept = _kept_context_window(model_name)
        if kept is not None:
            return kept
        try:
            window = _registry_context_window(db_session, model_name)
        except Exception:  # noqa: BLE001 — an unreadable registry gives the safe default, as before
            logger.debug("[ContextGuard] context window of %s unreadable; using the default", model_name,
                         exc_info=True)
            return _DEFAULT_CONTEXT_WINDOW
        _keep_context_window(model_name, window)
        return window

    return _DEFAULT_CONTEXT_WINDOW


def _names_own_server(provider: Any) -> bool:
    from core.llm.model_size import is_own_server

    return is_own_server(provider)


def own_server_window_key(serving: Any, model_name: str) -> str:
    """The cache key of a model's window on one server (a workspace's own, or the install's: "")."""
    return _OWN_KEY_SEPARATOR.join(("own_server", str(serving or ""), model_name))


def forget_own_server_window(serving: Any, model_name: str) -> None:
    """Drop the window this process keeps for ``model_name`` on ``serving`` (a change or a removal)."""
    with _context_window_lock:
        _context_windows.pop(own_server_window_key(serving, model_name), None)


def _own_server_context_window(db_session: Any, model_name: str, workspace_id: Any, serving: Any) -> int:
    """The window of the row for the server that receives an ``own_server`` call, else the default.

    A server that cannot be told (the workspace's key unreadable), a missing row or a failed read
    gives the default, and none of them is kept.
    """
    from core.llm import own_server_models as own

    if serving is FROM_THE_KEY:
        try:
            serving = own.serving_workspace(db_session, workspace_id)
        except own.ServingServerUnknown:
            return _DEFAULT_CONTEXT_WINDOW
    key = own_server_window_key(serving, model_name)
    kept = _kept_context_window(key)
    if kept is not None:
        return kept
    try:
        row = own.row_for_call(db_session, model_name, own.as_uuid(serving))
    except Exception:  # noqa: BLE001 — logged; an unreadable registry gives the safe default, as by name
        logger.exception("[ContextGuard] context window of %s on own_server unreadable; using the default",
                         model_name)
        return _DEFAULT_CONTEXT_WINDOW
    window = getattr(row, "context_window", None) if row is not None else None
    if not isinstance(window, int) or isinstance(window, bool) or window <= 0:
        return _DEFAULT_CONTEXT_WINDOW
    _keep_context_window(key, window)
    return window


def _registry_context_window(db_session: Any, model_name: str) -> int:
    """The registry's context window for ``model_name``, or the default when it holds none.

    PRD-285 §5.4: a read by name never answers with an ``own_server`` row (one server's model)."""
    from core.llm.model_size import not_own_server_clause
    from core.models import LLMModel

    # Try exact match first (covers both "openai/gpt-5.4" and "gpt-4o")
    row = (
        db_session.query(LLMModel.context_window)
        .filter(LLMModel.model_id == model_name, not_own_server_clause())
        .first()
    )
    if row and row[0]:
        return int(row[0])

    # Try without provider prefix: "openai/gpt-5.4" → "gpt-5.4"
    if "/" in model_name:
        bare = model_name.split("/", 1)[1]
        row = (
            db_session.query(LLMModel.context_window)
            .filter(LLMModel.model_id == bare, not_own_server_clause())
            .first()
        )
        if row and row[0]:
            return int(row[0])
    return _DEFAULT_CONTEXT_WINDOW


def _kept_context_window(model_name: str) -> Optional[int]:
    """The window kept for ``model_name`` while it is fresh, else None."""
    now = time.monotonic()
    with _context_window_lock:
        kept = _context_windows.get(model_name)
        if kept is None:
            return None
        window, fresh_until = kept
        if fresh_until <= now:
            del _context_windows[model_name]
            return None
        _context_windows.move_to_end(model_name)
        return window


def _keep_context_window(model_name: str, window: int) -> None:
    """Keep a model's window, dropping the least recently used past the cache's size."""
    with _context_window_lock:
        _context_windows[model_name] = (window, time.monotonic() + CONTEXT_WINDOW_CACHE_TTL_SECONDS)
        _context_windows.move_to_end(model_name)
        while len(_context_windows) > CONTEXT_WINDOW_CACHE_SIZE:
            _context_windows.popitem(last=False)


# ---------------------------------------------------------------------------
# Context Guard
# ---------------------------------------------------------------------------

# Thresholds — static fallbacks only. The model-aware values come from
# _thresholds_for_model(); these are used when the context window is unknown.
COMPACT_THRESHOLD = 0.80   # Compact when >80% of context used
KEEP_RECENT_TURNS = 6      # Always keep the last N user+assistant messages
SUMMARY_MAX_TOKENS = 500   # Max tokens for the compaction summary
SUMMARY_INPUT_CHARS = 12000  # The conversation a summary call reads, so the call itself never overflows


def summary_messages(system_text: str, text: str) -> List[Dict[str, str]]:
    """The summary call's messages: ``system_text`` (the stored prompt "conversation-summary"), then the
    conversation's text, cut to ``SUMMARY_INPUT_CHARS``."""
    if len(text) > SUMMARY_INPUT_CHARS:
        text = text[:SUMMARY_INPUT_CHARS] + "\n... [truncated]"
    return [{"role": "system", "content": system_text},
            {"role": "user", "content": f"Summarize this conversation:\n\n{text}"}]


def _thresholds_for_model(context_window: int) -> Tuple[float, int]:
    """Resolve (compact_threshold, keep_recent_turns) for a model's window.

    Large-context models can safely fill a higher fraction of the window and
    keep more recent turns; small-context models must compact earlier and keep
    fewer turns to avoid context_length_exceeded (provider 400s).

    Tiers (PRD-141 US-012):
        >=200K -> (0.90, 12)
        >=100K -> (0.85, 8)
        >= 32K -> (0.80, 6)
        >=  8K -> (0.75, 4)
        else   -> (0.70, 3)

    An unknown / non-positive window falls back to the static COMPACT_THRESHOLD
    and KEEP_RECENT_TURNS constants.
    """
    if not context_window or context_window <= 0:
        return COMPACT_THRESHOLD, KEEP_RECENT_TURNS
    if context_window >= 200_000:
        return 0.90, 12
    if context_window >= 100_000:
        return 0.85, 8
    if context_window >= 32_000:
        return 0.80, 6
    if context_window >= 8_000:
        return 0.75, 4
    return 0.70, 3


def _split_before_a_turn(conversation: List[Dict[str, Any]], keep: int) -> int:
    """Where the kept tail of ``conversation`` begins: its last ``keep`` messages, or more when that
    cut falls among a tool round's results. A provider refuses a result whose call is not in the
    request, so the assistant message that made the calls is kept with all of them. 0 or less:
    nothing comes before the tail."""
    split = len(conversation) - keep
    while split > 0 and conversation[split].get("role") == "tool":
        split -= 1
    return split


def _guard_sizes(model_name: Any, db_session: Any, llm_manager: Any) -> Tuple[int, int, int]:
    """(context window, compaction threshold in tokens, recent turns kept) for the manager's call.

    PRD-285 §5.4: the window is the row for the server that receives the call (the manager's
    provider, workspace and server). §5.5 rule 2: on your own server under 128,000 the threshold is
    the tier's, lowered so that the request plus the output the call asks for plus the margin fits
    the window. Any other call, no manager, or a call whose numbers already fit: the tier's, as before.
    """
    from core.llm.model_size import route_of

    return _route_sizes(model_name, db_session, route_of(llm_manager))


def _route_sizes(model_name: Any, db_session: Any, route: Any) -> Tuple[int, int, int]:
    """``_guard_sizes`` for a call whose route (``core.llm.model_size.CallRoute``, or None) is known.
    The threshold is lowered only behind the size rules' gate (``request_fit.checks_the_fit``)."""
    from core.llm.model_size import fitted_threshold
    from core.llm.request_fit import checks_the_fit

    window_args = route.window_args() if route is not None else {}
    context_window = get_context_window(model_name, db_session, **window_args)
    compact_threshold, keep_recent_turns = _thresholds_for_model(context_window)
    threshold = int(context_window * compact_threshold)
    if checks_the_fit(context_window, route):
        threshold = fitted_threshold(context_window, threshold, route)
    return context_window, threshold, keep_recent_turns


class ContextGuard:
    """
    Monitors and auto-compacts conversation context before LLM calls.

    PRD-285 §5.5: ``last_fit`` is the ``core.llm.request_fit.FitRecord`` of the call this guard sized
    last: how its request measured against its window, and whether its tools were left out. Only a
    call behind the size rules' gate has one (``request_fit.checks_the_fit``: your own server, a window
    under 128,000); None for every other call (guarded as before) and before any call.
    """

    def __init__(self) -> None:
        self.last_fit: Optional[Any] = None

    async def check_and_compact(
        self,
        messages: List[Dict[str, Any]],
        model_name: str,
        llm_manager: Any,
        workspace_id: Optional[str] = None,
        agent_id: Optional[int] = None,
        db_session=None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[List[Dict[str, Any]], bool, Optional[List[Dict[str, Any]]]]:
        """
        Check if messages + tools fit within context window; compact if needed.

        Args:
            messages: LLM-formatted messages (system + user/assistant/tool)
            model_name: Current model name for context window lookup
            llm_manager: LLMManager instance for summarization calls; its provider, workspace,
                server and output budget size the call (PRD-285 §5.5). None sizes it as before.
            workspace_id: The workspace the call is made for
            agent_id: The agent the call is made for
            db_session: Optional DB session for model registry lookup
            tools: Optional list of tool schemas (counted toward context budget)

        Returns:
            (messages, was_compacted, tools) — tools may be None if they don't fit

        PRD-285 §5.7: tools a model on your own server cannot use are not offered or counted
        (``core.llm.tool_use``). §5.5 rule 3: a call on your own server with a window under 128,000
        (``request_fit.checks_the_fit``) is measured (``core.context_fit``): tools that do not fit are
        left out and ``last_fit`` says so; a request that does not fit without them raises
        ``RequestDoesNotFit``. Every other call: as before.
        """
        from core.context_fit import GuardedCall, fit_small_window
        from core.llm.model_size import route_of
        from core.llm.request_fit import checks_the_fit
        from core.llm.tool_use import tools_the_route_takes

        self.last_fit = None
        route = route_of(llm_manager)
        context_window, threshold, keep_recent_turns = _route_sizes(model_name, db_session, route)
        tools = await tools_the_route_takes(tools, db_session, route)
        # F105: off the event loop. Encoding a long conversation and a new tool set takes
        # seconds, and the turn's stream (and every other request) waited on the loop.
        tool_tokens, current_tokens = await asyncio.to_thread(_count_payload, tools, messages)
        call = GuardedCall(
            model_name=str(model_name or getattr(route, "model", "") or ""), llm_manager=llm_manager,
            workspace_id=workspace_id, agent_id=agent_id,
            output_budget=getattr(route, "output_budget", None), context_window=context_window,
            threshold=threshold, keep_recent_turns=keep_recent_turns,
        )
        if not checks_the_fit(context_window, route):
            return await self._guard_as_before(messages, tools, tool_tokens, current_tokens, call)
        self.last_fit, guarded = await fit_small_window(self._compact, messages, tools, tool_tokens,
                                                        current_tokens, call)
        return guarded

    async def _guard_as_before(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]],
                               tool_tokens: int, current_tokens: int, call: Any):
        """Any call outside the size rules' gate: tools over 60% of the window are dropped, the rest compacted
        at the threshold, as before."""
        from core.context_fit import compact_logged

        context_window = call.context_window
        total_tokens = current_tokens + tool_tokens

        logger.debug(
            "[ContextGuard] tokens=%d (msgs=%d tools=%d) / %d (%.0f%% of %d window)",
            total_tokens, current_tokens, tool_tokens, call.threshold,
            (total_tokens / context_window) * 100, context_window,
        )

        # If tools alone exceed 60% of context, drop them entirely
        if tools and tool_tokens > int(context_window * 0.6):
            logger.warning(
                "[ContextGuard] Tools alone use %d tokens (%.0f%% of %d context) — "
                "dropping tools to fit within context window",
                tool_tokens, (tool_tokens / context_window) * 100, context_window,
            )
            tools = None
            total_tokens = current_tokens

        if total_tokens <= call.threshold:
            return messages, False, tools
        compacted, _new_tokens = await compact_logged(self._compact, messages, call, total_tokens, current_tokens)
        return compacted, True, tools

    async def _compact(
        self,
        messages: List[Dict[str, Any]],
        llm_manager: Any,
        workspace_id: Optional[str] = None,
        agent_id: Optional[int] = None,
        keep_recent_turns: int = KEEP_RECENT_TURNS,
    ) -> List[Dict[str, Any]]:
        """
        Compact messages by summarizing older turns.

        Strategy:
        1. Split messages into: system_msgs | old_turns | recent_turns
        2. Summarize old_turns into a single context message
        3. Return: system_msgs + [summary] + recent_turns
        """
        # Separate system messages (always keep) from conversation turns
        system_msgs = [msg for msg in messages if msg.get("role") == "system"]
        conversation = [msg for msg in messages if msg.get("role") != "system"]

        split = _split_before_a_turn(conversation, keep_recent_turns)
        # A conversation short enough, or one tool round from its start, is kept whole
        if split <= 0:
            return messages

        # Split: old turns (to summarize) | recent turns (to keep)
        old_turns = conversation[:split]
        recent_turns = conversation[split:]

        # Summarize old turns
        summary = await self._summarize(self._turns_to_text(old_turns), llm_manager)

        # Construct compacted message list with tombstone boundary
        # Tombstone preserves the compacted range for audit/replay
        tombstone = {
            "role": "system",
            "content": (
                "## Earlier Conversation Summary\n"
                "The following is a summary of the earlier part of this conversation. "
                "Use it for context but prioritize the recent messages below.\n\n"
                f"{summary}"
            ),
            "_compact_tombstone": {
                "compacted_count": len(old_turns),
                "compacted_roles": [m.get("role") for m in old_turns],
                "summary_token_est": count_tokens(summary),
                "original_token_est": count_message_tokens(old_turns),
            },
        }

        return system_msgs + [tombstone] + recent_turns

    def _turns_to_text(self, turns: List[Dict[str, Any]]) -> str:
        """Convert message turns into readable text for summarization."""
        parts = []
        for msg in turns:
            role = msg.get("role", "unknown").capitalize()
            content = msg.get("content", "")
            if isinstance(content, str) and content.strip():
                parts.append(f"{role}: {content}")
        return "\n".join(parts)

    async def _summarize(self, text: str, llm_manager: Any) -> str:
        """Summarize conversation text using the LLM."""
        if not text.strip():
            return "No significant conversation history."

        # The stored prompt as it is live now (PRD-294 §4.2), read off the event loop. Imported here: this
        # module stays light at import.
        from core.services.prompt_registry import live_prompt

        prompt = await asyncio.to_thread(live_prompt, "conversation-summary")
        summary_prompt = summary_messages(prompt.text, text)

        try:
            response = await llm_manager.generate_response(
                messages=summary_prompt,
                tools=None,
            )
            return response.content or "Summary generation failed."
        except Exception as exc:
            logger.warning("[ContextGuard] Summarization failed: %s", exc)
            # Fallback: extract last few lines
            lines = text.strip().split("\n")
            return "Key points from earlier conversation:\n" + "\n".join(lines[-8:])
