"""Tool-execution dedup + per-tool retry caps.

Extracted from ``consumers/chatbot/service.py`` as the single source of
truth for tool-loop dedup behaviour during PRD-142 W3-S4 (converge the two
tool loops onto one executor). Both the chat surface and the agent
``execute_with_prompt`` inner loop now share this tracker via
``ToolLoopExecutor`` — so dedup, prefix-based caps, and search-spiral
prevention apply identically in chat and in agent tool turns.

Standalone (stdlib-only) so it loads without triggering the heavier
``modules.tools`` import chain in unit-test environments.
"""
from __future__ import annotations

import hashlib
import json
import re
from contextvars import ContextVar
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Set, Tuple

# F309 (night 9): what an identical repeat is told. "already executed" after a REFUSED call
# read as done: Auto told the owner "the action *was* indeed taken". A repeat of a call
# that failed says so, and what refused it; one of a call that worked says it ran once.
REFUSED_AGAIN = ("Skipped: this exact call already failed in this reply: {error} Nothing was done, by it or by this "
                 "repeat. Change the call as that says, or tell the owner it could not be done.")
# A call that failed and may have done some of its work first (``OUTCOME_UNKNOWN``) is never told as nothing done.
FAILED_PART_WAY = ("Skipped: this exact call already failed in this reply: {error} It may have done some or all of its "
                   "work before it failed, and it was not run again. Check what it changed before you try another way, "
                   "or tell the owner it failed and may have been partly done.")
RAN_ONCE = ("Tool '{tool}' was already executed with identical parameters in this reply and did its work: its "
            "result is above. It was not run a second time.")
REFUSAL_CHARS = 400
# PRD-256 P256-FIX-RVW-4: an identical repeat of a call that asked for the owner's click is
# skipped with the card's words (card_raised), never as a refusal (REFUSED_AGAIN) or as done (RAN_ONCE).
WAITING_AGAIN = "this exact call already waits for the owner in this reply and was not asked again. {card}"
# P256-FIX-N17-4 (night 17, F447, rows 54, 55, 427): the re-check browse after four deletes was
# skipped as "the same request already ran in this reply". A read that ran before a write that
# went through reads something else now: the write clears it, and the same read runs again.
# PRD-256 US-001: the trackers made while a chat turn's tool loop runs, oldest first, so the
# turn's receipts read the calls its own loop made (consumers/chatbot/receipts.py). None
# outside one: an agent run's tracker is kept by nobody.
TRACKERS_MADE: ContextVar[Optional[List["ToolExecutionTracker"]]] = ContextVar("trackers_made", default=None)


def _normalize_query(query: str) -> str:
    """Normalize a search query for deduplication comparison."""
    if not query:
        return ""
    normalized = re.sub(r"[^\w\s]", "", query.lower())
    return " ".join(normalized.split())


# Words that say nothing about a question's subject. "us" is not one: it may be the country.
_FILLER_WORDS = frozenset((
    "a an and any are as at be by can could did do does for from give had has have how i in is it its me my of on "
    "or our please say show so tell that the there this to was we were what when where which who why will with you "
    "your"
).split())
_SHORT_WORD_CHARS = 3


def _pins_the_question(word: str) -> bool:
    """A number, or a word as short as "EU", "Q1" or "May": with another in its place the question is another."""
    return len(word) <= _SHORT_WORD_CHARS or any(char.isdigit() for char in word)


def _words_of_its_own(words: Set[str], others: Set[str]) -> Set[str]:
    """The words the other query has in no form ("price" and "prices" are one word)."""
    return {word for word in words if not any(word.startswith(other) or other.startswith(word) for other in others)}


def _asks_something_else(norm1: str, norm2: str) -> bool:
    """Whether two normalised queries that read alike ask different things: a number or a short word differs, or
    each names something the other does not ("january" in one, "february" in the other)."""
    words1, words2 = set(norm1.split()) - _FILLER_WORDS, set(norm2.split()) - _FILLER_WORDS
    if any(_pins_the_question(word) for word in words1 ^ words2):
        return True
    return bool(_words_of_its_own(words1, words2) and _words_of_its_own(words2, words1))


def _queries_are_similar(query1: str, query2: str, threshold: float = 0.75) -> bool:
    """Whether one query rephrases the other: close as text (sequence-matcher ratio), and not about something else."""
    norm1 = _normalize_query(query1)
    norm2 = _normalize_query(query2)
    if not norm1 or not norm2:
        return False
    if norm1 == norm2:
        return True
    if _asks_something_else(norm1, norm2):
        return False
    return SequenceMatcher(None, norm1, norm2).ratio() >= threshold


def _extract_query_from_args(tool_name: str, tool_args: Dict[str, Any]) -> Optional[str]:
    """Extract the search/query parameter from tool arguments."""
    for key in ("query", "search_query", "q", "text", "question", "prompt"):
        if key in tool_args and isinstance(tool_args[key], str):
            return tool_args[key]
    return None


def _is_mcp_out_tool(name: str) -> bool:
    """``name`` is a workspace MCP-Out server's tool, by its full ``mcp_<server>_<tool>`` name."""
    from modules.tools.mcp_out.registry import split_mcp_tool_name

    return split_mcp_tool_name(name) is not None


def _may_have_acted(action: str, result: Any) -> bool:
    """Whether a failed call may have done some of its work: its answer says that is not known, and it does not
    only read."""
    from services.budgets.stopped_work import OUTCOME_UNKNOWN

    from .call_effects import answers_in
    from .turn_account import is_read

    return any(answer.get(OUTCOME_UNKNOWN) is True for answer in answers_in(result)) and not is_read(action)


class ToolExecutionTracker:
    """Tracks tool executions within one conversation turn to prevent looping.

    - Exact dedup: same tool + same canonical args → skip.
    - Semantic dedup for SEARCH_TOOLS: a rephrased query → skip. Never for the database tools
      (EXACT_ONLY): their answer is a figure, and one word more or less is another figure.
    - Per-tool retry limits, with prefix-aware defaults and
      ``platform_execute`` dispatcher awareness.
    """

    SEARCH_TOOLS: Set[str] = {
        "search_knowledge", "semantic_search", "search_codebase",
        "search_tables", "search_images", "search_formulas",
        "search_multimodal", "smart_query_database", "query_database",
    }

    EXACT_ONLY: Set[str] = {"smart_query_database", "query_database"}

    TOOL_RETRY_LIMITS: Dict[str, int] = {
        "composio_execute": 5,
        # F120 (run 4): a ceiling, not a retry count. Eight questions in one
        # message are eight distinct searches — at 5 the last three went
        # unsearched and came back "not in the documents". Repeats are still
        # caught by the exact and similar-query checks below, whatever the count.
        "search_knowledge": 12,
        "semantic_search": 5,
        "search_codebase": 5,
        "smart_query_database": 5,
        "query_database": 5,
        "list_directory": 5,
        "read_file": 8,
        "write_file": 5,
        "platform_default": 25,
        "workspace_default": 8,
        # A workspace MCP-Out server's tool (``mcp_<server>_<tool>``, PRD-295): a ceiling, as for
        # search_knowledge (F120). A dish of six foods is six distinct lookups; at the default 5
        # the sixth went unlooked-up. Repeats are still caught by the exact and similar checks.
        "mcp_default": 12,
        "default": 5,
    }

    def __init__(self) -> None:
        self.exact_executions: Set[Tuple[str, str]] = set()
        self.search_queries: Dict[str, List[str]] = {}
        self.tool_counts: Dict[str, int] = {}
        # F108: the actions that did what they were asked this turn (a result
        # that reports a failure does not count) — what a reply may claim.
        self.succeeded: Set[str] = set()
        # F205: the actions that answered with a failure this turn.
        self.failed: Set[str] = set()
        # F264: each call's action, parameters and result, in order: what the owner is
        # told was done when the answer comes back empty (turn_account).
        self.outcomes: List[Tuple[str, Dict[str, Any], Any]] = []
        # F309: each identical call that failed this turn, with what it was told.
        self.refused: Dict[Tuple[str, str], str] = {}
        # The failed calls that may have done some of their work first.
        self.part_way: Set[Tuple[str, str]] = set()
        # P256-FIX-RVW-4: each identical call that asked for the owner's click, with its card's words.
        self.waiting: Dict[Tuple[str, str], str] = {}
        # P256-FIX-N17-4: each call run this turn, with the action it was recorded as (the inner
        # action for platform_execute): a write that went through clears the reads before it.
        self.ran_as: Dict[Tuple[str, str], str] = {}
        # PRD-256 US-001: each call not run this turn (a repeat, a cap), with why: a receipt.
        self.skipped: List[Tuple[str, Dict[str, Any], str]] = []
        # F120: how many queries per search tool came from EARLIER model responses;
        # None until a caller marks rounds (then every earlier query counts).
        self._round_start: Optional[Dict[str, int]] = None
        made = TRACKERS_MADE.get()
        if made is not None:
            made.append(self)

    def begin_round(self) -> None:
        """F120: the calls of one model response are one batch — similar-looking
        queries in it are separate questions (eight cafés, one price each), not a
        retry. A similar query is only a repeat of one from an earlier response."""
        self._round_start = {tool: len(queries) for tool, queries in self.search_queries.items()}

    def _hash_args(self, tool_args: Dict[str, Any]) -> str:
        return hashlib.md5(json.dumps(tool_args, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def _counting_key(tool_name: str, tool_args: Dict[str, Any]) -> str:
        """Return the key used for per-tool call counting.

        For the ``platform_execute`` dispatcher, count by inner action so
        that distinct actions stay distinct.
        """
        if tool_name == "platform_execute":
            action = tool_args.get("action") or tool_args.get("name")
            if action:
                return f"platform_execute:{action}"
        return tool_name

    def _recorded_as(self, tool_name: str, tool_args: Dict[str, Any]) -> str:
        """The action a call is recorded under: platform_execute's inner action, composio_execute's
        slug (P256-FIX-RVW-5: the receipts read what ran, never the dispatcher), else the call's name.
        Counting stays by ``_counting_key``: one cap for every composio_execute call."""
        from .composio_action import action_that_ran

        return action_that_ran(tool_name, tool_args) or self._counting_key(tool_name, tool_args).split(":", 1)[-1]

    def _resolve_limit(self, counting_key: str) -> int:
        """Resolve the retry limit for a counting key, honouring prefix defaults."""
        if counting_key in self.TOOL_RETRY_LIMITS:
            return self.TOOL_RETRY_LIMITS[counting_key]
        effective_key = counting_key.split(":", 1)[-1] if ":" in counting_key else counting_key
        if effective_key.startswith("workspace_"):
            return self.TOOL_RETRY_LIMITS.get("workspace_default", self.TOOL_RETRY_LIMITS["default"])
        if effective_key.startswith("platform_") or counting_key.startswith("platform_"):
            return self.TOOL_RETRY_LIMITS.get("platform_default", self.TOOL_RETRY_LIMITS["default"])
        if _is_mcp_out_tool(effective_key):
            return self.TOOL_RETRY_LIMITS["mcp_default"]
        return self.TOOL_RETRY_LIMITS["default"]

    def should_skip_execution(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
    ) -> Tuple[bool, str]:
        """Decide whether to skip this tool call. Returns (should_skip, reason).
        A skipped call is kept in ``skipped`` (PRD-256: the turn's receipts say it did not run)."""
        from .call_effects import call_params

        skip, reason = self._skip_reason(tool_name, tool_args)
        if skip:
            action = self._recorded_as(tool_name, tool_args)
            self.skipped.append((action, call_params(tool_name, tool_args), reason))
        return skip, reason

    def _skip_reason(self, tool_name: str, tool_args: Dict[str, Any]) -> Tuple[bool, str]:
        key = self._counting_key(tool_name, tool_args)
        current_count = self.tool_counts.get(key, 0)
        limit = self._resolve_limit(key)

        # F120: a skipped search names the question it left, so the reply says
        # "not searched" — never "not in the documents".
        query = _extract_query_from_args(tool_name, tool_args) if tool_name in self.SEARCH_TOOLS else None
        if current_count >= limit:
            if query:
                return True, (
                    f'Not searched: "{query}" — this reply already ran {limit} {tool_name} calls, its '
                    "ceiling. Tell the owner this question was not searched; do not say the answer "
                    "is not in the documents."
                )
            return True, f"Tool '{key}' has reached its execution limit ({limit}) for this turn"

        args_hash = self._hash_args(tool_args)
        exec_key = (tool_name, args_hash)
        if exec_key in self.exact_executions:
            if query:
                return True, f'Not searched again: "{query}" — the same search already ran in this reply; use its result.'
            return True, self._repeat_reason(tool_name, exec_key)

        if query and tool_name not in self.EXACT_ONLY:
            earlier = self.search_queries.get(tool_name, [])
            if self._round_start is not None:
                earlier = earlier[: self._round_start.get(tool_name, 0)]
            for prev_query in earlier:
                if _queries_are_similar(query, prev_query):
                    return True, (
                        f'Not searched again: "{query}" — a similar search ("{prev_query}") already ran '
                        "in this reply; use its result."
                    )

        return False, ""

    def _repeat_reason(self, tool_name: str, exec_key: Tuple[str, str]) -> str:
        """F309: why an identical call is skipped: the refusal it met, that it failed and may have done some of its
        work, or that it ran once."""
        if exec_key in self.waiting:
            return WAITING_AGAIN.format(card=self.waiting[exec_key])
        if exec_key in self.refused:
            said = FAILED_PART_WAY if exec_key in self.part_way else REFUSED_AGAIN
            return said.format(error=self.refused[exec_key])
        return RAN_ONCE.format(tool=tool_name)

    def record_execution(self, tool_name: str, tool_args: Dict[str, Any]) -> None:
        """Record that a tool was executed (updates dedup + count + query state)."""
        args_hash = self._hash_args(tool_args)
        self.exact_executions.add((tool_name, args_hash))
        self.ran_as[(tool_name, args_hash)] = self._recorded_as(tool_name, tool_args)
        key = self._counting_key(tool_name, tool_args)
        self.tool_counts[key] = self.tool_counts.get(key, 0) + 1
        if tool_name in self.SEARCH_TOOLS:
            query = _extract_query_from_args(tool_name, tool_args)
            if query:
                self.search_queries.setdefault(tool_name, []).append(query)

    def record_outcome(self, tool_name: str, tool_args: Dict[str, Any], result: Any) -> None:
        """F108: record an action that succeeded — the inner action for the
        platform_execute dispatcher. A result that says it failed
        (``success: False``, Composio's ``successful: False``) is not recorded.
        F261 (night 8): a call whose name does not say what it did is recorded
        with what it did too (``call_effects``: a card moved to done approves it).
        F351 (night 10b): a refused document call leaves only ``MAKE_REFUSED``.
        P256-FIX-RVW-4: an ask for the owner's click (the executor's own, or inside the chat's
        envelope) is waiting: neither failed, refused nor succeeded."""
        from .call_effects import (
            answers_in, call_params, command_exit_reason, command_failed, done_effects, refused_effects, what_it_said,
        )
        from .card_raised import for_the_model

        action = self._recorded_as(tool_name, tool_args)
        self.outcomes.append((action, call_params(tool_name, tool_args), result))
        card = for_the_model(result, action)
        if card:
            self.waiting[(tool_name, self._hash_args(tool_args))] = card
            return
        if (isinstance(result, dict) and (result.get("success") is False or result.get("successful") is False)) \
                or command_failed(action, result):
            self.failed.add(action)
            said = what_it_said(result) or command_exit_reason(action, answers_in(result)) or "it reported a failure"
            self.refused[(tool_name, self._hash_args(tool_args))] = said[:REFUSAL_CHARS]
            self.succeeded.update(refused_effects(action))
            if _may_have_acted(action, result):
                self.part_way.add((tool_name, self._hash_args(tool_args)))
                self._reads_cleared_after(action)  # so what it changed can be read
            return
        self.succeeded.add(action)
        self._reads_cleared_after(action)
        # F308: whether a mission's steps wait for the owner; FX-013: a status the answer ignored is no move.
        self.succeeded.update(done_effects(action, call_params(tool_name, tool_args), result))

    def _reads_cleared_after(self, action: str) -> None:
        """P256-FIX-N17-4: after a write that went through, the reads that ran before it may run
        again (they read what it changed); a search's dedupe (F085-A, F120) and every write's
        stand. A write that failed after it may have acted clears them too; a refused or waiting
        write changed nothing, so it is never called for one."""
        from .turn_account import is_read

        if is_read(action):
            return
        self.exact_executions = {
            key for key in self.exact_executions
            if key[0] in self.SEARCH_TOOLS or key not in self.ran_as or not is_read(self.ran_as[key])
        }

    def get_execution_count(self, tool_name: str) -> int:
        return self.tool_counts.get(tool_name, 0)


__all__ = [
    "TRACKERS_MADE",
    "ToolExecutionTracker",
    "_normalize_query",
    "_queries_are_similar",
    "_extract_query_from_args",
]
