"""platform_grep_documents' matching: bounded in time, and run off the event loop.

The handler (``handlers_documents.grep_documents``) reads the chunk rows on the
request's session; this module only matches the text of rows already fetched. It
uses ``regex`` (API-compatible with ``re``), whose searches take a ``timeout``: one
deadline covers the whole scan, and each search is given the time that remains. A
scan that runs out of time answers that the pattern took too long, never the matches
found so far as if they were the whole answer. The pattern is compiled and the scan is
run in a worker thread, with the GIL released while a search runs, so the event loop
keeps serving other requests.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

import regex

from modules.rag.budget import truncate_to_token_budget

logger = logging.getLogger(__name__)

GREP_PATTERN_MAX_CHARS = 500     # a pattern longer than this is refused before it is compiled
GREP_MATCH_SECONDS = 2.0         # the time all of one call's searches share
GREP_SNIPPET_TOKENS = 120        # per-match snippet token budget

PATTERN_TOO_LONG = (
    f"The pattern is longer than {GREP_PATTERN_MAX_CHARS} characters; "
    "use a shorter pattern or a plain phrase."
)
PATTERN_TOO_SLOW = "The pattern took too long to match; use a simpler pattern or a plain phrase."
PATTERN_NOT_TEXT = "The pattern must be text."


class GrepRefused(ValueError):
    """A grep the handler answers as a failure; the message is the sentence it answers."""


def compile_pattern(pattern: Any) -> "regex.Pattern[str]":
    """The caller's pattern compiled case-insensitively, or ``GrepRefused`` when it is not
    text, is over ``GREP_PATTERN_MAX_CHARS`` (both checked first) or is not a valid regular
    expression (one the parser cannot hold, too deep or too large, included)."""
    if not isinstance(pattern, str):
        raise GrepRefused(PATTERN_NOT_TEXT)
    if len(pattern) > GREP_PATTERN_MAX_CHARS:
        raise GrepRefused(PATTERN_TOO_LONG)
    try:
        return regex.compile(pattern, regex.IGNORECASE)
    except (regex.error, RecursionError, OverflowError) as exc:
        raise GrepRefused(f"Invalid regular expression: {exc}") from exc


async def compiled(pattern: Any) -> "regex.Pattern[str]":
    """``compile_pattern`` in a worker thread: a pattern's compile is the caller's work too."""
    return await asyncio.to_thread(compile_pattern, pattern)


async def matching_chunks(
    rx: "regex.Pattern[str]", rows: Sequence[Any], doc_names: Mapping[Any, Any], limit: int
) -> List[Dict[str, Any]]:
    """Up to ``limit`` matches over the fetched chunk ``rows``, matched in a worker thread.

    Raises ``GrepRefused`` with ``PATTERN_TOO_SLOW`` when the searches run past
    ``GREP_MATCH_SECONDS`` in total.
    """
    try:
        return await asyncio.to_thread(grep_rows, rx, rows, doc_names, limit, GREP_MATCH_SECONDS)
    except TimeoutError as exc:
        logger.warning(
            "[documents] grep pattern of %d characters ran past %ss over %d chunks",
            len(rx.pattern), GREP_MATCH_SECONDS, len(rows),
        )
        raise GrepRefused(PATTERN_TOO_SLOW) from exc


def grep_rows(
    rx: "regex.Pattern[str]", rows: Sequence[Any], doc_names: Mapping[Any, Any], limit: int, seconds: float
) -> List[Dict[str, Any]]:
    """The matches over ``rows``, in row order, at most ``limit``. Pure: no session, no I/O.

    The searches share ``seconds``; ``TimeoutError`` when they run out. Snippets are cut
    after the scan, so cutting them never spends the searches' time.
    """
    deadline = time.monotonic() + seconds
    found = []
    for row in rows:
        if rx.search(row.content or "", timeout=_time_left(deadline), concurrent=True):
            found.append(row)
            if len(found) >= limit:
                break
    return [_match(row, doc_names.get(row.document_id)) for row in found]


def _time_left(deadline: float) -> float:
    """The seconds left before ``deadline``; ``TimeoutError`` when none are."""
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("the grep's time ran out")
    return left


def _match(row: Any, filename: Optional[str]) -> Dict[str, Any]:
    """One match as platform_grep_documents answers it."""
    return {
        "document_id": row.document_id,
        "source_id": row.document_id,
        "filename": filename,
        "chunk_index": row.chunk_index,
        "snippet": truncate_to_token_budget(row.content or "", GREP_SNIPPET_TOKENS),
    }
