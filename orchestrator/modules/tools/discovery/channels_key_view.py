"""PRD-299 US-301 (channels): what platform_list_channels gives a server key holding channels:read.

The read lists the workspace's channel connections, each with its platform, state, mode, times, counts and
default agent's id. A connection's ``last_error`` is the stored text of its last check's failure, as the
channel's driver or the platform it talks to raised it, with credentials taken out
(``channels.facts.clean_error``); it still names the hosts it reached and the reason they gave. On a server
key's turn a row with a stored ``last_error`` gives ``LAST_CHECK_FAILED`` in its place, and when the read
itself fails a key reads ``CHANNELS_UNAVAILABLE`` (the handler logs the detail), as the Shopify sync's status
reads to a key (``shopify_key_view``). The default agent's id stays: an id names no agent.

Any other turn reads the rows, and a failure, exactly as before. Pure: new dicts, built from the answer given.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, Mapping

Handler = Callable[..., Awaitable[Dict[str, Any]]]

CHANNELS = "channels"
LAST_ERROR = "last_error"
SUCCESS, ERROR = "success", "error"
LAST_CHECK_FAILED = "The channel's last check failed. Its reason is not given to a server key."
CHANNELS_UNAVAILABLE = "The workspace's channels could not be read."


def _on_a_keys_turn() -> bool:
    """The turn is a server key's (PRD-299)."""
    from core.security.surface import server_key_turn

    return server_key_turn()


def row_as_a_key_reads(row: Any) -> Any:
    """One channel row as a key reads it: a stored ``last_error`` is ``LAST_CHECK_FAILED``, in a new dict; a row
    with none, and anything that is not a row, as it is."""
    if not isinstance(row, Mapping) or not row.get(LAST_ERROR):
        return row
    return {**row, LAST_ERROR: LAST_CHECK_FAILED}


def answer_as_a_key_reads(answer: Dict[str, Any]) -> Dict[str, Any]:
    """``platform_list_channels``' answer as a key reads it: a failure as ``CHANNELS_UNAVAILABLE``, each row as
    ``row_as_a_key_reads`` gives it."""
    if not answer.get(SUCCESS):
        return {**answer, ERROR: CHANNELS_UNAVAILABLE}
    rows = answer.get(CHANNELS)
    if not isinstance(rows, list):
        return answer
    return {**answer, CHANNELS: [row_as_a_key_reads(row) for row in rows]}


def channels_as_seen(handler: Handler) -> Handler:
    """Wrap ``handler`` (the channels read) so a server key's turn reads its answer as
    ``answer_as_a_key_reads`` gives it; any other turn reads it as it is."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        answer = await handler(db, workspace_id, params)
        if not _on_a_keys_turn() or not isinstance(answer, Mapping):
            return answer
        return answer_as_a_key_reads(answer)
    return wrapped


__all__ = ["CHANNELS_UNAVAILABLE", "LAST_CHECK_FAILED", "answer_as_a_key_reads", "channels_as_seen",
           "row_as_a_key_reads"]
