"""PRD-299 US-301 (shopify): what platform_shopify_sync_status gives a server key holding shopify:read.

The tool answers the ``product_sync`` block the catalog sync stores on the workspace's settings
(``api.shopify._product_sync_impl``). On a server key's turn the key reads the sync's state, its counts and its
times, and nothing else:

- the state (``status``: running, complete, error or never_synced);
- the counts: the objects the sync read, the Knowledge Graph's nodes, edges and communities it made, the
  frequently-bought-together edges it kept, and that number checked against the last orders sync's;
- the times: when it started, completed or failed, and how long it took.

Not in a key's answer: the store's bulk operation id and the downloaded file's size, which are not the sync's
state, and a failed sync's stored error text. That text is the message of whatever failed (the store's API,
the download, the graph import), kept as raised, so it may carry a store's address or a request's details: a
key reads ``SYNC_FAILED`` in its place. When the tool itself cannot read the block, a key reads
``STATUS_UNAVAILABLE`` and the detail stays in the log.

With ``sync`` set to ``orders`` the tool answers the ``orders_sync`` block the orders sync stores
(``api.shopify._orders_sync_impl``) instead. A key reads its state, its counts (the objects read, the window in
days, the support threshold, the frequently-bought-together edges added and the stale ones removed, the orders
analysed, and the check of those edges) and its times; not the bulk operation id or the file's size, and a
failed sync's text reads as ``ORDERS_SYNC_FAILED`` (``ORDERS_STATUS_UNAVAILABLE`` when the block cannot be read).

Any other turn reads the block, and a failure, exactly as before. Pure: a new dict, built from the one given.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

STATUS_FIELD = "status"
ERROR_FIELD = "error"
ERROR_STATUS = "error"
KNOWN_STATUSES = frozenset({"running", "complete", ERROR_STATUS, "never_synced"})
COUNT_FIELDS = ("object_count", "node_count", "edge_count", "community_count", "fbt_edges_preserved")
TIME_FIELDS = ("started_at", "completed_at", "errored_at", "duration_seconds")
INTEGRITY_FIELD = "fbt_integrity"
INTEGRITY_FIELDS = ("reported", "present", "drift", "ok")
SYNC_FAILED = "The last catalog sync failed. Its reason is not given to a server key."
STATUS_UNAVAILABLE = "The catalog sync's status could not be read."
# The two syncs a call names (``sync``): the catalog's (the default) and the orders'.
CATALOG, ORDERS = "catalog", "orders"
SYNCS = (CATALOG, ORDERS)
ORDERS_COUNT_FIELDS = ("object_count", "days", "min_support", "fbt_edges_added", "stale_fbt_removed",
                       "total_orders_analysed")
ORDERS_SYNC_FAILED = "The last orders sync failed. Its reason is not given to a server key."
ORDERS_STATUS_UNAVAILABLE = "The orders sync's status could not be read."
# What a key reads of each sync: its counts, and the sentences for its failed run and an unread block.
_COUNTS = {CATALOG: COUNT_FIELDS, ORDERS: ORDERS_COUNT_FIELDS}
_FAILED = {CATALOG: SYNC_FAILED, ORDERS: ORDERS_SYNC_FAILED}
_UNREAD = {CATALOG: STATUS_UNAVAILABLE, ORDERS: ORDERS_STATUS_UNAVAILABLE}


def _on_a_keys_turn() -> bool:
    """The turn is a server key's (PRD-299)."""
    from core.security.surface import server_key_turn

    return server_key_turn()


def _is_a_number(value: Any) -> bool:
    """A count or a time as the sync stores it: an int or a float, never a flag."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _numbers_of(block: Mapping[str, Any], fields: tuple) -> Dict[str, Any]:
    """The ``fields`` of ``block`` that hold a number."""
    return {field: block[field] for field in fields if _is_a_number(block.get(field))}


def _integrity_of(value: Any) -> Optional[Dict[str, Any]]:
    """The frequently-bought-together check as counts and its yes, no or unknown; None when none is stored."""
    if not isinstance(value, Mapping):
        return None
    return {field: value[field] for field in INTEGRITY_FIELDS
            if field in value and (value[field] is None or isinstance(value[field], bool) or _is_a_number(value[field]))}


def _status_of(block: Mapping[str, Any]) -> Dict[str, Any]:
    """The sync's state, when it is one the sync writes."""
    status = block.get(STATUS_FIELD)
    return {STATUS_FIELD: status} if status in KNOWN_STATUSES else {}


def sync_state_as_seen(state: Mapping[str, Any], sync: str = CATALOG) -> Dict[str, Any]:
    """``state`` (the stored ``product_sync`` block, or ``orders_sync`` when ``sync`` is ``orders``) as this turn
    reads it: on a server key's turn its state, counts and times, with the sync's own fixed sentence for a failed
    run's text (see the module); on any other turn as it is."""
    if not _on_a_keys_turn():
        return dict(state)
    integrity = _integrity_of(state.get(INTEGRITY_FIELD))
    failed = state.get(STATUS_FIELD) == ERROR_STATUS or ERROR_FIELD in state
    return {
        **_status_of(state),
        **_numbers_of(state, _COUNTS.get(sync, COUNT_FIELDS) + TIME_FIELDS),
        **({INTEGRITY_FIELD: integrity} if integrity is not None else {}),
        **({ERROR_FIELD: _FAILED.get(sync, SYNC_FAILED)} if failed else {}),
    }


def failure_as_seen(detail: str, sync: str = CATALOG) -> str:
    """What the tool's own failure answers: on a server key's turn the sync's ``..._UNAVAILABLE`` sentence (the
    caller logs the detail); on any other turn ``detail``, as before."""
    return _UNREAD.get(sync, STATUS_UNAVAILABLE) if _on_a_keys_turn() else detail


__all__ = ["CATALOG", "ORDERS", "ORDERS_COUNT_FIELDS", "ORDERS_STATUS_UNAVAILABLE", "ORDERS_SYNC_FAILED", "SYNCS",
           "SYNC_FAILED", "STATUS_UNAVAILABLE", "failure_as_seen", "sync_state_as_seen"]
