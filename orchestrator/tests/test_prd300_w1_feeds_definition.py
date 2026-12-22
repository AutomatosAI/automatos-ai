"""PRD-300 §5.5 (US-109): a feed's definition, checked for its structure alone. Pure: no database.

* Each kind's good case: an automatos read with its parameters, a module's records with a ``where``, and a tool
  feed whose app and action are stored in upper case, with a time word kept as given and ``every`` 3,600 when left
  out.
* Each refusal that needs no database, with a sentence that names the feed: an unknown source kind, an unknown key
  in the definition and in the source, a missing source or shape, ``every`` under the minimum, over the maximum,
  not a whole number and on a feed that is not a tool feed, a bad shape, a parameter meant as a time word that is
  wrong, a module id that is not one, a feed key that is not one.
* The digest: the same definition, whatever the order of its keys, has the same one; any change gives another.
* ``checked_feeds`` keeps the page's order and refuses the first bad feed.
"""
from __future__ import annotations

import copy

import pytest

from config import config
from services.dashboards.feeds.definition import (
    EVERY_DEFAULT_SECONDS, EVERY_MAX_SECONDS, KIND_AUTOMATOS, KIND_MODULE, KIND_TOOL, checked_feed, checked_feeds,
)
from services.dashboards.feeds.errors import FeedRefused

ORDERS = {"source": {"kind": "tool", "app": "shopify", "action": "shopify_list_orders",
                     "params": {"created_at_min": {"time": "start_of_week", "offset_days": -7}, "limit": 250}},
          "every": 3600,
          "shape": {"kind": "count", "rows": "/orders"}}
BOARD = {"source": {"kind": "automatos", "read": "board.stats", "params": {"period": "7d"}},
         "shape": {"kind": "value", "field": "/total_tasks"}}
INCIDENTS = {"source": {"kind": "module", "module": "acme.incidents", "type": "incident", "where": {"status": "open"}},
             "shape": {"kind": "count", "rows": "/records"}}


def _with(definition, path, value):
    """A copy of ``definition`` with the key at ``path`` (a tuple of keys) set to ``value``."""
    changed = copy.deepcopy(definition)
    target = changed
    for name in path[:-1]:
        target = target[name]
    target[path[-1]] = value
    return changed


def _without(definition, path):
    changed = copy.deepcopy(definition)
    target = changed
    for name in path[:-1]:
        target = target[name]
    del target[path[-1]]
    return changed


def _refusal(key, definition):
    with pytest.raises(FeedRefused) as refused:
        checked_feed(key, definition)
    return refused.value.message


# --------------------------------------------------------------------------- the good cases


def test_a_tool_feed_stores_its_app_and_action_in_upper_case_and_keeps_its_time_word():
    feed = checked_feed("orders_week", ORDERS)

    assert (feed.key, feed.kind, feed.every) == ("orders_week", KIND_TOOL, 3600)
    assert (feed.source["kind"], feed.source["app"], feed.source["action"]) == ("tool", "SHOPIFY",
                                                                               "SHOPIFY_LIST_ORDERS")
    assert feed.source["params"]["limit"] == 250
    assert feed.source["params"]["created_at_min"]["time"] == "start_of_week"
    assert feed.shape["kind"] == "count"
    assert len(feed.digest) == 64 and all(c in "0123456789abcdef" for c in feed.digest)


def test_a_tool_feed_that_leaves_out_every_runs_every_hour_and_one_without_params_has_none():
    feed = checked_feed("orders", _without(_without(ORDERS, ("every",)), ("source", "params")))

    assert feed.every == EVERY_DEFAULT_SECONDS == 3600
    assert feed.source["params"] == {}


def test_an_automatos_feed_keeps_its_read_and_parameters_and_has_no_every():
    feed = checked_feed("board", BOARD)

    assert (feed.kind, feed.every) == (KIND_AUTOMATOS, None)
    assert feed.source == {"kind": "automatos", "read": "board.stats", "params": {"period": "7d"}}


def test_a_module_feed_keeps_its_module_type_and_where_and_an_empty_where_when_left_out():
    feed = checked_feed("open", INCIDENTS)
    plain = checked_feed("all", _without(INCIDENTS, ("source", "where")))

    assert (feed.kind, feed.every) == (KIND_MODULE, None)
    assert feed.source == {"kind": "module", "module": "acme.incidents", "type": "incident",
                           "where": {"status": "open"}}
    assert plain.source["where"] == {}


def test_a_definition_is_never_changed_by_its_check():
    before = copy.deepcopy(ORDERS)
    checked_feed("orders", ORDERS)
    assert ORDERS == before


# --------------------------------------------------------------------------- the refusals


def test_an_unknown_source_kind_is_refused_by_name():
    assert _refusal("orders", _with(ORDERS, ("source", "kind"), "sql")) == (
        "The source of the feed 'orders' has the kind \"sql\": use automatos, module, tool or datasource.")


def test_an_unknown_key_in_the_definition_is_refused():
    assert _refusal("orders", _with(ORDERS, ("title",), "Orders")) == (
        "The feed 'orders' has the key \"title\", which a feed does not have: use source, shape, every, "
        "thresholds and alert.")


def test_a_key_another_kind_of_source_has_is_refused():
    message = _refusal("board", _with(BOARD, ("source", "action"), "LIST_ORDERS"))
    assert message == ("The source of the feed 'board' has the key \"action\", which a source of the kind "
                       "automatos does not have.")


def test_a_datasource_id_is_refused_naming_connection_id_and_never_read_as_it():
    """PRD-312 US-312-06: the hint is a datasource source's alone, and the key is refused, not renamed."""
    source = {"kind": "datasource", "datasource_id": "5d1c2f9e-0000-4000-8000-000000000001", "engine": "prometheus",
              "query": "up"}
    message = _refusal("cpu", {"source": source, "shape": {"kind": "series"}})
    assert message == ("The source of the feed 'cpu' has the key \"datasource_id\", which a source of the kind "
                       "datasource does not have. Use \"connection_id\" (the datasource's UUID), not "
                       "\"datasource_id\".")
    other = _refusal("orders", _with(ORDERS, ("source", "datasource_id"), "x"))
    assert "datasource_id" in other and "connection_id" not in other


@pytest.mark.parametrize("missing", ["source", "shape"])
def test_a_feed_without_a_source_or_a_shape_is_refused(missing):
    assert _refusal("orders", _without(ORDERS, (missing,))) == (
        f"The feed 'orders' has no {missing}: every feed has a source and a shape.")


def test_a_tool_source_without_an_action_is_refused():
    assert _refusal("orders", _without(ORDERS, ("source", "action"))) == (
        "The source of the feed 'orders' has no action, which a source of the kind tool needs.")


@pytest.mark.parametrize("every", [config.DASHBOARD_FEED_MIN_SECONDS - 1, EVERY_MAX_SECONDS + 1, 3600.5, True,
                                   "3600"])
def test_every_under_the_minimum_over_the_maximum_or_not_a_whole_number_is_refused(every):
    assert _refusal("orders", _with(ORDERS, ("every",), every)) == (
        f"The every of the feed 'orders' is not a whole number of seconds from "
        f"{config.DASHBOARD_FEED_MIN_SECONDS} to 86400.")


def test_every_at_its_two_bounds_is_taken():
    low = checked_feed("orders", _with(ORDERS, ("every",), config.DASHBOARD_FEED_MIN_SECONDS))
    high = checked_feed("orders", _with(ORDERS, ("every",), 86400))
    assert (low.every, high.every) == (config.DASHBOARD_FEED_MIN_SECONDS, 86400)


@pytest.mark.parametrize("definition", [BOARD, INCIDENTS])
def test_every_on_a_feed_that_is_not_a_tool_feed_is_refused(definition):
    message = _refusal("tiles", _with(definition, ("every",), 3600))
    assert message.startswith("The feed 'tiles' has an every, and only a tool feed has one")


def test_a_bad_shape_is_refused_naming_the_feed():
    message = _refusal("orders", _with(ORDERS, ("shape",), {"kind": "median", "rows": "/orders"}))
    assert "the feed 'orders'" in message


def test_a_parameter_meant_as_a_time_word_that_is_wrong_is_refused_naming_the_feed():
    message = _refusal("orders", _with(ORDERS, ("source", "params", "created_at_min"), {"time": "yesterday"}))
    assert "the feed 'orders'" in message


def test_a_module_that_is_not_a_module_id_is_refused():
    assert _refusal("open", _with(INCIDENTS, ("source", "module"), "Incidents")) == (
        "The feed 'open' names the module \"Incidents\", which is not a module id (<namespace>.<slug>).")


def test_an_app_name_that_is_not_one_is_refused():
    message = _refusal("orders", _with(ORDERS, ("source", "app"), "shop ify"))
    assert message.startswith("The feed 'orders' names the app \"shop ify\"")


def test_a_read_parameter_that_is_not_text_is_refused():
    assert _refusal("board", _with(BOARD, ("source", "params"), {"period": 7})) == (
        "The parameters of the feed 'board' are not an object of text values, as core's reads take.")


@pytest.mark.parametrize("key", ["Orders", "1orders", "orders-week", "o" * 33, 7])
def test_a_key_that_is_not_a_feed_key_is_refused(key):
    with pytest.raises(FeedRefused) as refused:
        checked_feed(key, ORDERS)
    assert refused.value.message.startswith("A feed's key ")


@pytest.mark.parametrize("sent, words", [
    (["source"], "a list"), ('{"source": {}}', "text"), (None, "nothing"), (7, "a number"), (True, "true or false"),
])
def test_a_definition_that_is_not_an_object_is_refused_saying_what_it_arrived_as(sent, words):
    # Seen on a real model (12 Dec 2026): the refusal named no form, and Auto retried the same call and gave up.
    assert _refusal("orders", sent) == (
        f"The feed 'orders' arrived as {words}, not an object: write it as {{\"source\": ..., \"shape\": ...}}, "
        "an object in the call itself, never JSON text.")


# --------------------------------------------------------------------------- the digest


def test_the_same_definition_has_the_same_digest_whatever_the_order_of_its_keys():
    reordered = {"shape": {"rows": "/orders", "kind": "count"}, "every": 3600,
                 "source": {"params": {"limit": 250, "created_at_min": {"offset_days": -7, "time": "start_of_week"}},
                            "action": "shopify_list_orders", "app": "shopify", "kind": "tool"}}

    assert checked_feed("orders", reordered).digest == checked_feed("orders", ORDERS).digest


def test_a_definition_written_with_the_default_every_or_in_upper_case_is_the_same_definition():
    upper = _with(_with(ORDERS, ("source", "app"), "SHOPIFY"), ("source", "action"), "SHOPIFY_LIST_ORDERS")
    left_out = _without(ORDERS, ("every",))

    assert checked_feed("orders", upper).digest == checked_feed("orders", ORDERS).digest
    assert checked_feed("orders", left_out).digest == checked_feed("orders", ORDERS).digest


@pytest.mark.parametrize("path, value", [
    (("every",), 7200),
    (("source", "action"), "SHOPIFY_GET_ORDERS"),
    (("source", "app"), "SHOPIFY2"),
    (("source", "params", "limit"), 50),
    (("source", "params", "created_at_min", "offset_days"), -14),
    (("shape", "rows"), "/data/orders"),
])
def test_any_change_to_a_definition_gives_another_digest(path, value):
    assert checked_feed("orders", _with(ORDERS, path, value)).digest != checked_feed("orders", ORDERS).digest


# --------------------------------------------------------------------------- a page's feeds


def test_checked_feeds_keeps_the_order_the_page_writes_its_keys():
    feeds = checked_feeds({"orders": ORDERS, "board": BOARD, "open": INCIDENTS})
    assert [feed.key for feed in feeds] == ["orders", "board", "open"]
    assert checked_feeds({}) == ()


def test_checked_feeds_refuses_the_first_bad_feed_and_feeds_that_are_not_an_object():
    with pytest.raises(FeedRefused) as refused:
        checked_feeds({"board": BOARD, "orders": _with(ORDERS, ("every",), 10)})
    assert "the feed 'orders'" in refused.value.message

    with pytest.raises(FeedRefused):
        checked_feeds([ORDERS])
