"""The module host's kept values: at most ``size`` of them, and the least recently used goes first."""
from __future__ import annotations

from services.module_host.bounded_map import BoundedMap


def test_the_least_recently_used_value_goes_first():
    kept = BoundedMap(2)
    kept.put("a", 1)
    kept.put("b", 2)
    assert kept.get("a") == 1      # read just now, so "b" is the older one
    kept.put("c", 3)
    assert (kept.get("a"), kept.get("b"), kept.get("c")) == (1, None, 3)


def test_a_value_put_again_replaces_the_one_before_and_counts_once():
    kept = BoundedMap(2)
    kept.put("a", 1)
    kept.put("b", 2)
    kept.put("a", 10)
    kept.put("c", 3)
    assert (kept.get("a"), kept.get("b"), kept.get("c")) == (10, None, 3)


def test_a_cleared_map_holds_nothing():
    kept = BoundedMap(2)
    kept.put("a", 1)
    kept.clear()
    assert kept.get("a") is None
