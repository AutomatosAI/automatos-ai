"""PRD-299 US-105 (§5.7): every backend route has a decision.

``contracts/mcp-route-parity.json`` maps the routes of ``reports/route-manifest.json`` to the
platform action that covers each, or to a reason from a closed list. Wave 4 gave the last undecided
routes an action or a reason, and the list of routes waiting for one is gone: a route no rule
matches fails here, so a new route gets its rule in the change that adds it.

The matcher is ``scripts/mcp_route_parity.py``: standard library only, so most of this file needs
no app and no database. Only the check that every named action exists reads the action registry,
as ``test_f146_the_chat_names_only_actions_that_exist.py`` does.
"""
from __future__ import annotations

import json

import pytest

from scripts import mcp_route_parity as parity

ROUTES = parity.load_routes()
RULES = parity.load_rules()


def _rules(*entries: dict) -> list:
    """Rules built the way the file builds them, for the matcher's own cases."""
    return parity.parse_rules({"reasons": list(parity.CLOSED_REASONS), "rules": list(entries)})


def _winner(rules: list, method: str, path: str) -> str:
    rule = parity.winning_rule(rules, method, path)
    return rule.reason or rule.action


def _add_a_rule_message(labels: list) -> str:
    """What the author of an undecided route is told."""
    return (
        f"{len(labels)} route(s) have no decision: {labels[:10]}. Add a rule to "
        "orchestrator/contracts/mcp-route-parity.json that maps each one to the platform action "
        "that covers it, or gives it a reason from the closed list (PRD-299 section 5.7)."
    )


# --- the manifest -----------------------------------------------------------------------------

def test_every_route_has_one_winning_rule():
    pending = parity.pending_routes(RULES, ROUTES)
    assert not pending, _add_a_rule_message(pending)


# --- the rules --------------------------------------------------------------------------------

def test_the_file_names_the_closed_reasons_and_pending_is_not_one():
    document = json.loads(parity.RULES_PATH.read_text(encoding="utf-8"))
    assert document["reasons"] == list(parity.CLOSED_REASONS)
    assert "pending" not in document["reasons"]
    assert all(rule.reason in parity.CLOSED_REASONS for rule in RULES if rule.reason is not None)


def test_every_rule_matches_at_least_one_route():
    unused = [r.pattern.raw for r in RULES if not any(r.pattern.matches(m, p) for m, p in ROUTES)]
    assert not unused, f"These rules match no route in the manifest, so delete them: {unused}"


def test_no_two_rules_tie_for_a_route():
    for method, path in ROUTES:
        parity.winning_rule(RULES, method, path)  # raises TieError on a tie


def test_every_action_a_rule_names_is_a_registered_platform_action():
    from modules.tools.discovery.action_registry import get_action_registry

    registry = get_action_registry()
    named = sorted({r.action for r in RULES if r.action is not None})
    assert named, "wave 1 maps at least the single-record reads to actions"
    assert [name for name in named if registry.get(name) is None] == []


# --- the matcher ------------------------------------------------------------------------------

def test_an_exact_path_beats_a_prefix():
    rules = _rules(
        {"match": "/api/things/**", "reason": "apps"},
        {"match": "/api/things/special", "reason": "money"},
    )
    assert _winner(rules, "GET", "/api/things/special") == "money"
    assert _winner(rules, "GET", "/api/things/other") == "apps"


def test_a_longer_prefix_beats_a_shorter_one():
    rules = _rules(
        {"match": "/api/things/**", "reason": "apps"},
        {"match": "/api/things/deep/**", "reason": "money"},
    )
    assert _winner(rules, "GET", "/api/things/deep/x") == "money"
    assert _winner(rules, "GET", "/api/things/x") == "apps"


def test_a_rule_that_names_a_method_beats_one_that_does_not():
    rules = _rules(
        {"match": "/api/things", "reason": "apps"},
        {"match": "POST /api/things", "action": "platform_get_task"},
        {"match": "/api/things/**", "reason": "apps"},
        {"match": "DELETE /api/things/**", "reason": "money"},
    )
    assert _winner(rules, "POST", "/api/things") == "platform_get_task"
    assert _winner(rules, "GET", "/api/things") == "apps"
    assert _winner(rules, "DELETE", "/api/things/1") == "money"
    assert _winner(rules, "GET", "/api/things/1") == "apps"


def test_a_prefix_is_not_the_path_it_ends_at_and_matches_whole_segments_only():
    rules = _rules({"match": "/api/things/**", "reason": "apps"})
    assert parity.winning_rule(rules, "GET", "/api/things") is None
    assert parity.winning_rule(rules, "GET", "/api/thingsmore/1") is None


def test_a_route_with_no_method_matches_a_path_rule_and_the_none_method_only():
    rules = _rules({"match": "NONE /ws/{id}", "reason": "streams"}, {"match": "GET /ws2", "reason": "streams"})
    assert _winner(rules, "", "/ws/{id}") == "streams"
    assert parity.winning_rule(rules, "", "/ws2") is None
    assert parity.winning_rule(rules, "GET", "/ws/{id}") is None


def test_two_rules_of_the_same_specificity_are_a_tie_error():
    rules = _rules({"match": "/api/x/**", "reason": "apps"}, {"match": "/api/x/**", "reason": "money"})
    with pytest.raises(parity.TieError):
        parity.winning_rule(rules, "GET", "/api/x/1")


@pytest.mark.parametrize("entry", [
    {"match": "/api/x", "reason": "pending"},
    {"match": "/api/x", "reason": "apps", "action": "platform_get_task"},
    {"match": "/api/x"},
    {"match": "/**", "reason": "apps"},
    {"match": "/api/*/x", "reason": "apps"},
    {"match": "FETCH /api/x", "reason": "apps"},
    {"match": "api/x", "reason": "apps"},
    {"match": "/api/x", "reason": "apps", "note": "extra key"},
    {"match": "/api/x", "action": "Platform Get Task"},
])
def test_a_rule_that_breaks_the_format_is_refused(entry):
    with pytest.raises(parity.RuleError):
        _rules(entry)


# --- a new route with no decision fails ------------------------------------------------------

def test_a_route_with_no_rule_fails_and_the_message_says_add_a_rule():
    new_route = ("GET", "/api/brand-new-surface/{thing_id}")
    pending = parity.pending_routes(RULES, [*ROUTES, new_route])
    assert pending == ["GET /api/brand-new-surface/{thing_id}"]
    assert "add a rule" in _add_a_rule_message(pending).lower()
