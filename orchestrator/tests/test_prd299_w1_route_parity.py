"""PRD-299 US-105 (§5.7): every backend route has a decision, and the undecided list only shrinks.

``contracts/mcp-route-parity.json`` maps the routes of ``reports/route-manifest.json`` to the
platform action that covers each, or to a reason from a closed list. ``contracts/mcp-route-parity-baseline.json``
lists the routes no rule matches yet. A new route that has neither a rule nor a place in that list
fails here, and the list can lose entries but never gain them.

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

# The routes with no decision yet, at the count the baseline holds. This number may only fall: lower it
# in the change that gives routes a rule or takes them out of the manifest. A rise means a route was put
# in the baseline in place of a rule, which the PRD does not allow.
PENDING = 901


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

def test_every_route_has_one_winning_rule_or_is_in_the_baseline():
    undecided = parity.undecided_routes(RULES, ROUTES, parity.load_baseline())
    assert not undecided, _add_a_rule_message(undecided)


def test_the_baseline_lists_no_route_a_rule_matches_and_none_that_left_the_manifest():
    baseline = parity.load_baseline()
    labels = {parity.route_label(m, p) for m, p in ROUTES}
    decided = [b for b in baseline if b in labels and parity.winning_rule(RULES, *_split(b)) is not None]
    gone = [b for b in baseline if b not in labels]
    assert not decided, f"A rule now matches these, so remove them from the baseline: {decided[:10]}"
    assert not gone, f"These routes are no longer in the route manifest, so remove them from the baseline: {gone[:10]}"


def test_the_baseline_is_sorted_and_has_no_repeats():
    baseline = parity.load_baseline()
    assert baseline == sorted(set(baseline))
    assert baseline, "the baseline must not collapse to nothing while routes are pending"


def test_the_committed_baseline_is_what_the_script_would_write():
    assert json.loads(parity.BASELINE_PATH.read_text(encoding="utf-8")) == parity.baseline_document(RULES, ROUTES)


def test_the_pending_count_only_falls():
    count = len(parity.load_baseline())
    assert count <= PENDING, (
        f"The baseline holds {count} routes and it held {PENDING}. A new route is never added to the baseline: "
        "give it a rule in orchestrator/contracts/mcp-route-parity.json (PRD-299 section 5.7)."
    )
    assert count == PENDING, f"The baseline fell to {count}. Lower PENDING in this file from {PENDING} to {count}."


def _split(label: str) -> tuple:
    method, path = label.split(" ", 1)
    return ("" if method == parity.NO_METHOD else method), path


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

def test_a_route_with_no_rule_and_no_baseline_entry_fails_and_the_message_says_add_a_rule():
    new_route = ("GET", "/api/brand-new-surface/{thing_id}")
    undecided = parity.undecided_routes(RULES, [*ROUTES, new_route], parity.load_baseline())
    assert undecided == ["GET /api/brand-new-surface/{thing_id}"]
    message = _add_a_rule_message(undecided).lower()
    assert "add a rule" in message
    assert "baseline" not in message
