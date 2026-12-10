"""PRD-299 Wave 1 (US-105, section 5.7): the server key's action list and the registry never drift.

``core.security.server_key_actions`` gives every registered platform action either the scope that will
allow it (``SCOPE_OF``) or the reason a key is never offered it (``EXCLUDED``). These tests hold that list
equal to the REAL catalogue in both directions: a new action with no entry fails, and so does an entry for
an action that is gone. They also hold the scope rule (D7), keep admin and super admin actions out (D9),
and hold ``OFFERED`` to reads, each category's tuple to the actions its own scope opens.

Loads the catalogue as tests/test_prd143_manifest_parity.py does: a fresh ``ActionRegistry`` filled by
``register_all_actions``, never the singleton, so no probe another test registers can reach it. Nothing here
touches a database.
"""
from __future__ import annotations

from typing import Dict

import pytest

from core.security.server_key_actions import (
    EXCLUDED,
    OFFERED,
    OFFERED_BY_SCOPE,
    OFFERED_TASKS,
    READ_SUFFIX,
    REASONS,
    SCOPE_OF,
    WRITE_SUFFIX,
)
from modules.tools.discovery.action_registry import ActionDefinition, ActionRegistry
from modules.tools.discovery.platform_actions import register_all_actions

READ_LEVEL = "read"

# The actions a key may one day be offered and is not offered yet (SCOPE_OF minus OFFERED). This number may
# only fall: a later change that opens a category moves its actions into OFFERED. A rise means an action was
# added to SCOPE_OF, which is a decision for review, never a drift.
NOT_YET_OFFERED = 158  # 182, less the 24 reads PRD-299 US-103 opens across seven categories


@pytest.fixture(scope="module")
def actions() -> Dict[str, ActionDefinition]:
    registry = ActionRegistry()
    # Direct registration (not the singleton) so _ensure_initialized cannot trigger a second full init.
    register_all_actions(registry)
    registry._initialized = True
    registered = {action.name: action for action in registry.get_all()}
    assert registered, "the registry registered no actions: the catalogue did not load"
    return registered


def test_every_registered_action_has_an_entry(actions):
    """A new action with no decision fails: give it a scope in SCOPE_OF or a reason in EXCLUDED."""
    missing = sorted(set(actions) - set(SCOPE_OF) - set(EXCLUDED))
    assert not missing, (
        f"registered actions with no entry in core/security/server_key_actions.py: {missing}. "
        "Give each a scope in SCOPE_OF or a reason in EXCLUDED."
    )


def test_every_entry_names_a_registered_action(actions):
    """An entry for an action that is gone fails: remove it."""
    gone = sorted((set(SCOPE_OF) | set(EXCLUDED)) - set(actions))
    assert not gone, f"entries for actions the registry no longer holds: {gone}"


def test_no_action_is_both_scoped_and_excluded():
    both = sorted(set(SCOPE_OF) & set(EXCLUDED))
    assert not both, f"actions both in SCOPE_OF and EXCLUDED: {both}"


def test_each_scope_is_the_actions_own_category_and_level(actions):
    """D7: '<category>:read' for a read, '<category>:write' for anything else."""
    wrong = {}
    for name, scope in SCOPE_OF.items():
        action = actions.get(name)
        if action is None:
            continue  # reported by test_every_entry_names_a_registered_action
        suffix = READ_SUFFIX if action.permission_level == READ_LEVEL else WRITE_SUFFIX
        expected = f"{action.category}{suffix}"
        if scope != expected:
            wrong[name] = (scope, expected)
    assert not wrong, f"scopes that are not the action's category and level (given, expected): {wrong}"


def test_no_admin_or_super_admin_action_has_a_scope(actions):
    """D9: a key is not a person, so an admin or super admin action is never offered to one."""
    gated = sorted(
        name for name in SCOPE_OF
        if name in actions and (actions[name].admin_only or actions[name].super_admin_only)
    )
    assert not gated, f"admin or super admin actions in SCOPE_OF: {gated}"


def test_every_reason_is_from_the_closed_list():
    unknown = {name: reason for name, reason in EXCLUDED.items() if reason not in REASONS}
    assert not unknown, f"reasons outside the closed list {sorted(REASONS)}: {unknown}"


def test_each_categorys_offered_tuple_holds_only_the_actions_its_scope_opens():
    """What is offered comes only from SCOPE_OF, and each category's tuple holds only the actions its one
    scope opens, sorted and with no repeats: opening a category never widens another."""
    assert OFFERED <= set(SCOPE_OF), f"offered actions with no scope: {sorted(OFFERED - set(SCOPE_OF))}"
    assert frozenset(name for names in OFFERED_BY_SCOPE.values() for name in names) == OFFERED
    for scope, names in OFFERED_BY_SCOPE.items():
        assert scope.endswith(READ_SUFFIX), f"{scope}: wave 1 opens reads alone"
        assert list(names) == sorted(set(names)), f"{scope}: its tuple is not sorted, or repeats a name"
        strangers = sorted(name for name in names if SCOPE_OF.get(name) != scope)
        assert not strangers, f"{scope}: offered actions SCOPE_OF gives another scope, or none: {strangers}"


def test_the_board_offers_its_reads_and_not_the_wait():
    """US-103: the four board reads; platform_wait_for_task keeps its scope and is not offered."""
    assert OFFERED_TASKS == (
        "platform_board_snapshot", "platform_board_summary", "platform_get_task", "platform_list_tasks")
    assert "platform_wait_for_task" in SCOPE_OF and "platform_wait_for_task" not in OFFERED


def test_every_offered_action_is_a_read(actions):
    """Wave 1 offers no write: every offered action's permission level is read."""
    levels = {name: actions[name].permission_level for name in OFFERED}
    assert set(levels.values()) <= {READ_LEVEL}, f"an offered action is not a read: {levels}"
    assert all(SCOPE_OF[name].endswith(READ_SUFFIX) for name in OFFERED)


def test_the_count_not_yet_offered_is_pinned():
    """The actions not yet offered may only fall (see NOT_YET_OFFERED)."""
    assert len(set(SCOPE_OF) - OFFERED) == NOT_YET_OFFERED


def test_every_action_a_route_rule_names_is_offered_to_a_key():
    """Section 5.7: a route counts as covered only by an action a key can call. A rule that named an action no
    key is offered would count its route as covered while no key could reach it."""
    from scripts import mcp_route_parity as parity

    named = sorted({rule.action for rule in parity.load_rules() if rule.action is not None})
    assert named, "the route list maps at least the single-record reads to actions"
    assert [name for name in named if name not in OFFERED] == []
