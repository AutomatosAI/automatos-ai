"""PRD-299 Wave 1 (US-105, section 5.7): the server key's action list and the registry never drift.

``core.security.server_key_actions`` gives every registered platform action either the scope that will
allow it (``SCOPE_OF``) or the reason a key is never offered it (``EXCLUDED``). These tests hold that list
equal to the REAL catalogue in both directions: a new action with no entry fails, and so does an entry for
an action that is gone. They also hold the scope rule (D7) and its one exception (section 5.2), keep admin
and super admin actions out (D9), and hold each scope's tuple to the actions that scope opens: a read scope
opens reads alone, and a write under a read scope fails.

Loads the catalogue as tests/test_prd143_manifest_parity.py does: a fresh ``ActionRegistry`` filled by
``register_all_actions``, never the singleton, so no probe another test registers can reach it. Nothing here
touches a database.
"""
from __future__ import annotations

from typing import Dict

import pytest

from core.security.server_key_actions import (
    ITS_OWN_WORD,
    KEEPS_ITS_SCOPE,
    OFFERED,
    OFFERED_BY_SCOPE,
    OFFERED_TASKS,
    READ_SUFFIX,
    READS_THAT_WAIT,
    SCOPE_OF,
    WAITS_FOR_A_PERSON,
    WRITE_SUFFIX,
)
from core.security.server_key_excluded import EXCLUDED, REASONS
from modules.tools.discovery.action_registry import ActionDefinition, ActionRegistry
from modules.tools.discovery.platform_actions import register_all_actions

READ_LEVEL = "read"

# The actions a key may one day be offered and is not offered yet (SCOPE_OF minus OFFERED). This number may
# only fall: a later change that opens a category moves its actions into OFFERED. A rise means an action was
# added to SCOPE_OF, which is a decision for review, never a drift.
# 178 had a scope after wave 2. Wave 3 listed 14 of them with a reason, which left 164, and every one of
# those is offered: the 24 reads of US-103, the 31 writes of US-201, the 52 reads of US-301's first part and
# the 57 of its second part. Wave 4's actions (core/security/server_key_route_actions.py) are each offered
# under their scope as they are listed. An action added to SCOPE_OF without being offered fails here.
NOT_YET_OFFERED = 0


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
    """D7: '<category>:read' for a read, '<category>:write' for anything else; an action a scope already
    grants exactly keeps that scope (KEEPS_ITS_SCOPE, section 5.2), and a category whose name is already
    another scope's word takes its own (ITS_OWN_WORD, section 5.2)."""
    wrong = {}
    for name, scope in SCOPE_OF.items():
        action = actions.get(name)
        if action is None:
            continue  # reported by test_every_entry_names_a_registered_action
        suffix = READ_SUFFIX if action.permission_level == READ_LEVEL else WRITE_SUFFIX
        expected = KEEPS_ITS_SCOPE.get(name, f"{ITS_OWN_WORD.get(action.category, action.category)}{suffix}")
        if scope != expected:
            wrong[name] = (scope, expected)
    assert not wrong, f"scopes that are not the action's category and level (given, expected): {wrong}"


def test_the_one_action_that_keeps_its_scope_is_starting_a_playbooks_run(actions):
    """Section 5.2: the exceptions are a closed list. Each is a write in its own category, under a scope a
    key can be given, and never a read's scope."""
    from core.auth.scopes import PLAYBOOKS_EXECUTE, VALID_PERMISSIONS

    assert dict(KEEPS_ITS_SCOPE) == {"platform_execute_playbook": PLAYBOOKS_EXECUTE}
    for name, scope in KEEPS_ITS_SCOPE.items():
        action = actions[name]
        assert action.permission_level != READ_LEVEL
        assert scope in VALID_PERMISSIONS and not scope.endswith(READ_SUFFIX)
        assert scope.split(":", 1)[0] == action.category


def test_the_one_category_with_a_word_of_its_own_is_the_agents_reports():
    """Section 5.2: the words are a closed list. reports:write reports an agent's reply (PRD-274), so no
    action of the reports category is under a scope that begins 'reports:', and a key holding reports:write
    is offered none of them."""
    from core.auth.scopes import REPORTS_WRITE, VALID_PERMISSIONS

    assert dict(ITS_OWN_WORD) == {"reports": "agent_reports"}
    assert not [scope for scope in OFFERED_BY_SCOPE if scope.startswith("reports:")]
    assert "reports:read" not in VALID_PERMISSIONS and REPORTS_WRITE in VALID_PERMISSIONS
    assert REPORTS_WRITE not in set(SCOPE_OF.values())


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


def test_each_scopes_offered_tuple_holds_only_the_actions_that_scope_opens():
    """What is offered comes only from SCOPE_OF, and each scope's tuple holds only the actions that one
    scope opens, sorted and with no repeats: opening a scope never widens another. Every such scope is
    one a key can be given."""
    from core.auth.scopes import VALID_PERMISSIONS

    assert OFFERED <= set(SCOPE_OF), f"offered actions with no scope: {sorted(OFFERED - set(SCOPE_OF))}"
    assert frozenset(name for names in OFFERED_BY_SCOPE.values() for name in names) == OFFERED
    assert sum(len(names) for names in OFFERED_BY_SCOPE.values()) == len(OFFERED), "an action is offered twice"
    for scope, names in OFFERED_BY_SCOPE.items():
        assert scope in VALID_PERMISSIONS, f"{scope}: no key can be given this scope"
        assert list(names) == sorted(set(names)), f"{scope}: its tuple is not sorted, or repeats a name"
        strangers = sorted(name for name in names if SCOPE_OF.get(name) != scope)
        assert not strangers, f"{scope}: offered actions SCOPE_OF gives another scope, or none: {strangers}"


def test_the_board_offers_its_reads_and_not_the_wait():
    """US-103: the four board reads. platform_wait_for_task is never offered: platform_get_task reads the
    same ticket (wave 3 listed it with that reason)."""
    from core.security.server_key_excluded import ANOTHER_ACTION

    assert OFFERED_TASKS == (
        "platform_board_snapshot", "platform_board_summary", "platform_get_task", "platform_list_tasks")
    assert EXCLUDED["platform_wait_for_task"] == ANOTHER_ACTION and "platform_wait_for_task" not in OFFERED


def test_a_read_scope_opens_reads_alone_and_no_read_needs_a_write_scope(actions):
    """An offered action under a ':read' scope is a read, and every other offered action is not: a key that
    holds only read scopes changes nothing, and a read never asks for a scope that also writes."""
    under_read = {name for name in OFFERED if SCOPE_OF[name].endswith(READ_SUFFIX)}
    reads = {name for name in OFFERED if actions[name].permission_level == READ_LEVEL}
    assert under_read == reads, (
        f"writes under a read scope: {sorted(under_read - reads)}; reads under another: {sorted(reads - under_read)}")


# Section 5.5, as decided: the timers of wave 2; what spends on an outside service or a model with nobody
# asking; and every action on the workspace's volume and its coding sandboxes, the reads included.
TIMERS = {"platform_configure_agent_heartbeat", "platform_schedule_playbook"}
SPENDS_OUTSIDE = {"platform_codegraph_index", "platform_codegraph_reindex", "platform_codegraph_set_auto_reindex",
                  "platform_scan_business_site"}
# What installs or widens what an agent may run, deletes, pays per call, sets the workspace's own rules, or
# sets work running on a timer.
ASKS_FIRST = {"platform_assign_plugin_to_agent", "platform_create_blueprint", "platform_delete_workspace_skill",
              "platform_generate_cover_image", "platform_install_marketplace_agent", "platform_install_plugin",
              "platform_install_skill", "platform_run_skill_script", "platform_schedule_task",
              "platform_update_blueprint"}
# Wave 4: among the actions written so every route has one, what installs, deletes, publishes, spends or
# sets work running, where the registry asks no confirmation of an agent.
ROUTE_ACTIONS_THAT_ASK_FIRST = {
    "platform_build_knowledge_graph", "platform_create_social_plan", "platform_install_marketplace_playbook",
    "platform_run_agent_heartbeat", "platform_run_social_plan_research", "platform_scrape_intake_pages",
}
VOLUME_SCOPES = ("workspace_files:", "workspace_exec:", "workspace_git:", "workspace_render:", "coding_sandbox:")


def test_what_waits_for_a_person_is_an_offered_action_the_registry_does_not_already_hold(actions):
    """Section 5.5: the list adds to what the registry already holds for confirmation. Each name is an
    offered action, and none is listed twice over (one the registry already asks confirmation for waits
    without being named here). The reads on it are a closed list of their own."""
    on_the_volume = {name for name, scope in SCOPE_OF.items() if scope.startswith(VOLUME_SCOPES)}
    assert len(on_the_volume) == 14
    assert WAITS_FOR_A_PERSON == TIMERS | SPENDS_OUTSIDE | ASKS_FIRST | ROUTE_ACTIONS_THAT_ASK_FIRST | {
        name for name in on_the_volume if not actions[name].requires_confirmation}
    assert WAITS_FOR_A_PERSON <= OFFERED
    for name in WAITS_FOR_A_PERSON:
        assert not actions[name].requires_confirmation, f"{name}: the registry already asks; remove it from the list"
    assert {name for name in WAITS_FOR_A_PERSON if actions[name].permission_level == READ_LEVEL} == READS_THAT_WAIT


def test_every_action_on_the_volume_waits_for_a_person_and_only_its_reads_wait_among_reads(actions):
    """As decided for wave 3: a key's call on the workspace's volume or a coding sandbox never runs before
    a person has seen it, whether it reads or writes. No other read waits: a read scope elsewhere opens
    reads that answer on the call."""
    on_the_volume = {name for name, scope in SCOPE_OF.items() if scope.startswith(VOLUME_SCOPES)}
    assert on_the_volume <= OFFERED
    for name in sorted(on_the_volume):
        assert actions[name].requires_confirmation or name in WAITS_FOR_A_PERSON, name
    assert READS_THAT_WAIT == {name for name in on_the_volume if actions[name].permission_level == READ_LEVEL}
    waiting_reads = {name for name in OFFERED if actions[name].permission_level == READ_LEVEL
                     and (actions[name].requires_confirmation or name in WAITS_FOR_A_PERSON)}
    assert waiting_reads == READS_THAT_WAIT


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
