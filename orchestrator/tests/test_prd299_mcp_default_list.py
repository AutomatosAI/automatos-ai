"""PRD-299 D8, as changed on 11 Dec 2026: what POST /api/v1/mcp lists by default is a short list of its own.

A client hands its model the tool list on every turn. Listing every action the registry marks as promoted
gave the key screen's widest choice 63 tools, about 19,000 tokens by estimate. The route now lists the
actions of ``catalogue.LISTED_BY_DEFAULT`` that the key's scopes open, then its own tools:

- every name on the list is an offered action the registry holds and no admin's;
- a key is listed those its scopes open and no other action, whatever the registry marks as promoted;
- ``run_action`` names no action, and every action off the list is still one the key may call by name;
- the widest choice's default list stays under ``DEFAULT_LIST_BUDGET_TOKENS``.

No database: the lists are built from the live registry (``services/mcp_server/catalogue.py``).
"""
from __future__ import annotations

from core.security.server_key_actions import OFFERED, WAITS_FOR_A_PERSON, WAITS_WHEN_ITS_CALL_SAYS
from core.security.server_key_scopes import ACTION_SCOPES, allowed_actions
from scripts import mcp_tool_list_size as size
from services.mcp_server.caller import KeyCaller
from services.mcp_server.catalogue import FIND_ACTION, LISTED_BY_DEFAULT, RUN_ACTION, callable_actions, tools_for
from services.mcp_server.route_tools import opened_for

BOARD_READER = ("mcp:connect", "tasks:read")
# What the widest choice's default list may cost a turn, by the script's estimate. It was 3,857 when the list
# was chosen; a name added to the list that takes it past this is to be weighed, not waved through.
DEFAULT_LIST_BUDGET_TOKENS = 5_000


def _scopes(choice: str):
    from services.key_scope_choices import key_scope_choices

    return next(preset.scopes for preset in key_scope_choices().presets if preset.id == choice)


def _names(scopes, list_all: bool = False):
    return [tool["name"] for tool in tools_for(scopes, list_all=list_all)]


def test_every_name_on_the_list_is_an_offered_action_and_no_admins():
    from modules.tools.discovery.action_registry import get_action_registry

    registry = get_action_registry()
    assert len(LISTED_BY_DEFAULT) == 12
    for name in sorted(LISTED_BY_DEFAULT):
        action = registry.get(name)
        assert action is not None and name in OFFERED and name in ACTION_SCOPES, name
        assert not getattr(action, "admin_only", False) and not getattr(action, "super_admin_only", False), name
        # A listed tool runs when it is called: none of them waits for a person.
        assert action.requires_confirmation is False, name
        assert name not in WAITS_FOR_A_PERSON and name not in WAITS_WHEN_ITS_CALL_SAYS, name


def test_the_widest_choice_is_listed_the_whole_list_then_the_routes_own_tools():
    scopes = _scopes("read_and_write")

    assert _names(scopes) == (sorted(LISTED_BY_DEFAULT) + [tool.name for tool in opened_for(scopes)]
                              + [FIND_ACTION, RUN_ACTION])


def test_a_key_is_listed_only_the_ones_its_scopes_open():
    assert _names(BOARD_READER) == ["platform_board_snapshot", "platform_get_task", FIND_ACTION, RUN_ACTION]
    assert _names(_scopes("read_everything"))[:-len(opened_for(_scopes("read_everything"))) - 2] == sorted(
        name for name in LISTED_BY_DEFAULT if name in allowed_actions(_scopes("read_everything")))
    assert "platform_create_task" not in _names(_scopes("read_everything"))  # a write, and the choice only reads


def test_the_registrys_promoted_mark_lists_nothing_here():
    scopes = _scopes("read_and_write")
    promoted = {action.name for action in callable_actions(scopes) if getattr(action, "promoted", False)}
    off_the_list = promoted - LISTED_BY_DEFAULT

    assert len(off_the_list) > 20  # the mark is Auto's: most of what it promotes is not a client's first ask
    assert off_the_list.isdisjoint(_names(scopes))
    assert off_the_list <= set(_names(scopes, list_all=True))


def test_run_action_names_no_action_and_an_action_off_the_list_is_still_the_keys_to_call():
    scopes = _scopes("read_and_write")
    for list_all in (False, True):
        run = tools_for(scopes, list_all=list_all)[-1]
        assert run["name"] == RUN_ACTION and "enum" not in run["inputSchema"]["properties"]["action"]
    caller = KeyCaller(workspace_id=None, scopes=scopes, principal="sdk:test")
    for name in ("platform_list_tasks", "platform_create_agent", "platform_update_task_status"):
        assert name not in LISTED_BY_DEFAULT and name in allowed_actions(scopes)
        assert caller.offered_tool(name) is not None, name


def test_the_default_list_of_the_widest_choice_stays_under_its_budget():
    measured = size.preset_sizes()
    wide, reads = measured["read_and_write"], measured["read_everything"]

    assert wide[size.DEFAULT_LIST].schema_tokens <= DEFAULT_LIST_BUDGET_TOKENS
    assert reads[size.DEFAULT_LIST].schema_tokens < wide[size.DEFAULT_LIST].schema_tokens
    assert wide[size.DEFAULT_LIST].tools == len(_names(_scopes("read_and_write")))
    assert wide[size.FULL_LIST].schema_tokens > 10 * wide[size.DEFAULT_LIST].schema_tokens
