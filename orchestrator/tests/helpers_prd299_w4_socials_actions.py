"""PRD-299 Wave 4 (socials): the Socials actions wave 4 added, as the PRD-251 tests that pin the Socials tool set
check them (tests/test_prd251w1_social_post_tools.py, tests/test_prd251w3_one_way_out.py).

None of them approves, schedules or publishes a post: a plan makes drafts a person approves, a campaign's
approval mode only says how a person may approve its posts, and a delete takes away a post that never went out,
a plan or a topic. Each is listed with its permission level and what it does.

- ``approval_named``: the one parameter of a Socials action whose name speaks of approval, ``approval_mode``,
  on the four plan and campaign actions that set it (per_post or series: a setting, never an approval);
- ``wave_4_reached``: each action's level and confirmation, its approval_mode's values, and every name its
  handler's module reaches, for the PRD-251 test to hold against the review, schedule and publish steps;
- ``wave_4_modules``: the modules of the wave 4 actions' handlers.
"""
from __future__ import annotations

import ast
import inspect
import sys
from typing import Any, Callable, Dict, List, Mapping, Set

WAVE_4_TOOLS: Dict[str, str] = {
    "platform_list_social_plans": "read",  # PRD-299 Wave 4: a read of the plans; sends nothing out
    "platform_get_social_plan_insights": "read",  # PRD-299 Wave 4: a read of a plan's health; sends nothing out
    "platform_create_social_plan": "write",  # PRD-299 Wave 4: a plan makes drafts a person approves; sends nothing out
    "platform_update_social_plan": "write",  # PRD-299 Wave 4: a plan's settings; sends nothing out
    "platform_set_social_plan_status": "write",  # PRD-299 Wave 4: a plan paused, resumed or ended; sends nothing out
    "platform_delete_social_plan": "destructive",  # PRD-299 Wave 4: a plan and its bank deleted; sends nothing out
    "platform_run_social_plan_research": "write",  # PRD-299 Wave 4: research adds bank topics; sends nothing out
    "platform_move_social_plan_slot": "write",  # PRD-299 Wave 4: a plan's empty slot moved; sends nothing out
    "platform_update_social_topic": "write",  # PRD-299 Wave 4: a bank topic changed; sends nothing out
    "platform_delete_social_topic": "destructive",  # PRD-299 Wave 4: a bank topic deleted; sends nothing out
    "platform_list_social_campaigns": "read",  # PRD-299 Wave 4: a read of the campaigns; sends nothing out
    "platform_get_social_campaign": "read",  # PRD-299 Wave 4: a read of one campaign; sends nothing out
    "platform_create_social_campaign": "write",  # PRD-299 Wave 4: a named set of posts; sends nothing out
    "platform_update_social_campaign": "write",  # PRD-299 Wave 4: a campaign's name or mode; sends nothing out
    "platform_set_social_post_campaign": "write",  # PRD-299 Wave 4: a post in or out of a campaign; sends nothing out
    "platform_list_social_music": "read",  # PRD-299 Wave 4: a read of the music library; sends nothing out
    "platform_list_social_voice_examples": "read",  # PRD-299 Wave 4: a read of voice examples; sends nothing out
    "platform_search_social_sources": "read",  # PRD-299 Wave 4: a search for sources; sends nothing out
    "platform_set_social_post_photo": "write",  # PRD-299 Wave 4: a Library picture in a photo spot; sends nothing out
    "platform_delete_social_post": "destructive",  # PRD-299 Wave 4: a post that never went out; sends nothing out
}
# A delete cannot be undone, so a person confirms it first; no other Socials action asks.
WAVE_4_CONFIRMED: Set[str] = {"platform_delete_social_plan", "platform_delete_social_topic",
                              "platform_delete_social_post"}
APPROVAL_MODE = "approval_mode"
APPROVAL_MODES = {"per_post", "series"}
APPROVAL_MODE_ACTIONS: Set[str] = {"platform_create_social_plan", "platform_update_social_plan",
                                   "platform_create_social_campaign", "platform_update_social_campaign"}


def approval_named(action_name: str) -> List[str]:
    """The parameters of ``action_name`` whose names may speak of approval: ``approval_mode`` on the four plan and
    campaign actions that set how a person approves their posts; none on any other."""
    return [APPROVAL_MODE] if action_name in APPROVAL_MODE_ACTIONS else []


def wave_4_modules(handlers: Mapping[str, Any]) -> List[Any]:
    """The module of each wave 4 action's handler, as the executor's table holds it, each once."""
    return [sys.modules[name] for name in sorted({handlers[action].__module__ for action in WAVE_4_TOOLS})]


def wave_4_reached(socials: Mapping[str, Any], handlers: Mapping[str, Any],
                   names_in: Callable[[str], Set[str]]) -> Set[str]:
    """Every name the wave 4 handlers' modules reach (``names_in`` of each module's source), once each action's
    level, its confirmation and its approval_mode's values are as listed."""
    assert {name: socials[name].permission_level for name in WAVE_4_TOOLS} == WAVE_4_TOOLS
    assert {name for name in WAVE_4_TOOLS if socials[name].requires_confirmation} == WAVE_4_CONFIRMED
    for name in APPROVAL_MODE_ACTIONS:
        assert set(socials[name].parameters["properties"][APPROVAL_MODE]["enum"]) == APPROVAL_MODES, name
    reached: Set[str] = set()
    for module in wave_4_modules(handlers):
        reached |= names_in(inspect.getsource(module))
    return reached


def imported_modules(module: Any) -> Set[str]:
    """The modules ``module`` imports from (``from x import y``)."""
    return {node.module for node in ast.walk(ast.parse(inspect.getsource(module)))
            if isinstance(node, ast.ImportFrom) and node.module}


__all__ = ["APPROVAL_MODE", "APPROVAL_MODE_ACTIONS", "WAVE_4_CONFIRMED", "WAVE_4_TOOLS", "approval_named",
           "imported_modules", "wave_4_modules", "wave_4_reached"]
