"""PRD-299 Wave 4: the analytics reads written so every route has an action follow the analytics tier.

A workspace's plan turns capability families on or off (``config.TOOL_FAMILIES``, read by
``services.plan_tiers``). The analytics reads are one family; a read added to the category without being
added to the family would be offered on a plan whose analytics are off. Each of wave 4's analytics reads
is in the family.

No database, model or network.
"""
from __future__ import annotations

import pytest

import services.plan_tiers as plan_tiers
from config import TOOL_FAMILIES

ANALYTICS = "nl2sql"
ADDED = ("platform_get_llm_summary", "platform_get_model_comparison", "platform_get_cost_projections",
         "platform_get_cost_recommendations", "platform_get_rag_feedback_stats")


@pytest.mark.parametrize("action", ADDED)
def test_each_added_analytics_read_is_in_the_analytics_family(action):
    assert plan_tiers._tool_family(action, TOOL_FAMILIES) == ANALYTICS


def test_each_is_an_analytics_read_in_the_registry():
    from modules.tools.discovery.action_registry import ActionRegistry
    from modules.tools.discovery.platform_actions import register_all_actions

    registry = ActionRegistry()
    register_all_actions(registry)
    registry._initialized = True
    for action in ADDED:
        definition = registry.get(action)
        assert definition is not None, action
        assert (definition.category, definition.permission_level) == ("analytics", "read")


def test_the_family_names_no_action_twice():
    names = TOOL_FAMILIES[ANALYTICS]
    assert len(names) == len(set(names))
