"""Loading an agent's tools logs how many it got at INFO, and which ones it was refused at DEBUG."""
from __future__ import annotations

import inspect
import logging
from unittest.mock import MagicMock, patch

from modules.tools import tool_router
from modules.tools.registry.tool_registry import ToolCategory, ToolSpec

REFUSED = ToolSpec(
    name="search_knowledge", category=ToolCategory.API_TOOLS, description="search",
    executor_class="Fake", executor_method="run",
)


def _load_tools_for_an_agent_refused_its_only_tool():
    registry = MagicMock()
    registry.get_all_tools.return_value = [REFUSED]
    registry.tool_tiers.return_value = {}
    registry.validate_tool_access.return_value = (False, "not assigned")
    load = inspect.unwrap(tool_router._get_tools_for_agent_core)  # without the packs' and modules' own tools
    with patch.object(tool_router, "registry_get_tool_registry", return_value=registry), \
            patch.object(tool_router, "composio_available", return_value=True), \
            patch("modules.tools.discovery.get_action_registry", side_effect=RuntimeError("not needed here")):
        return load(
            agent_id=7, session_used=MagicMock(), workspace_id=None, is_admin=False, is_super_admin=False,
            query=None, narrowing=(None, None, False), trace_id="t", start_time=0.0,
        )


def test_the_refused_tools_are_named_at_debug_and_the_count_at_info(caplog):
    with caplog.at_level(logging.DEBUG, logger=tool_router.logger.name):
        assert _load_tools_for_an_agent_refused_its_only_tool() == []

    levels = {
        said: [r.levelno for r in caplog.records if said in r.getMessage()]
        for said in ("Denied sample", "Loaded 0 tools")
    }
    assert levels == {"Denied sample": [logging.DEBUG], "Loaded 0 tools": [logging.INFO]}
