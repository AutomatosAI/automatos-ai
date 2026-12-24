"""A question that asks for a chart, a trend or a comparison is answered like any other.

Such a question used to go to a charting engine that is not installed: its SQL was written
and run, then the rows were thrown away for an error. "paragraph" was enough, for the
"graph" in it.
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

ROWS = {"success": True, "sql": "SELECT 1", "data": [{"region": "north", "sales": 7}], "row_count": 1}


@pytest.mark.parametrize("question", [
    "Show me the sales trend",
    "Compare sales by region",
    "Plot a chart of orders by month",
    "Forecast next month's orders",
    "Which posts have more than one paragraph?",
    "How many orders shipped last week?",
])
def test_the_rows_of_its_query_come_back(question):
    from modules.nl2sql.service import DatabaseKnowledgeService

    service = DatabaseKnowledgeService.__new__(DatabaseKnowledgeService)
    service.query_database = AsyncMock(return_value=ROWS)

    answer = asyncio.run(service.smart_query(
        source_id="7", text=question, user_id="3", agent_id="12", workspace_id="ws-1", owner_question="Sales?"))

    assert answer == ROWS
    # The person's question as they asked it, for the same agent, workspace and turn.
    service.query_database.assert_awaited_once_with(
        "7", question, "3", "12", workspace_id="ws-1", owner_question="Sales?")


def test_the_tool_offers_agents_no_charts_it_cannot_draw():
    from modules.tools.registry.tool_registry import ToolRegistry

    tool = ToolRegistry().get_tool("query_database")

    assert [parameter.name for parameter in tool.parameters] == ["query", "database_name"]
    assert "chart" not in tool.description.lower()
