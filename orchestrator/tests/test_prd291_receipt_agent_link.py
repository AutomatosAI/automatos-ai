"""PRD-291 US-111 — a receipt that names an agent links to the agent page's own address."""
from __future__ import annotations

from consumers.chatbot.receipts import AGENT_LINK, receipt

AGENT_UPDATED = {"success": True, "raw_result": {"success": True, "agent_id": 9}}


def test_an_agent_receipt_links_to_the_agent_page_not_the_roster_query():
    done = receipt("platform_update_agent", {}, AGENT_UPDATED)
    assert done["link"] == "/agents/9"
    assert "?" not in done["link"]


def test_the_agent_link_constant_is_the_path_form():
    assert AGENT_LINK.format(id=12) == "/agents/12"
