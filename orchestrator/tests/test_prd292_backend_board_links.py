"""PRD-292 D14: the server writes board links in the section form, /command-center/board?task_id=N.

Rows and chat receipts written before this keep ?tab=board&task_id=N (the web redirects them), so the
"my actions" reader must still find the ticket in both forms.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from consumers.chatbot.receipts import CARD_LINK, DONE, WRITE
from modules.tools.discovery import my_actions_reads

AT = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)


def test_card_link_is_the_section_form():
    assert CARD_LINK.format(id=422) == "/command-center/board?task_id=422"


@pytest.mark.parametrize("link", [
    "/command-center/board?task_id=422",            # written from now on
    "/command-center?tab=board&task_id=422",        # stored before PRD-292
])
def test_my_actions_reads_the_ticket_from_either_form(link):
    receipt = {"kind": WRITE, "status": DONE, "subject": "#0422", "effect": "moved to Done", "link": link}

    item = my_actions_reads._write(receipt, AT, "c1", "A chat")

    assert item["task_id"] == 422
