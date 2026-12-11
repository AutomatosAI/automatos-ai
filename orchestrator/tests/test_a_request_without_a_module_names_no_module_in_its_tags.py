"""A ticket filed by a person or a plain key carries no tag only the module host gives.

``with_module_tag`` dropped ``module:<id>`` and ``module-install`` from what a module's key
sent, and passed every other request's tags through untouched: a member or a plain key could
file a ticket marked as a module's, or as an install request. Those tags are dropped for them
too. The host's own install request (its source type, which no request may give) keeps them.

Every other writer of a ticket's tags that takes them from a request or a tool call drops them
through the same filter: Auto's new ticket (platform_create_task), Auto's edit
(platform_update_task) and the board's PATCH.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import uuid4

from api import board_task_create
from services.module_host import install_request
from tests import test_1094_a_ticket_with_no_agent_is_never_in_progress as f1094

NO_MODULE = SimpleNamespace(module_id=None)
SENT = ["stock", "module:acme.stock", "module-install", "modules"]
KEPT = ["stock", "modules"]
board = f1094.board     # a workspace and its board, for the edit tool


def test_a_request_with_no_module_drops_the_hosts_tags():
    sent = {"tags": ["stock", "module:acme.stock", "module-install", "modules"], "source_type": "user"}

    assert board_task_create.with_module_tag(NO_MODULE, sent)["tags"] == ["stock", "modules"]
    assert sent["tags"] == ["stock", "module:acme.stock", "module-install", "modules"]   # the request is not changed


def test_the_hosts_own_install_request_keeps_its_tags():
    columns = {"tags": [install_request.INSTALL_TAG, "module:acme.stock"], "source_type": install_request.SOURCE_TYPE}

    assert board_task_create.with_module_tag(NO_MODULE, columns) is columns


def test_a_ticket_auto_files_drops_the_hosts_tags():
    from modules.tools.discovery.board_task_filing import new_chat_ticket

    task = new_chat_ticket(uuid4(), {"tags": list(SENT)}, title="Count the stock", description="Each shelf",
                           assigned_agent_id=None, initial_status="inbox", planning_data=None, review_mode="auto",
                           sla_deadline=None)

    assert task.tags == KEPT


def test_autos_edit_of_a_tickets_tags_drops_the_hosts_tags(board):
    from modules.tools.discovery.handlers_board_tasks import update_board_task

    task = f1094._ticket(board)

    out = asyncio.run(update_board_task(board.db, board.ws, {"task_id": task.id, "tags": list(SENT)}))

    board.db.refresh(task)
    assert out["success"] is True and task.tags == KEPT


def test_the_boards_patch_of_a_tickets_tags_drops_the_hosts_tags():
    from api.board_task_patch import patch_fields

    task = SimpleNamespace(tags=["old"])

    patch_fields(task, {"tags": list(SENT)})

    assert task.tags == KEPT
