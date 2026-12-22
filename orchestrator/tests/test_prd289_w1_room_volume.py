"""PRD-289 Wave 1 (§5.6, US-106): a room's turn reads and writes the workspace's volume by no route.

* ``core.workspace_client.WorkspaceClient`` refuses every call in a room (read, list, download, grep, write,
  command, render, canvas, git) and sends nothing to the worker, whoever calls it; the thread-side download
  answers None. Any other turn reaches the worker as before.
* An app action whose params name a workspace file is refused in a room before anything runs, so no file from
  the volume is read or uploaded to the app; a URL is not a workspace file; any other turn runs as before.

No worker, app or network.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import pytest

from core import workspace_client as wc
from core.composio.room_files import names_a_workspace_file, no_workspace_files_in_a_room
from core.security.room_turn import RoomTurn, room_turn
from modules.tools.discovery.room_reads import NOT_ON_THE_WORKSPACE

ROOM = RoomTurn(room_id="5d1c2f9e-0000-4000-8000-000000000005", workspace_id="ws-1", asker_id=9, agent_id=42)
SHEET = "documents/board-pay.pdf"


class _Worker:
    """The shared HTTP client, recorded: every request it is sent, each answered 200."""

    def __init__(self):
        self.sent = []

    async def _answer(self, method, url, **kwargs):
        self.sent.append((method, url))
        return NS(status_code=200, json=lambda: {"content": "x", "entries": []}, content=b"x", headers={},
                  text="")

    async def get(self, url, **kwargs):
        return await self._answer("GET", url, **kwargs)

    async def post(self, url=None, **kwargs):
        return await self._answer("POST", url, **kwargs)

    async def delete(self, url, **kwargs):
        return await self._answer("DELETE", url, **kwargs)


@pytest.fixture
def worker(monkeypatch):
    sent = _Worker()
    monkeypatch.setattr(wc, "_get_client", lambda: sent)
    return sent


async def _pieces():
    yield b"x"


CALLS = {
    "read_file": lambda c: c.read_file(SHEET),
    "list_dir": lambda c: c.list_dir("documents"),
    "download_file": lambda c: c.download_file(SHEET),
    "grep": lambda c: c.grep("salary", "documents"),
    "write_file": lambda c: c.write_file("notes.md", "room words"),
    "write_binary": lambda c: c.write_binary("v.mp4", _pieces()),
    "exec_command": lambda c: c.exec_command(f"cat {SHEET}"),
    "html_to_png": lambda c: c.html_to_png("https://example.org", 10, 10, "out.png"),
    "canvas_session_start": lambda c: c.canvas_session_start(),
    "canvas_session_send": lambda c: c.canvas_session_send("go"),
    "git": lambda c: c.git("status"),
}


@pytest.mark.parametrize("call", sorted(CALLS))
def test_the_volumes_client_refuses_every_call_in_a_room_and_sends_nothing(worker, call):
    with room_turn(ROOM):
        answer = asyncio.run(CALLS[call](wc.WorkspaceClient("ws-1")))

    assert answer == {"success": False, "error": wc.NOT_IN_A_ROOMS_TURN, "status_code": wc.ROOM_REFUSED_STATUS}
    assert worker.sent == []


@pytest.mark.parametrize("call", ["read_file", "download_file", "write_file", "exec_command"])
def test_on_any_other_turn_the_volumes_client_reaches_the_worker(worker, call):
    asyncio.run(CALLS[call](wc.WorkspaceClient("ws-1")))

    assert len(worker.sent) == 1


def test_the_thread_side_download_reads_nothing_in_a_room(monkeypatch):
    opened = MagicMock(side_effect=AssertionError("no request in a room"))
    monkeypatch.setattr(wc.httpx, "Client", opened)

    with room_turn(ROOM):
        assert wc.WorkspaceClient("ws-1").download_file_sync(SHEET, max_bytes=1024) is None
    opened.assert_not_called()


# ── an app action's file parameters ───────────────────────────────────────────

@pytest.mark.parametrize("params, named", [
    ({"attachment": SHEET}, True),
    ({"media": [{"path": "deliverables/q3/chart.png"}]}, True),
    ({"images": ["https://cdn.example.org/chart.png"]}, False),
    ({"to": "ed@example.org", "body": "See you at 10"}, False),
], ids=["a path", "a path inside a list", "a URL", "no file"])
def test_a_workspace_file_is_told_from_a_url_and_from_no_file(params, named):
    assert names_a_workspace_file(params) is named


def test_an_app_action_with_a_workspace_file_is_refused_in_a_room_and_reads_no_file(monkeypatch, worker):
    """The real executor's entry: refused before its body runs, so no upload is resolved and the volume's
    client is never called."""
    from core.composio.tool_executor import ComposioToolExecutor

    download = AsyncMock()
    monkeypatch.setattr(wc.WorkspaceClient, "download_file", download)
    executor = object.__new__(ComposioToolExecutor)
    with room_turn(ROOM):
        answer = asyncio.run(executor.execute(action="GMAIL_SEND_EMAIL", params={"attachment": SHEET},
                                              agent_id=42, workspace_id="ws-1"))

    assert (answer["success"], answer["error"]) == (False, NOT_ON_THE_WORKSPACE)
    download.assert_not_called()
    assert worker.sent == []


@pytest.mark.parametrize("mark, params", [
    (ROOM, {"to": "ed@example.org", "body": "See you at 10"}),
    (ROOM, {"images": ["https://cdn.example.org/chart.png"]}),
    (None, {"attachment": SHEET}),
], ids=["no file in a room", "a URL in a room", "a workspace file on any other turn"])
def test_an_app_action_otherwise_runs_as_before(mark, params):
    ran = []

    async def execute(self, action, params, agent_id, workspace_id, **kwargs):
        ran.append(action)
        return {"success": True}

    with room_turn(mark):
        answer = asyncio.run(no_workspace_files_in_a_room(execute)(None, action="GMAIL_SEND_EMAIL", params=params,
                                                                   agent_id=42, workspace_id="ws-1"))

    assert (answer, ran) == ({"success": True}, ["GMAIL_SEND_EMAIL"])
