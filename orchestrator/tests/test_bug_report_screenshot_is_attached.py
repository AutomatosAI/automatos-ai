"""The screenshot pasted into a bug report reaches the Jira issue, or the answer says it did not."""
from __future__ import annotations

import asyncio
import base64
from types import SimpleNamespace

import pytest

from api import bug_report_screenshot, bug_reports
from core.composio import tool_executor

PNG = b"\x89PNG\r\n\x1a\n" + b"picture"
PASTED = "data:image/png;base64," + base64.b64encode(PNG).decode("ascii")


class _Composio:
    """Creates the issue; remembers what was attached to it."""

    def __init__(self, attached=None):
        self.attached = attached or {"success": True}
        self.calls = []

    async def execute(self, **_call):
        return {"success": True, "data": {"key": "BUG-7", "self": "https://jira.example.com/rest/api/3/issue/7"}}

    async def execute_with_uploads(self, action, params, **call):
        path = params["file_to_upload"]
        self.calls.append((action, params["issue_key"], path.name, path.read_bytes(), call["upload_params"]))
        if isinstance(self.attached, Exception):
            raise self.attached
        return self.attached


def _report(monkeypatch, composio, screenshot):
    monkeypatch.setattr(bug_reports.config, "JIRA_BUG_REPORTS_ENABLED", True)
    monkeypatch.setattr(tool_executor, "ComposioToolExecutor", lambda db: composio)
    req = bug_reports.BugReportRequest(title="Broken", description="It broke", screenshot_base64=screenshot)
    return asyncio.run(bug_reports.create_bug_report(req=req, ctx=SimpleNamespace(workspace_id="ws"), db=None))


def test_the_screenshot_is_attached_to_the_new_issue(monkeypatch):
    composio = _Composio()

    answer = _report(monkeypatch, composio, PASTED)

    assert composio.calls == [("JIRA_ADD_ATTACHMENT", "BUG-7", "screenshot.png", PNG, ("file_to_upload",))]
    assert answer.model_dump() == {"success": True, "jira_key": "BUG-7", "message": "Bug report created: BUG-7",
                                   "jira_url": "https://jira.example.com/browse/BUG-7", "screenshot_attached": True}


@pytest.mark.parametrize("attached", [{"success": False, "error": "refused"}, RuntimeError("timed out")])
def test_a_report_stays_filed_when_its_screenshot_cannot_be_attached(monkeypatch, attached):
    answer = _report(monkeypatch, _Composio(attached), PASTED)

    assert (answer.success, answer.jira_key, answer.screenshot_attached) == (True, "BUG-7", False)
    assert answer.message == "Bug report created: BUG-7. The screenshot could not be attached."


def test_a_report_without_a_screenshot_attaches_nothing(monkeypatch):
    composio = _Composio()

    answer = _report(monkeypatch, composio, None)

    assert (answer.message, answer.screenshot_attached) == ("Bug report created: BUG-7", None)
    assert composio.calls == []


@pytest.mark.parametrize("pasted", [
    "data:image/png;base64,not base64!",
    "data:text/html;base64," + base64.b64encode(b"<html></html>").decode("ascii"),
    "data:image/png;base64," + base64.b64encode(PNG + b"0" * bug_report_screenshot.MAX_SCREENSHOT_BYTES).decode("ascii"),
], ids=["not base64", "not a picture", "too large"])
def test_what_is_not_a_picture_of_a_fair_size_is_not_attached(pasted):
    assert bug_report_screenshot.read_screenshot(pasted) is None
