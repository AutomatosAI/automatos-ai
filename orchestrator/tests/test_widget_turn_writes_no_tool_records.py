"""A website widget visitor's turn stores no tool outcome and writes no tool-gap row (F154).

Both records are written from the tool executor's ``finally`` block, outside the chat service's
step after the answer, so each holds the rule itself. Any other turn writes them as before.
"""
import asyncio
import importlib.util
import os
import sys
from pathlib import Path

import pytest

ORCH_ROOT = Path(__file__).resolve().parent.parent
if str(ORCH_ROOT) not in sys.path:
    sys.path.insert(0, str(ORCH_ROOT))

for _k, _v in {
    "POSTGRES_USER": "test", "POSTGRES_PASSWORD": "test",
    "POSTGRES_HOST": "localhost", "POSTGRES_PORT": "5432", "POSTGRES_DB": "test",
}.items():
    os.environ.setdefault(_k, _v)

from core.security.surface import WIDGET, turn_surface  # noqa: E402
from modules.memory import tool_outcome_capture as toc  # noqa: E402


def _leaf_load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Leaf-loaded like the gap-signal tests: the package __init__ above it is heavy.
telemetry = _leaf_load("telemetry_widget_turn", ORCH_ROOT / "modules" / "tools" / "execution" / "telemetry.py")

FAILED_CALL = dict(
    tool_name="SLACK_SEND_MESSAGE",
    parameters={"action": "SLACK_SEND_MESSAGE", "app_name": "slack"},
    result={"success": False, "error": "not_in_channel"},
    workspace_id="ws1",
    agent_id=3,
)
NOTABLE_SUCCESS = dict(
    tool_name="SLACK_SEND_MESSAGE",
    parameters={"action": "SLACK_SEND_MESSAGE", "app_name": "slack"},
    result={"success": True, "data": {"ok": True, "channel": "C1", "ts": "1.2"}},
    workspace_id="ws1",
    agent_id=3,
)


@pytest.fixture(autouse=True)
def _clear_dedup():
    toc._SEEN_HASHES.clear()
    yield
    toc._SEEN_HASHES.clear()


class _FakeService:
    def __init__(self):
        self.calls = []

    async def store_two_tier(self, **kwargs):
        self.calls.append(kwargs)
        return [("global", {"success": True})]


@pytest.fixture
def service(monkeypatch):
    svc = _FakeService()
    monkeypatch.setattr("modules.memory.unified_memory_service.get_unified_memory_service", lambda: svc)
    return svc


async def _capture(call, *, widget):
    if widget:
        with turn_surface(WIDGET, ("chat",), None):
            task = toc.capture_tool_outcome(**call)
    else:
        task = toc.capture_tool_outcome(**call)
    if task is not None:
        await task
    return task


@pytest.mark.asyncio
async def test_a_visitors_failed_tool_call_stores_no_outcome(service):
    assert await _capture(FAILED_CALL, widget=True) is None
    assert service.calls == []


@pytest.mark.asyncio
async def test_a_visitors_notable_success_stores_no_outcome(service):
    assert toc.build_tool_outcome(**{k: v for k, v in NOTABLE_SUCCESS.items() if k != "agent_id"}) is not None
    assert await _capture(NOTABLE_SUCCESS, widget=True) is None
    assert service.calls == []


@pytest.mark.asyncio
async def test_a_visitors_turn_marks_no_outcome_as_seen(service):
    await _capture(FAILED_CALL, widget=True)
    await _capture(FAILED_CALL, widget=False)
    assert len(service.calls) == 1


@pytest.mark.asyncio
async def test_another_turns_failed_tool_call_still_stores_its_outcome(service):
    assert await _capture(FAILED_CALL, widget=False) is not None
    assert len(service.calls) == 1


@pytest.mark.asyncio
async def test_another_turns_notable_success_still_stores_its_outcome(service):
    assert await _capture(NOTABLE_SUCCESS, widget=False) is not None
    assert len(service.calls) == 1


@pytest.fixture
def gap_writes(monkeypatch):
    written = []

    async def record(**kwargs):
        written.append(kwargs)

    monkeypatch.setattr(telemetry, "write_tool_gap", record)
    return written


async def _fire_gap(*, widget):
    kwargs = dict(query="find a tool", workspace_id=None, agent_id=3, gap_source="find_tools")
    if widget:
        with turn_surface(WIDGET, ("chat",), None):
            telemetry.fire_tool_gap(**kwargs)
    else:
        telemetry.fire_tool_gap(**kwargs)
    await asyncio.sleep(0)
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_a_visitors_turn_writes_no_tool_gap_row(gap_writes):
    await _fire_gap(widget=True)
    assert gap_writes == []


@pytest.mark.asyncio
async def test_another_turn_still_writes_its_tool_gap_row(gap_writes):
    await _fire_gap(widget=False)
    assert [w["gap_source"] for w in gap_writes] == ["find_tools"]
