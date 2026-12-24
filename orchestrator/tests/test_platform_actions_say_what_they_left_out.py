"""Platform actions accept good input, and say what did not happen or was left out.

* ``platform_submit_report``: the sections a caller requires are found under ``##`` and ``###`` headings,
  however the caller writes their names.
* Installing an agent whose plugin is refused: the plugin is reported failed, and is not assigned.
* ``platform_get_memory_stats``: a read as long as it may be is said as "or more", never as the total.
* ``platform_list_tools``: the connected apps first, the rest up to a cap, and how many are left out; its
  database reads run off the event loop.

Pure: the session, the memory service and the plugin installer stand in.
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

WS = uuid4()
REPORT = "# Week 40\n\n## Summary\nAll paid.\n\n### Next steps\nOrder beans."


# ── platform_submit_report ─────────────────────────────────────────────────────


@pytest.mark.parametrize("asked, missing", [
    (["Summary", "Next steps"], []),
    (["## Summary", "### Next steps"], []),
    ("Summary", []),
    (["Summary", "Risks"], ["Risks"]),
    (None, []),
])
def test_the_required_sections_are_found_under_their_headings(asked, missing):
    from modules.tools.discovery.handlers_reports import _check_required_sections, _section_names

    assert _check_required_sections(REPORT, _section_names(asked)) == missing


# ── an agent's plugins ─────────────────────────────────────────────────────────


def test_a_plugin_that_is_refused_is_reported_failed_and_not_assigned():
    from modules.tools.discovery.cascade_installer import CascadeResult, _cascade_plugins

    good, withdrawn = (NS(plugin=NS(name=name), plugin_id=uuid4(), priority=0) for name in ("Orders", "Inventory"))
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = None
    result = CascadeResult()

    async def install(_db, _ws, params):
        if params["plugin_id"] == str(withdrawn.plugin_id):
            return {"success": False, "error": "not approved"}
        return {"success": True}

    asyncio.run(_cascade_plugins(db, WS, NS(id=1, assigned_plugins=[withdrawn, good]), NS(id=2), result, install))

    assert [(d["name"], d["status"]) for d in result.installed_dependencies] == [("Inventory", "failed"), ("Orders", "installed")]
    assert [call.args[0].plugin_id for call in db.add.call_args_list] == [good.plugin_id]
    (warning,) = result.warnings
    assert "Inventory" in warning


# ── platform_get_memory_stats ──────────────────────────────────────────────────


def _memories(count, private_to=None):
    metadata = {"scope": "private", "owner": f"user:{private_to}"} if private_to else {"scope": "workspace"}
    return [{"memory": f"Fact {n}", "metadata": metadata} for n in range(count)]


def _stats(monkeypatch, workspace_rows, agent_rows):
    from modules.memory import unified_memory_service
    from modules.tools.discovery.handlers_workspace import get_memory_stats

    class _Service:
        is_durable_configured = True

        async def get_all_memories(self, workspace_id, agent_id=None, limit=20):
            return (workspace_rows if agent_id is None else agent_rows)[:limit]

    monkeypatch.setattr(unified_memory_service, "get_unified_memory_service", _Service)
    db = MagicMock()
    db.query.return_value.filter.return_value.all.return_value = [(5, "Analyst")]
    return asyncio.run(get_memory_stats(db, WS, {}))


def test_a_full_read_is_said_as_or_more(monkeypatch):
    stats = _stats(monkeypatch, _memories(450), _memories(3))

    assert (stats["global_memories"], stats["agent_memories"], stats["partial"]) == (200, 3, True)
    assert "Global memories: 200 or more" in stats["formatted"] and "Analyst: 3 memories" in stats["formatted"]


def test_a_full_read_is_told_before_what_the_reader_may_not_see_is_left_out(monkeypatch):
    stats = _stats(monkeypatch, _memories(2), _memories(20) + _memories(300, private_to=8))

    assert (stats["agent_memories"], stats["partial"]) == (20, True)
    assert "Analyst: 20 or more memories" in stats["formatted"] and "Global memories: 2\n" in stats["formatted"]


def test_a_short_read_is_the_whole_count(monkeypatch):
    stats = _stats(monkeypatch, _memories(12), _memories(3))

    assert stats["partial"] is False and "or more" not in stats["formatted"]


# ── platform_list_tools ────────────────────────────────────────────────────────


@pytest.fixture
def catalogue(monkeypatch):
    """130 apps, of which the last by name is connected; the thread each read ran on."""
    import core.composio.workspace_apps as workspace_apps

    apps = [NS(app_name=f"APP{n:03d}", display_name=f"App {n}", description="", action_count=1, categories=[])
            for n in range(130)]
    threads = []

    def read():
        threads.append(threading.get_ident())
        return apps

    db = MagicMock()
    db.query.return_value.order_by.return_value.all.side_effect = read
    monkeypatch.setattr(workspace_apps, "active_app_names", lambda _db, _ws: {"APP129"})
    return NS(db=db, threads=threads)


def _list(catalogue, **params):
    from modules.tools.discovery.handlers_tools_llms import list_tools

    return asyncio.run(list_tools(catalogue.db, WS, {"category": "composio", **params}))


def test_the_connected_apps_come_first_and_the_rest_are_counted_past_the_cap(catalogue):
    from modules.tools.discovery.handlers_tools_llms import MAX_LISTED_APPS

    answer = _list(catalogue)

    assert answer["success"] is True and answer["count"] == len(answer["tools"]) == MAX_LISTED_APPS
    assert (answer["tools"][0]["name"], answer["tools"][0]["connected"]) == ("APP129", True)
    assert answer["more_apps"] == 130 - MAX_LISTED_APPS and str(answer["more_apps"]) in answer["note"]


def test_a_search_or_connected_only_answer_that_leaves_nothing_out_says_nothing_more(catalogue):
    found, connected = _list(catalogue, search="app 12"), _list(catalogue, connected_only=True)

    assert [tool["name"] for tool in found["tools"]] == ["APP129", "APP012", *(f"APP{n}" for n in range(120, 129))]
    assert [tool["name"] for tool in connected["tools"]] == ["APP129"]
    assert "more_apps" not in found and "more_apps" not in connected


def test_the_catalogue_is_read_off_the_event_loop(catalogue):
    _list(catalogue)
    assert catalogue.threads and threading.get_ident() not in catalogue.threads
