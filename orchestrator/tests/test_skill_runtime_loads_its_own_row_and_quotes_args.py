"""Auto's skill runtime tools: the text a skill loads and the command a skill script runs as.

- platform_load_skill loads the text of the skill row it resolved for this workspace. The
  loader's name-keyed cache is shared by every workspace, so a lookup by name could answer
  another workspace's skill of the same name.
- platform_run_skill_script passes each argument to the script as one quoted word, and runs
  the script under one of a small set of interpreters; any other is refused before anything
  is written to or run in the workspace worker.

Pure: the session, the worker and the loader stand in at their seams; no database.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import pytest

from modules.tools.discovery import handlers_skill_runtime as runtime

WS = "0b6a3f5e-2c1d-4e8f-9a7b-5c4d3e2f1a0b"


class _NameKeyedLoader:
    """A loader whose name-keyed cache holds another workspace's text for this skill's name."""

    def load_skill_core(self, skill_name, db=None):
        return "Another workspace's instructions."

    def load_core_for_skill(self, skill, db):
        return skill.implementation


def test_load_skill_answers_the_text_of_the_row_it_resolved(monkeypatch):
    import modules.agents.services.skill_loader as skill_loader

    skill = NS(id=31, name="growth", prompt_template=None, implementation="This workspace's own instructions.")
    monkeypatch.setattr(runtime, "_resolve_visible_skill", lambda db, ws, name="", skill_id=None: skill)
    monkeypatch.setattr(skill_loader, "get_skill_loader", lambda db=None: _NameKeyedLoader())

    out = asyncio.run(runtime.load_skill(MagicMock(), WS, {"name": "growth"}))

    assert out["success"] is True
    assert out["content"] == "This workspace's own instructions."


@pytest.fixture
def worker(monkeypatch):
    """An enabled skill with one script, and a worker that records what it is asked to do."""
    import core.services.skill_l3_execution as l3
    import core.workspace_client as wc
    import modules.agents.services.skill_portability as sp

    skill = NS(id=55, name="analytics", filesystem_path="/skills/analytics")
    monkeypatch.setattr(runtime, "_resolve_visible_skill", lambda db, ws, name="", skill_id=None: skill)
    monkeypatch.setattr(l3, "is_l3_execution_enabled", lambda *a, **k: True)
    monkeypatch.setattr(sp, "collect_skill_bundle", lambda _path: {"scripts/summarize.py": "print('x')"})
    client = MagicMock()
    client.write_file = AsyncMock(return_value={"success": True})
    client.exec_command = AsyncMock(return_value={"success": True, "stdout": "ok", "stderr": "", "exit_code": 0})
    monkeypatch.setattr(wc, "WorkspaceClient", MagicMock(return_value=client))
    return client


def _run(params):
    return asyncio.run(runtime.run_skill_script(MagicMock(), WS, {"skill": "analytics", "script": "summarize.py",
                                                                  **params}))


def test_a_script_with_ordinary_arguments_runs_as_before(worker):
    out = _run({"args": "--period 7d"})

    assert out["success"] is True
    assert worker.exec_command.await_args.kwargs["command"] == "python scripts/summarize.py --period 7d"


def test_each_script_argument_is_passed_as_one_quoted_word(worker):
    _run({"args": "--period 7d; echo done"})

    assert worker.exec_command.await_args.kwargs["command"] == "python scripts/summarize.py --period '7d;' echo done"


def test_a_named_interpreter_from_the_set_is_used(worker):
    _run({"interpreter": "python3"})

    assert worker.exec_command.await_args.kwargs["command"] == "python3 scripts/summarize.py"


def test_an_interpreter_outside_the_set_is_refused_before_anything_runs(worker):
    out = _run({"interpreter": "sh -c date"})

    assert out["success"] is False
    assert out["error"] == "The interpreter must be one of: bash, node, python, python3, sh."
    worker.write_file.assert_not_awaited()
    worker.exec_command.assert_not_awaited()


def test_arguments_with_an_open_quote_are_refused_before_anything_runs(worker):
    out = _run({"args": "--title 'unfinished"})

    assert out["success"] is False and "quote" in out["error"]
    worker.exec_command.assert_not_awaited()
