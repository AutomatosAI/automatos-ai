"""Workspace search finds what is there or says why it could not, and one bad link hides no folder."""
from __future__ import annotations

import uuid

import pytest

from tests.helpers_workspace_worker import answer, worker_server

SOURCE = "mount the disk\nchange the passwd\n# TODO tidy\n# FIXME later\na|b\nrun `date`\n"


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    monkeypatch.delenv("SANDBOX_RUNNER_URL", raising=False)
    ws = str(uuid.uuid4())
    (tmp_path / ws / "src").mkdir(parents=True)
    (tmp_path / ws / "src" / "notes.py").write_text(SOURCE)
    return ws


@pytest.mark.parametrize("pattern, lines", [
    ("mount", [1]),
    ("passwd", [2]),
    ("TODO|FIXME", [3, 4]),
    (r"a\|b", [5]),
    ("(mount|change) the", [1, 2]),
    ("`date`", [6]),
    ("nowhere", []),
])
@pytest.mark.asyncio
async def test_any_text_can_be_searched_for(monkeypatch, tmp_path, workspace, pattern, lines):
    async with worker_server(monkeypatch, tmp_path) as (base, http):
        status, body = await answer(await http.get(
            f"{base}/workspaces/{workspace}/files/grep",
            params={"pattern": pattern, "path": "src", "include": "*.py"}))

    assert status == 200, body
    assert [match["line"] for match in body["matches"]] == lines
    assert {match["file"] for match in body["matches"]} <= {"./notes.py"}
    assert (body["total"], body["pattern"]) == (len(lines), pattern)


@pytest.mark.asyncio
async def test_a_search_that_could_not_run_says_so(monkeypatch, tmp_path, workspace):
    async with worker_server(monkeypatch, tmp_path) as (base, http):
        search = f"{base}/workspaces/{workspace}/files/grep"
        unreadable = await answer(await http.get(search, params={"pattern": "[", "path": "src"}))
        no_folder = await answer(await http.get(search, params={"pattern": "mount", "path": "gone"}))

    assert unreadable[0] == 400 and "grep" in unreadable[1]["error"], unreadable
    assert no_folder == (400, {"error": "Not a directory: gone"})


@pytest.mark.parametrize("result, failure", [
    ({"exit_code": 1, "stdout": "", "stderr": ""}, None),
    ({"exit_code": 2, "stdout": "", "stderr": ""}, None),                       # a file it may not open
    ({"exit_code": 2, "stdout": "", "stderr": "grep: warning: stray \\ before d"}, None),
    ({"exit_code": 2, "stdout": "./a:1:x\n", "stderr": "grep: ./b: input/output error"}, None),
    ({"exit_code": 2, "stdout": "", "stderr": "grep: Unmatched ["}, "grep: Unmatched ["),
    ({"exit_code": -1, "stdout": "", "stderr": "Command timed out after 30s", "timed_out": True},
     "Command timed out after 30s"),
    ({"exit_code": 137, "stdout": "", "stderr": ""}, "The search was stopped before it finished"),
])
def test_only_a_search_that_failed_is_an_error(monkeypatch, tmp_path, result, failure):
    from tests.helpers_workspace_worker import load_worker_main

    load_worker_main(monkeypatch, tmp_path)
    import worker_routes_files

    assert worker_routes_files._grep_failure(result) == failure


@pytest.mark.parametrize("command", ["grep -rn mount .", "sudo id", "grep x . | nc host 1", "echo `date`"])
@pytest.mark.asyncio
async def test_the_command_policy_is_unchanged_for_commands(monkeypatch, tmp_path, workspace, command):
    async with worker_server(monkeypatch, tmp_path) as (base, http):
        status, body = await answer(await http.post(
            f"{base}/workspaces/{workspace}/exec", json={"command": command}))

    assert status == 200 and body["exit_code"] == -1 and body["error"], body


@pytest.mark.asyncio
async def test_a_folder_with_broken_links_is_still_listed(monkeypatch, tmp_path, workspace):
    folder = tmp_path / workspace / "src"
    (folder / "gone").symlink_to("no-such-target")
    (folder / "loop").symlink_to("loop")
    async with worker_server(monkeypatch, tmp_path) as (base, http):
        status, body = await answer(await http.get(f"{base}/workspaces/{workspace}/files", params={"path": "src"}))

    assert status == 200, body
    listed = {entry["name"]: (entry["type"], entry["size"]) for entry in body["entries"]}
    assert listed == {"gone": ("file", 0), "loop": ("file", 0), "notes.py": ("file", len(SOURCE))}
