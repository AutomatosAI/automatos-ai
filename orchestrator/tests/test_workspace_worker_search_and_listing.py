"""Workspace search finds what is there or says why it could not, and one bad link hides no folder."""
from __future__ import annotations

import shlex
import uuid

import pytest

from tests.helpers_workspace_worker import answer, worker_server

SOURCE = (
    "mount the disk\nchange the passwd\n# TODO tidy\n# FIXME later\na|b\nrun `date`\n"
    "def handle_login(self):\nprint(\nitems[0]\n"
)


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
    ("^def handle_[a-z]+", [7]),
    ("def handle_login(self)", [7]),   # a group to a regular expression, which finds "loginself"
    ("print(", [8]),                   # a pattern grep refuses
    ("items[0]", [9]),
    ("[", [9]),
    ("handle_logout(self)", []),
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
        no_folder = await answer(await http.get(search, params={"pattern": "mount", "path": "gone"}))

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


@pytest.mark.parametrize("pattern, first, flags", [
    ("run(x)", {"exit_code": 1, "stdout": ""}, ["-rnsE", "-rnsF"]),
    ("print(", {"exit_code": 2, "stdout": "", "stderr": "grep: Unmatched ("}, ["-rnsE", "-rnsF"]),
    ("run(x)", {"exit_code": 0, "stdout": "./a.py:1:runx\n"}, ["-rnsE"]),
    ("run|walk", {"exit_code": 1, "stdout": ""}, ["-rnsE"]),
    ("run(x)", {"exit_code": -1, "stdout": "", "timed_out": True}, ["-rnsE"]),
    ("run(x)", {"exit_code": -1, "error": "no runner", "sandbox_unavailable": True}, ["-rnsE"]),
])
@pytest.mark.asyncio
async def test_only_a_pattern_that_found_nothing_is_searched_for_again_as_plain_text(
    monkeypatch, tmp_path, pattern, first, flags,
):
    from tests.helpers_workspace_worker import load_worker_main

    load_worker_main(monkeypatch, tmp_path)
    import file_search

    plain = {"exit_code": 0, "stdout": "./a.py:2:as it is written\n"}
    answers, ran = [first, plain], []

    async def run(command):
        ran.append(shlex.split(command))
        return answers[len(ran) - 1]

    result = await file_search.search(run, pattern, "*.py")

    assert ran == [["grep", flag, "--include=*.py", "--", pattern, "."] for flag in flags]
    assert result is answers[len(flags) - 1]


@pytest.mark.parametrize("pattern, first_exit, plain, kept", [
    ("def on(|def off(", 2, {"exit_code": 1, "stdout": ""}, "first"),
    ("on(.*", 2, {"exit_code": 2, "stdout": "", "stderr": ""}, "first"),
    ("def on(|def off(", 2, {"exit_code": 0, "stdout": "./a.md:1:def on(|def off(\n"}, "plain"),
    ("def on(|def off(", 2, {"exit_code": -1, "stdout": "", "timed_out": True}, "plain"),
    ("print(", 2, {"exit_code": 1, "stdout": ""}, "plain"),
    ("on(x)|off(x)", 1, {"exit_code": 1, "stdout": ""}, "plain"),
])
@pytest.mark.asyncio
async def test_a_refused_regular_expression_stays_refused_when_its_plain_text_is_not_there(
    monkeypatch, tmp_path, pattern, first_exit, plain, kept,
):
    from tests.helpers_workspace_worker import load_worker_main

    load_worker_main(monkeypatch, tmp_path)
    import file_search

    answers = {"-rnsE": {"exit_code": first_exit, "stdout": "", "stderr": "grep: Unmatched ("}, "-rnsF": plain}

    async def run(command):
        return answers[shlex.split(command)[1]]

    result = await file_search.search(run, pattern)

    assert result is (answers["-rnsE"] if kept == "first" else plain)


@pytest.mark.asyncio
async def test_a_faulty_choice_of_words_is_refused_and_not_answered_with_nothing(monkeypatch, tmp_path, workspace):
    async with worker_server(monkeypatch, tmp_path) as (base, http):
        status, body = await answer(await http.get(
            f"{base}/workspaces/{workspace}/files/grep",
            params={"pattern": "def handle_login(|def handle_logout(", "path": "src"}))

    assert status == 400 and "grep" in body["error"], body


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
