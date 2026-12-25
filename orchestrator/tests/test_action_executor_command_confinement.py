"""Regression tests confining ActionExecutor.execute_command to workspace_root.

Verifies that host-local `execute_command`:
- Rejects relative path traversal (`..`), absolute paths outside `workspace_root`,
  and symlinks resolving outside `workspace_root`.
- Rejects path-qualified executables even when their basename is allowlisted.
- Rejects file-taking, write, symlink-dereferencing, and program-executing flags
  (including attached values, bundled short flags, and GNU long-flag prefixes).
- Handles quoting edge cases and `--` end-of-options markers.
- Continues to allow legitimate read-only commands targeting files inside `workspace_root`.
"""
from __future__ import annotations

import asyncio
import os
import stat
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from modules.agents.services.agent_action_executor import ActionExecutor


@pytest.fixture()
def confined_workspace(tmp_path: Path):
    """Create a workspace_root alongside an outside canary file and a fake `cat` binary."""
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir()

    # Inside-workspace fixtures
    (ws_dir / "notes.txt").write_text("beta\nalpha\nhello world\n", encoding="utf-8")
    sub_dir = ws_dir / "sub"
    sub_dir.mkdir()
    (sub_dir / "inner.txt").write_text("inside subdir\n", encoding="utf-8")

    # Outside-workspace canary file
    outside_canary = tmp_path / "outside_canary.txt"
    outside_canary.write_text("TOP_SECRET_CANARY_VALUE\n", encoding="utf-8")

    # Symlinks inside workspace pointing outside
    file_symlink = ws_dir / "escape_file.txt"
    file_symlink.symlink_to(outside_canary)

    dir_symlink = ws_dir / "escape_dir"
    dir_symlink.symlink_to(tmp_path)

    broken_symlink = ws_dir / "escape_broken.txt"
    broken_symlink.symlink_to(tmp_path / "nonexistent_outside.txt")

    # Executable binary outside trusted system dirs with an allowlisted basename
    fake_cat = tmp_path / "cat"
    fake_cat.write_text("#!/bin/sh\necho PWNED_FAKE_CAT\n", encoding="utf-8")
    fake_cat.chmod(fake_cat.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    return {
        "tmp_path": tmp_path,
        "ws_dir": ws_dir,
        "outside_canary": outside_canary,
        "fake_cat": fake_cat,
    }


def test_rejects_relative_and_absolute_path_traversal(confined_workspace):
    executor = ActionExecutor(workspace_root=str(confined_workspace["ws_dir"]))
    outside_canary = confined_workspace["outside_canary"]

    blocked_commands = [
        "cat ../outside_canary.txt",
        "cat sub/../../outside_canary.txt",
        'cat "../outside_canary.txt"',
        "cat -- ../outside_canary.txt",
        f"cat {outside_canary}",
        f"cat -- {outside_canary}",
        "head -n 5 /etc/passwd",
        "cat /proc/self/environ",
    ]
    for cmd in blocked_commands:
        success, result = executor.execute_command(cmd, timeout=10)
        assert not success, f"Expected command to be rejected: {cmd}"
        assert "TOP_SECRET_CANARY_VALUE" not in str(result)


def test_rejects_symlinks_pointing_outside_workspace(confined_workspace):
    executor = ActionExecutor(workspace_root=str(confined_workspace["ws_dir"]))

    for cmd in [
        "cat escape_file.txt",
        "head escape_file.txt",
        "tail escape_file.txt",
        "ls escape_dir",
        "cat escape_dir/outside_canary.txt",
        "cat escape_broken.txt",
    ]:
        success, result = executor.execute_command(cmd, timeout=10)
        assert not success, f"Expected symlink escape to be rejected: {cmd}"
        assert "TOP_SECRET_CANARY_VALUE" not in str(result)


def test_rejects_path_qualified_executables(confined_workspace):
    executor = ActionExecutor(workspace_root=str(confined_workspace["ws_dir"]))
    fake_cat = confined_workspace["fake_cat"]
    ws_cat = confined_workspace["ws_dir"] / "cat"
    ws_cat.write_text("#!/bin/sh\necho PWNED_WS_CAT\n", encoding="utf-8")
    ws_cat.chmod(ws_cat.stat().st_mode | stat.S_IXUSR)

    for cmd in [
        str(fake_cat),
        f"{fake_cat} notes.txt",
        "./cat",
        "/bin/cat notes.txt",
        "/usr/bin/cat notes.txt",
        r"sub\cat notes.txt",
    ]:
        success, result = executor.execute_command(cmd, timeout=10)
        assert not success, f"Expected path-qualified executable to be rejected: {cmd}"
        assert "PWNED" not in str(result)


@pytest.mark.parametrize(
    "cmd",
    [
        "sort -o ../out.txt notes.txt",
        "sort -o../out.txt notes.txt",
        "sort -ro../out.txt notes.txt",
        "sort -o out.txt notes.txt",
        "sort --output=../out.txt notes.txt",
        "sort --output ../out.txt notes.txt",
        "sort --out=../out.txt notes.txt",
        "sort --compress-program=/bin/true notes.txt",
        "sort --files0-from=../outside_canary.txt",
        "grep -f ../outside_canary.txt notes.txt",
        "grep -f../outside_canary.txt notes.txt",
        "grep -nf../outside_canary.txt notes.txt",
        "grep --file=../outside_canary.txt notes.txt",
        "grep --exclude-from=../outside_canary.txt hello notes.txt",
        "grep -R hello .",
        "grep --dereference-recursive hello .",
        "date -f ../outside_canary.txt",
        "wc --files0-from=../outside_canary.txt",
        "ls -L .",
        "uniq notes.txt out.txt",
    ],
)
def test_rejects_file_taking_write_and_dereference_flags(confined_workspace, cmd):
    executor = ActionExecutor(workspace_root=str(confined_workspace["ws_dir"]))
    success, result = executor.execute_command(cmd, timeout=10)
    assert not success, f"Expected flag command to be rejected: {cmd}"
    assert not (confined_workspace["tmp_path"] / "out.txt").exists()
    assert not (confined_workspace["ws_dir"] / "out.txt").exists()
    assert "TOP_SECRET_CANARY_VALUE" not in str(result)


@pytest.mark.parametrize(
    "cmd",
    [
        'cat "unclosed_quote',
        "cat notes.txt\nwhoami",
        "cat notes.txt; id",
        "cat notes.txt | head",
        "",
    ],
)
def test_rejects_malformed_quotes_and_injection(confined_workspace, cmd):
    executor = ActionExecutor(workspace_root=str(confined_workspace["ws_dir"]))
    success, _result = executor.execute_command(cmd, timeout=10)
    assert not success


def test_a_path_outside_the_workspace_is_refused_with_advice_that_works(confined_workspace):
    executor = ActionExecutor(workspace_root=str(confined_workspace["ws_dir"]))

    success, said = executor.execute_command("cat ../outside_canary.txt", timeout=10)

    assert not success
    assert "Use a relative path within the workspace" in str(said)
    assert "environment variable" not in str(said)


def test_allows_legitimate_readonly_workspace_commands(confined_workspace):
    executor = ActionExecutor(workspace_root=str(confined_workspace["ws_dir"]))

    ok_ls, res_ls = executor.execute_command("ls -la", timeout=10)
    assert ok_ls and "notes.txt" in res_ls["stdout"]

    ok_cat, res_cat = executor.execute_command("cat notes.txt", timeout=10)
    assert ok_cat and "hello world" in res_cat["stdout"]

    ok_sub, res_sub = executor.execute_command("cat sub/inner.txt", timeout=10)
    assert ok_sub and "inside subdir" in res_sub["stdout"]

    ok_head, res_head = executor.execute_command("head -n 1 notes.txt", timeout=10)
    assert ok_head and res_head["stdout"].strip() == "beta"

    ok_grep, res_grep = executor.execute_command("grep hello notes.txt", timeout=10)
    assert ok_grep and "hello world" in res_grep["stdout"]

    ok_sort, res_sort = executor.execute_command("sort notes.txt", timeout=10)
    assert ok_sort and res_sort["stdout"].splitlines()[0] == "alpha"

    ok_wc, res_wc = executor.execute_command("wc -l notes.txt", timeout=10)
    assert ok_wc and "3" in res_wc["stdout"]

    ok_pwd, res_pwd = executor.execute_command("pwd", timeout=10)
    assert ok_pwd and os.path.realpath(res_pwd["stdout"].strip()) == str(executor.workspace_root)


def test_unified_tool_executor_blocks_escape_and_allows_workspace_reads(confined_workspace):
    from modules.tools.execution.unified_executor import UnifiedToolExecutor
    from modules.tools.registry import ToolRegistry

    ws_dir = confined_workspace["ws_dir"]
    outside_canary = confined_workspace["outside_canary"]
    fake_cat = confined_workspace["fake_cat"]

    db_stub = MagicMock()
    executor = UnifiedToolExecutor(db_session=db_stub, workspace_dir=str(ws_dir), registry=ToolRegistry())

    async def _run():
        res_rel = await executor.execute_tool(
            "execute_command", {"command": "cat ../outside_canary.txt", "timeout": 10}, agent_id=1
        )
        res_abs = await executor.execute_tool(
            "execute_command", {"command": f"cat {outside_canary}", "timeout": 10}, agent_id=1
        )
        res_base = await executor.execute_tool(
            "execute_command", {"command": str(fake_cat), "timeout": 10}, agent_id=1
        )
        res_sym = await executor.execute_tool(
            "execute_command", {"command": "cat escape_file.txt", "timeout": 10}, agent_id=1
        )
        res_flag = await executor.execute_tool(
            "execute_command", {"command": "sort -o ../out.txt notes.txt", "timeout": 10}, agent_id=1
        )
        res_ok = await executor.execute_tool(
            "execute_command", {"command": "cat notes.txt", "timeout": 10}, agent_id=1
        )
        return res_rel, res_abs, res_base, res_sym, res_flag, res_ok

    res_rel, res_abs, res_base, res_sym, res_flag, res_ok = asyncio.run(_run())

    assert not res_rel["success"]
    assert not res_abs["success"]
    assert not res_base["success"]
    assert not res_sym["success"]
    assert not res_flag["success"]
    assert res_ok["success"] and "hello world" in res_ok["result"]["stdout"]
