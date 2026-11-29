"""A session's launch config — the CLI's settings and the Automatos tools file with
its per-ticket token — is the host's, not the session's.

The session folder is granted to the session (its ticket, what it writes there),
so anything the host keeps in it is readable and editable by the session's own
tools. The launch config lives in a host-only folder under the host's state
instead, where every guard on that state already holds: the file tools, a named
path on a Bash line, a glob, a recursive search (Copilot's sandbox:
test_copilot_adapter.py).
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from automatos_cli_host import policy
from automatos_cli_host.adapters.base import LaunchContext, ToolClass, ToolIntent
from automatos_cli_host.adapters.claude import ClaudeAdapter
from automatos_cli_host.presets import CLAUDE
from automatos_cli_host.session import Session
from automatos_cli_host.session_files import CREDENTIAL_SESSION_FILES, host_config_dir, session_deliverables

TOOLS = {"names": ["board_summary"], "url": "http://127.0.0.1:8000/api/v1/session-tools/mcp", "token": "tok-ticket"}


@pytest.fixture
def layout(tmp_path):
    state = tmp_path / "state"
    session_dir = state / "sessions" / "42"
    session_dir.mkdir(parents=True)
    (session_dir / "ticket.md").write_text("# ticket\n")
    workdir = tmp_path / "ws" / "repo"
    workdir.mkdir(parents=True)
    return NS(state=state, session_dir=session_dir, workdir=workdir)


def _launch(layout) -> LaunchContext:
    sdir = layout.session_dir
    return LaunchContext(cwd=layout.workdir, session_dir=sdir, ticket_path=sdir / "ticket.md",
                         system_prompt_path=sdir / "system_prompt.md", task_id="42", session_id="sid",
                         state_dir=layout.state, session_tools=TOOLS, extra_dirs=(sdir,))


def _gate(layout) -> policy.PolicyContext:
    """The gate as ``Session._set_policy`` builds it: the session folder granted,
    the host's state off limits."""
    return policy.PolicyContext(cwd=layout.workdir, extra_dirs=(layout.session_dir,), off_limits=(layout.state,))


def _claude_files(layout):
    adapter = ClaudeAdapter(CLAUDE)
    args = adapter.launch_args(_launch(layout), adapter.prepare(_launch(layout)))
    return Path(args[args.index("--settings") + 1]), Path(args[args.index("--mcp-config") + 1])


def test_claude_writes_its_settings_and_the_token_outside_the_session_folder(layout):
    settings, mcp = _claude_files(layout)
    assert settings.parent == mcp.parent == host_config_dir(layout.session_dir)
    assert "tok-ticket" in mcp.read_text()
    assert {p.name for p in layout.session_dir.iterdir()} == {"ticket.md"}     # nothing of the host's but the ticket
    assert not any("tok-ticket" in p.read_text() for p in layout.session_dir.rglob("*") if p.is_file())


@pytest.mark.parametrize("cls,tool", [(ToolClass.FILE_READ, "Read"), (ToolClass.FILE_WRITE, "Edit")])
def test_the_file_tools_never_reach_the_launch_config(layout, cls, tool):
    settings, mcp = _claude_files(layout)
    for path in (settings, mcp):
        decision = policy.decide(ToolIntent(tool=tool, cls=cls, paths=(str(path),)), _gate(layout))
        assert decision.behavior == "deny", (tool, path.name, decision)


def test_a_symlink_in_the_session_folder_does_not_reach_it_either(layout):
    _, mcp = _claude_files(layout)
    link = layout.session_dir / "notes.json"
    link.symlink_to(mcp)
    decision = policy.decide(ToolIntent(tool="Read", cls=ToolClass.FILE_READ, paths=(str(link),)), _gate(layout))
    assert decision.behavior == "deny", decision


def test_bash_never_reaches_the_launch_config(layout):
    _, mcp = _claude_files(layout)
    sessions = layout.session_dir.parent
    lines = (
        f"cat {mcp}",
        f"cd {layout.session_dir} && cat ../.host-config/42/mcp.json",
        f"cat {sessions}/.host-config/*/mcp.json",
        f"grep -r tok- {sessions}",
        f"cp {mcp} {layout.session_dir}/copy.json",
    )
    for line in lines:
        assert policy.decide_bash(line, _gate(layout)).behavior == "deny", line


def test_the_session_still_reads_its_own_ticket(layout):
    _claude_files(layout)
    ticket = layout.session_dir / "ticket.md"
    read = policy.decide(ToolIntent(tool="Read", cls=ToolClass.FILE_READ, paths=(str(ticket),)), _gate(layout))
    assert read.behavior == "allow", read
    assert policy.decide_bash(f"cat {ticket}", _gate(layout)).behavior != "deny"


def test_a_copy_of_the_launch_config_is_never_a_deliverable(layout):
    """Content decides, not the name or the folder: a launch file the session
    somehow copied into its own folder is still the host's, never landed."""
    settings, mcp = _claude_files(layout)
    (layout.session_dir / "leak.json").write_bytes(mcp.read_bytes())
    (layout.session_dir / "hooks.json").write_bytes(settings.read_bytes())
    (layout.session_dir / "note.md").write_text("a real deliverable\n")
    written = [str(layout.session_dir / n) for n in ("leak.json", "hooks.json", "note.md")]
    found = session_deliverables(written, layout.session_dir, layout.workdir)
    assert [str(p) for p in found] == ["note.md"]


def test_the_turn_end_shreds_the_token_from_the_host_only_folder(layout):
    _, mcp = _claude_files(layout)
    session = Session.__new__(Session)
    session.session_dir, session.task_id = layout.session_dir, "42"
    session._github = NS(discard=lambda: None)
    session._shred_session_credentials()
    assert not mcp.exists()
    assert not any((host_config_dir(layout.session_dir) / name).exists() for name in CREDENTIAL_SESSION_FILES)

