"""Wave 4 tests: agent-guide token budget and runbook CLI command/flag verification (PRD-302 US-302-13)."""
from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import List, Set, Tuple

import click
from click.testing import CliRunner

from automatos_cli.commands.guide import AGENT_GUIDE_TEXT
from automatos_cli.main import cli

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNBOOK_PATH = REPO_ROOT / "docs" / "runbooks" / "automatos-cli.md"
MAX_GUIDE_TOKENS = 250


def _extract_automatos_invocations(markdown: str) -> List[List[str]]:
    """Extract every `automatos ...` command shown in fenced shell/yaml blocks of the runbook."""
    invocations: List[List[str]] = []
    in_fence = False
    buf = ""
    for raw_line in markdown.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            buf = ""
            continue
        if not in_fence or not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            buf += stripped[:-1] + " "
            continue
        full_line = (buf + stripped).strip()
        buf = ""
        # Match direct `automatos ...`, `VAR=$(automatos ...)`, `... | automatos ...`, or `uvx --from automatos-cli automatos ...`.
        match = re.search(
            r"(?:^|\$\(|\|\s*|uvx\s+--from\s+automatos-cli\s+)automatos(?:\s+(.*?))?(?:\s*\)\s*(?:\|\|.*)?|$)",
            full_line,
        )
        if not match:
            continue
        rest = (match.group(1) or "").strip()
        try:
            tokens = shlex.split(rest)
        except ValueError:
            tokens = rest.split()
        invocations.append(tokens)
    return invocations


def _allowed_flags_for(command: click.Command) -> Set[str]:
    flags: Set[str] = {"-h", "--help"}
    for param in command.params:
        if isinstance(param, click.Option):
            flags.update(param.opts)
            flags.update(param.secondary_opts)
    return flags


def _resolve_invocation(tokens: List[str]) -> Tuple[List[str], click.Command, List[str]]:
    """Walk Click command tree for ``tokens`` and return (cmd_path, leaf_cmd, option_tokens)."""
    cmd_path: List[str] = []
    current: click.Command = cli
    idx = 0
    while idx < len(tokens) and isinstance(current, click.Group):
        tok = tokens[idx]
        if tok.startswith("-"):
            break
        assert tok in current.commands, f"Unknown command/subcommand '{tok}' in: automatos {' '.join(tokens)}"
        cmd_path.append(tok)
        current = current.commands[tok]
        idx += 1
    if tokens and not tokens[0].startswith("-"):
        assert not isinstance(current, click.Group), (
            f"Runbook invocation stopped at group without valid subcommand: automatos {' '.join(tokens)}"
        )
    rest = tokens[idx:]
    option_tokens = [t.split("=", 1)[0] for t in rest if t.startswith("-") and t != "-"]
    return cmd_path, current, option_tokens


def test_agent_guide_outputs_within_250_estimated_tokens():
    runner = CliRunner()
    res = runner.invoke(cli, ["agent-guide"])
    assert res.exit_code == 0
    assert res.stdout == AGENT_GUIDE_TEXT
    assert len(res.stdout) / 4 <= MAX_GUIDE_TOKENS
    assert len(res.stdout.encode("utf-8")) / 4 <= MAX_GUIDE_TOKENS
    for required in ("automatos find", "automatos actions describe", "automatos call", "--json", "`3`", "`8`"):
        assert required in res.stdout


def test_every_runbook_automatos_command_and_flag_resolves_against_live_cli():
    assert RUNBOOK_PATH.exists(), f"Missing runbook: {RUNBOOK_PATH}"
    invocations = _extract_automatos_invocations(RUNBOOK_PATH.read_text(encoding="utf-8"))
    assert len(invocations) >= 15, f"Expected >= 15 documented commands, found {len(invocations)}"

    runner = CliRunner()
    checked_paths: Set[Tuple[str, ...]] = set()
    root_flags = _allowed_flags_for(cli)
    for tokens in invocations:
        cmd_path, leaf_cmd, opt_tokens = _resolve_invocation(tokens)
        valid_flags = root_flags | _allowed_flags_for(leaf_cmd)
        for opt in opt_tokens:
            assert opt in valid_flags, f"Unknown flag '{opt}' in runbook command: automatos {' '.join(tokens)}"
        key = tuple(cmd_path)
        if key not in checked_paths:
            checked_paths.add(key)
            res = runner.invoke(cli, [*cmd_path, "--help"])
            assert res.exit_code == 0, f"`automatos {' '.join(cmd_path)} --help` failed: {res.output}"
    assert ("agent-guide",) in checked_paths
    assert ("approvals", "wait") in checked_paths
    assert ("tasks", "create") in checked_paths
