"""Coding-agent instruction snippet command (PRD-302 US-302-13)."""
from __future__ import annotations

import click

AGENT_GUIDE_TEXT = """\
# Automatos CLI
Drive an Automatos workspace via server-key MCP (`AUTOMATOS_URL` + `AUTOMATOS_API_KEY`, or profile; never pass keys in argv). Always use `--json` (or `-q` for IDs); diagnostics go to stderr.

## Commands
- Discover: `automatos find "<intent>" --json`
- Schema: `automatos actions describe <action> --json`
- Call any action: `automatos call <action> -p k=v -p k:=<json> --json`
- Curated: `tasks`, `approvals`, `agents`, `chat`, `playbooks`, `missions`, `docs`, `deliverables`, `memory`, `dashboards`

## Exit codes
- `0` ok | `1` action/scope error | `2` auth/usage
- `3` waiting on human approval (`approval_id` in stdout -> `automatos approvals wait <id> --json` or `--wait`)
- `4`/`5`/`6` denied/revoked, expired, wait timeout
- `7` transient (`chat` exit `1`/`7`/`8`: reuse `--idempotency-key` only to replay a finished turn; failed/>15m reruns; wait if still running)
- `8` output truncated at 40k chars (narrow filters or `--raw`) | `130` interrupted
"""


@click.command("agent-guide", help="Print a concise (<= 250 tokens) instruction block for CLAUDE.md / AGENTS.md.")
def agent_guide_cmd() -> None:
    click.echo(AGENT_GUIDE_TEXT, nl=False)


__all__ = ["AGENT_GUIDE_TEXT", "agent_guide_cmd"]
