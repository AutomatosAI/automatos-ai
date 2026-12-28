"""Coding-agent instruction snippet command (PRD-302 US-302-13)."""
from __future__ import annotations

import click

AGENT_GUIDE_TEXT = """\
# Automatos CLI
Drive an Automatos workspace via server-key MCP (`AUTOMATOS_URL` + `AUTOMATOS_API_KEY`, or profile; never pass keys in argv) or human auth (`auth login --user`: `connections`, `credentials`, `datasources`, `alerts`, `pdlc`). Use `--json` (`-q` for IDs); diagnostics to stderr.

## Commands
- Discover: `automatos find "<intent>" --json`
- Schema: `automatos actions describe <action> --json`
- Call: `automatos call <action> -p k=v -p k:=<json> --json`
- Curated: `tasks`, `approvals`, `agents`, `chat`, `playbooks`, `missions`, `docs`, `deliverables`, `memory`, `dashboards`, `pdlc`

## Exit codes
- `0` ok | `1` action/scope error | `2` auth/usage
- `3` waiting on approval (`approval_id` -> `automatos approvals wait <id> --json` or `--wait`)
- `4`/`5`/`6` denied/revoked, expired, timeout
- `7` transient (`chat` `1`/`7`/`8`: reuse `--idempotency-key` only to replay finished turn; failed/>15m reruns)
- `8` truncated at 40k chars (narrow filters or `--raw`) | `130` interrupted
"""


@click.command("agent-guide", help="Print a concise (<= 250 tokens) instruction block for CLAUDE.md / AGENTS.md.")
def agent_guide_cmd() -> None:
    click.echo(AGENT_GUIDE_TEXT, nl=False)


__all__ = ["AGENT_GUIDE_TEXT", "agent_guide_cmd"]
