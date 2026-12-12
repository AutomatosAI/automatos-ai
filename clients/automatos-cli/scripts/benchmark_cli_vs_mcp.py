"""PRD-302 US-302-14 — offline CLI-vs-MCP estimated token benchmark.

Runs offline in-process against ``orchestrator``'s live ``ActionRegistry``,
``services.mcp_server.catalogue.tools_for()``, and ``services.key_scope_choices``
(zero live server required), using the exact ``compact JSON bytes / 4`` estimation
methodology of ``orchestrator/scripts/mcp_tool_list_size.py`` (PRD-299 US-502).

Compares a canonical 5-turn developer workflow (board snapshot -> create task ->
search documents -> run playbook -> inspect approval) across:
  1. MCP default short list (schema bytes/turn x 5 turns)
  2. MCP ``?tools=all`` (schema bytes/turn x 5 turns)
  3. Automatos CLI + ``automatos agent-guide`` (guide bytes/turn x 5 turns + on-demand
     ``find`` / ``actions describe`` output for the workflow's actions)

Run from repository root:
    PYTHONPATH=orchestrator:clients/automatos-cli/src python3 clients/automatos-cli/scripts/benchmark_cli_vs_mcp.py
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _rel in ("orchestrator", "clients/automatos-cli/src"):
    _p = str(_REPO_ROOT / _rel)
    if _p not in sys.path:
        sys.path.insert(0, _p)

BYTES_PER_TOKEN = 4
WORKFLOW_TURNS = 5
# Canonical 5-turn developer workflow (PRD-302 §5.7):
# 1. board snapshot, 2. create task, 3. search documents, 4. run playbook, 5. inspect approval.
WORKFLOW_ACTIONS: Sequence[str] = (
    "platform_board_snapshot",
    "platform_create_task",
    "platform_search_documents",
    "platform_execute_playbook",
    "get_approval",
)


@dataclass(frozen=True)
class PresetBenchmark:
    """5-turn estimated schema/instruction token comparison for one key preset."""

    preset: str
    default_tools_count: int
    all_tools_count: int
    mcp_default_per_turn_tokens: int
    mcp_default_5_turns_tokens: int
    mcp_all_per_turn_tokens: int
    mcp_all_5_turns_tokens: int
    cli_guide_tokens: int
    cli_describe_tokens: int
    cli_curated_5_turns_tokens: int
    cli_with_describe_5_turns_tokens: int
    reduction_curated_vs_default_pct: float
    reduction_with_describe_vs_default_pct: float
    reduction_with_describe_vs_all_pct: float


def compact_bytes(value: Any) -> int:
    """UTF-8 byte length of compact JSON (matching orchestrator/scripts/mcp_tool_list_size.py)."""
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def function_schemas(tools: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Each MCP tool as the function schema given to a model."""
    return [
        {"name": tool["name"], "description": tool.get("description", ""), "parameters": tool.get("inputSchema", {})}
        for tool in tools
    ]


def _estimate_tokens(byte_count: int) -> int:
    return round(byte_count / BYTES_PER_TOKEN)


def _describe_payloads(tools_by_name: Mapping[str, Mapping[str, Any]], names: Sequence[str]) -> List[Dict[str, Any]]:
    """Exact JSON payloads returned by `automatos actions describe <name> --json` for available tools."""
    payloads: List[Dict[str, Any]] = []
    for name in names:
        tool = tools_by_name.get(name)
        if tool is not None:
            payloads.append(dict(tool))
    return payloads


def measure_preset(preset_id: str, scopes: Sequence[str]) -> PresetBenchmark:
    """Measure MCP default, MCP ?tools=all, and CLI+agent-guide for ``scopes`` across 5 turns."""
    from automatos_cli.commands.guide import AGENT_GUIDE_TEXT
    from services.mcp_server.catalogue import tools_for

    default_tools = tools_for(scopes, list_all=False)
    all_tools = tools_for(scopes, list_all=True)
    mcp_default_per_turn = _estimate_tokens(compact_bytes(function_schemas(default_tools)))
    mcp_all_per_turn = _estimate_tokens(compact_bytes(function_schemas(all_tools)))

    guide_tokens = _estimate_tokens(len(AGENT_GUIDE_TEXT.encode("utf-8")))
    all_by_name = {t["name"]: t for t in all_tools}
    # Measure on-demand `automatos actions describe <action> --json` for every workflow action
    # permitted by this preset (conservative upper bound: agent describes every step's schema once).
    describe_payloads = _describe_payloads(all_by_name, WORKFLOW_ACTIONS)
    describe_tokens = _estimate_tokens(sum(compact_bytes(p) for p in describe_payloads))

    mcp_default_5 = mcp_default_per_turn * WORKFLOW_TURNS
    mcp_all_5 = mcp_all_per_turn * WORKFLOW_TURNS
    cli_curated_5 = guide_tokens * WORKFLOW_TURNS
    cli_with_describe_5 = cli_curated_5 + describe_tokens

    def _pct(saved_from: int, cost: int) -> float:
        return round((1.0 - (cost / saved_from)) * 100.0, 1) if saved_from > 0 else 0.0

    return PresetBenchmark(
        preset=preset_id,
        default_tools_count=len(default_tools),
        all_tools_count=len(all_tools),
        mcp_default_per_turn_tokens=mcp_default_per_turn,
        mcp_default_5_turns_tokens=mcp_default_5,
        mcp_all_per_turn_tokens=mcp_all_per_turn,
        mcp_all_5_turns_tokens=mcp_all_5,
        cli_guide_tokens=guide_tokens,
        cli_describe_tokens=describe_tokens,
        cli_curated_5_turns_tokens=cli_curated_5,
        cli_with_describe_5_turns_tokens=cli_with_describe_5,
        reduction_curated_vs_default_pct=_pct(mcp_default_5, cli_curated_5),
        reduction_with_describe_vs_default_pct=_pct(mcp_default_5, cli_with_describe_5),
        reduction_with_describe_vs_all_pct=_pct(mcp_all_5, cli_with_describe_5),
    )


def run_benchmark() -> List[PresetBenchmark]:
    """Run the benchmark across every key preset from ``services.key_scope_choices``."""
    from services.key_scope_choices import key_scope_choices

    return [measure_preset(preset.id, preset.scopes) for preset in key_scope_choices().presets]


def render_markdown(results: Sequence[PresetBenchmark]) -> str:
    """Format benchmark results as a Markdown comparison table."""
    lines = [
        "| Key preset | MCP default (tools / 5-turn est. tokens) | MCP `?tools=all` (tools / 5-turn est. tokens) "
        "| CLI + `agent-guide` (5 turns, curated) | CLI + `agent-guide` + on-demand `describe` (5 turns) "
        "| Reduction vs MCP default (with describe) | Reduction vs `?tools=all` |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| `{r.preset}` | {r.default_tools_count} / {r.mcp_default_5_turns_tokens:,} "
            f"({r.mcp_default_per_turn_tokens:,}/turn) "
            f"| {r.all_tools_count} / {r.mcp_all_5_turns_tokens:,} ({r.mcp_all_per_turn_tokens:,}/turn) "
            f"| {r.cli_curated_5_turns_tokens:,} ({r.cli_guide_tokens}/turn) "
            f"| {r.cli_with_describe_5_turns_tokens:,} (+{r.cli_describe_tokens:,} describe) "
            f"| **{r.reduction_with_describe_vs_default_pct:.1f}%** "
            f"| **{r.reduction_with_describe_vs_all_pct:.1f}%** |"
        )
    return "\n".join(lines)


def _ensure_offline_env() -> None:
    """Set non-mutating offline defaults only for standalone CLI runs so imports do not write `.credential_key`."""
    os.environ.setdefault("AUTH_EDITION", "saas")
    os.environ.setdefault("DATABASE_URL", "postgresql://offline:offline@127.0.0.1:5432/offline")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Offline CLI-vs-MCP 5-turn estimated token benchmark (PRD-302).")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    _ensure_offline_env()
    # Keep stdout clean JSON/Markdown when orchestrator modules log offline DB-fallback warnings on import,
    # restoring the previous global disable level so pytest shards are never affected.
    prev_disable = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        results = run_benchmark()
    finally:
        logging.disable(prev_disable)
    if args.as_json:
        sys.stdout.write(json.dumps([asdict(r) for r in results], indent=2) + "\n")
    else:
        sys.stdout.write(render_markdown(results) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
