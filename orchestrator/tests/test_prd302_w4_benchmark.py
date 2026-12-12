"""PRD-302 US-302-14 — verify offline CLI-vs-MCP token benchmark runs cleanly and meets §9 sanity thresholds."""
from __future__ import annotations

import importlib.util
import json
import logging
import sys
from pathlib import Path
from typing import Any

BENCHMARK_PATH = (
    Path(__file__).resolve().parents[2] / "clients" / "automatos-cli" / "scripts" / "benchmark_cli_vs_mcp.py"
)


def _load_benchmark_module() -> Any:
    spec = importlib.util.spec_from_file_location("prd302_benchmark_cli_vs_mcp", BENCHMARK_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_benchmark_cli_vs_mcp_meets_prd302_static_schema_thresholds(capsys):
    from services.key_scope_choices import key_scope_choices
    from services.mcp_server.catalogue import tools_for

    mod = _load_benchmark_module()
    results = mod.run_benchmark()
    by_preset = {r.preset: r for r in results}
    assert "read_and_write" in by_preset
    assert "read_everything" in by_preset

    # Assert every canonical workflow action is actually present for read_and_write (no silent drops).
    rw_scopes = next(p.scopes for p in key_scope_choices().presets if p.id == "read_and_write")
    rw_tool_names = {t["name"] for t in tools_for(rw_scopes, list_all=True)}
    assert set(mod.WORKFLOW_ACTIONS) <= rw_tool_names

    rw = by_preset["read_and_write"]
    assert rw.cli_guide_tokens <= 250
    assert rw.cli_describe_tokens > 0
    # PRD-302 §9 static schema-overhead sanity check thresholds:
    assert rw.reduction_with_describe_vs_default_pct >= 50.0
    assert rw.reduction_with_describe_vs_all_pct >= 90.0

    # Verify both Markdown and --json CLI modes work cleanly and restore global logging disable level.
    before_disable = logging.root.manager.disable
    assert mod.main([]) == 0
    md_out = capsys.readouterr().out
    assert "| `read_and_write` |" in md_out and "| `read_everything` |" in md_out
    assert logging.root.manager.disable == before_disable

    assert mod.main(["--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert isinstance(parsed, list) and len(parsed) == len(results)
    assert logging.root.manager.disable == before_disable
