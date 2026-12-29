"""``automatos pdlc scorecard`` — PRD-325 Wave 2 Verification Scorecard command (human auth)."""
from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Tuple

import click

from automatos_cli.commands.options import common_options
from automatos_cli.commands.pdlc_common import human_client, validate_uuid
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.output import OutputMode, emit_data

_YAML_SAFE_STR_RE = re.compile(r"^[A-Za-z0-9_./](?:[A-Za-z0-9_./:-]*[A-Za-z0-9_./-])?$")
_YAML_RESERVED = {"null", "true", "false", "yes", "no", "on", "off", "~", ".nan", ".inf", "-.inf"}
_NUMERIC_LIKE_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")


def _yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if math.isnan(value):
            return ".nan"
        if math.isinf(value):
            return "-.inf" if value < 0 else ".inf"
        return str(value)
    if isinstance(value, int):
        return str(value)
    text = str(value)
    if (
        not text
        or text.lower() in _YAML_RESERVED
        or _NUMERIC_LIKE_RE.fullmatch(text)
        or not _YAML_SAFE_STR_RE.fullmatch(text)
    ):
        return json.dumps(text, ensure_ascii=False)
    return text


def _dump_yaml_dict(value: Dict[Any, Any], indent: int) -> str:
    if not value:
        return "{}"
    pad = " " * indent
    lines: List[str] = []
    for k, v in value.items():
        key_str = _yaml_scalar(str(k))
        if isinstance(v, (dict, list)) and v:
            lines.append(f"{pad}{key_str}:\n{_dump_yaml(v, indent + 2)}")
        else:
            lines.append(f"{pad}{key_str}: {_dump_yaml(v, indent + 2)}")
    return "\n".join(lines)


def _dump_yaml_list(value: List[Any], indent: int) -> str:
    if not value:
        return "[]"
    pad = " " * indent
    lines: List[str] = []
    for item in value:
        if isinstance(item, (dict, list)) and item:
            first, *rest = _dump_yaml(item, indent + 2).splitlines()
            lines.append(f"{pad}- {first.lstrip()}")
            lines.extend(rest)
        else:
            lines.append(f"{pad}- {_dump_yaml(item, indent + 2)}")
    return "\n".join(lines)


def _dump_yaml(value: Any, indent: int = 0) -> str:
    """Serialize JSON-compatible values to readable YAML without external dependencies."""
    if isinstance(value, dict):
        return _dump_yaml_dict(value, indent)
    if isinstance(value, list):
        return _dump_yaml_list(value, indent)
    return _yaml_scalar(value)


def _format_speed(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return "unavailable"
    if isinstance(value, (int, float)) and math.isfinite(value):
        return f"{float(value):.1f}s"
    return "unavailable"


def _format_cost(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return "unavailable"
    if isinstance(value, (int, float)) and math.isfinite(value):
        return f"${float(value):.4f}"
    return "unavailable"


def _format_risk_tier(data: Dict[str, Any]) -> str:
    base = data.get("base_risk_tier")
    final = data.get("final_risk_tier")
    if base and final and base != final:
        return f"{base} -> {final}"
    return str(final or base or "-")


def _format_ac_coverage(ac: Any) -> str:
    if not isinstance(ac, dict):
        return "-"
    expected = ac.get("expected") if isinstance(ac.get("expected"), list) else []
    verified = ac.get("verified") if isinstance(ac.get("verified"), list) else []
    missing = ac.get("missing") if isinstance(ac.get("missing"), list) else []
    if not expected:
        return f"{len(verified)}/0 (n/a)"
    ratio = ac.get("coverage_ratio")
    pct = f" ({round(float(ratio) * 100)}%)" if isinstance(ratio, (int, float)) and not isinstance(ratio, bool) else ""
    base = f"{len(verified)}/{len(expected)}{pct}"
    return f"{base} missing={','.join(str(m) for m in missing)}" if missing else base


def _format_sec08(ti: Any) -> str:
    if not isinstance(ti, dict):
        return "-"
    verdict = str(ti.get("verdict") or "-")
    codes = ti.get("finding_codes") if isinstance(ti.get("finding_codes"), list) else []
    if codes:
        return f"{verdict} ({', '.join(str(c) for c in codes)})"
    return verdict


_UNVERIFIED_SIG_STATUSES = {"key_unknown", "not_signed", "unsigned"}


def _format_attestation(att: Any) -> str:
    if not isinstance(att, dict) or not att.get("present"):
        return "missing"
    if att.get("verified"):
        status = "verified"
    elif att.get("digest_valid") is False or att.get("signature_status") == "altered":
        status = "tampered"
    elif att.get("signature_status") in _UNVERIFIED_SIG_STATUSES:
        status = "unverified"
    else:
        status = "tampered"
    sha = att.get("attestation_sha256")
    if isinstance(sha, str) and sha:
        return f"{status} (sha256:{sha[:12]})"
    return status


def _format_standing_rule(data: Dict[str, Any]) -> str:
    if not data.get("standing_rule_opted_in"):
        return "none"
    name = data.get("standing_rule_name")
    return str(name) if name else "opted_in"


def _format_str_list(value: Any, empty: str = "-") -> str:
    if not isinstance(value, list) or not value:
        return empty
    return ", ".join(str(item) for item in value)


def _scorecard_extra_rows(data: Dict[str, Any]) -> List[Tuple[str, Any]]:
    extras: List[Tuple[str, Any]] = []
    if data.get("merge_blocked"):
        extras.append(("merge_blocked", "true"))
    block_reasons = _format_str_list(data.get("block_reasons"), empty="")
    if block_reasons:
        extras.append(("block_reasons", block_reasons))
    esc_reasons = _format_str_list(data.get("escalation_reasons"), empty="")
    if esc_reasons:
        extras.append(("escalation_reasons", esc_reasons))
    return extras


def _emit_scorecard_table(data: Dict[str, Any]) -> None:
    rows: List[Tuple[str, Any]] = [
        ("run_id", data.get("run_id") or "-"),
        ("routing_decision", data.get("routing_decision") or "-"),
        ("final_risk_tier", _format_risk_tier(data)),
        ("check_outcome", data.get("check_outcome") or "-"),
        ("sec08_verdict", _format_sec08(data.get("test_integrity"))),
        ("ac_coverage", _format_ac_coverage(data.get("ac_coverage"))),
        ("review_attestation", _format_attestation(data.get("review_attestation"))),
        ("speed_to_verified_good", _format_speed(data.get("speed_to_verified_good_seconds"))),
        ("cost_per_verified_task", _format_cost(data.get("cost_per_verified_task_usd"))),
        ("standing_rule", _format_standing_rule(data)),
        ("telemetry_gaps", _format_str_list(data.get("telemetry_gaps"))),
        *_scorecard_extra_rows(data),
    ]
    emit_data(data, OutputMode.TABLE, table_headers=("FIELD", "VALUE"), table_rows=rows)


@click.command("scorecard", help="Fetch the PRD-325 Verification Scorecard and SEC-08 integrity verdict for a run.")
@common_options
@click.option("--yaml", "as_yaml", is_flag=True, help="Output YAML to stdout.")
@click.option("--table", "as_table", is_flag=True, help="Output aligned summary table to stdout.")
@click.argument("run_id")
@click.pass_obj
def scorecard_command(
    ctx: AppContext,
    as_yaml: bool,
    as_table: bool,
    run_id: str,
) -> None:
    if as_yaml and as_table:
        raise ConfigError("Pass only one of --yaml or --table.")
    clean_id = validate_uuid(run_id, "run_id")
    with human_client(ctx) as client:
        data = client.request_json("GET", f"/api/v1/pdlc/changes/{clean_id}/scorecard")
    if as_yaml:
        click.echo(_dump_yaml(data))
        return
    if not isinstance(data, dict):
        emit_data(data, OutputMode.TABLE if as_table else ctx.output_mode)
        return
    if as_table or ctx.output_mode == OutputMode.TABLE:
        _emit_scorecard_table(data)
        return
    emit_data(data, ctx.output_mode)


__all__ = ["scorecard_command"]
