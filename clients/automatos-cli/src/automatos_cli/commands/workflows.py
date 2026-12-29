"""PRD-324 Wave 1 (US-104): ``automatos workflows`` CLI commands (validate, simulate)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import click

from automatos_cli.commands.options import common_options
from automatos_cli.commands.pdlc_common import human_client, validate_uuid
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.exit_codes import ExitCode
from automatos_cli.output import OutputMode, emit_data, emit_json
from automatos_cli.params import parse_call_params

MAX_WORKFLOW_BYTES = 256 * 1024
_YAML_SUFFIXES = (".yaml", ".yml")


def _read_yaml_file(file_path: Path) -> str:
    if not file_path.is_file():
        raise ConfigError(f"Workflow file not found: {file_path}")
    try:
        raw = file_path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"Could not read workflow file '{file_path}': {exc}") from exc
    if len(raw) > MAX_WORKFLOW_BYTES:
        raise ConfigError(f"Workflow file '{file_path}' exceeds {MAX_WORKFLOW_BYTES:,} byte limit.")
    try:
        text = raw.decode("utf-8").replace("\r\n", "\n")
    except UnicodeDecodeError as exc:
        raise ConfigError(f"Workflow file '{file_path}' is not valid UTF-8: {exc}") from exc
    if not text.strip():
        raise ConfigError(f"Workflow file '{file_path}' is empty.")
    return text


def _looks_like_path(target: str) -> bool:
    return "/" in target or "\\" in target or target.lower().endswith(_YAML_SUFFIXES)


def _format_problem(problem: Mapping[str, Any]) -> str:
    message = str(problem.get("message") or "Invalid workflow.")
    line = problem.get("line")
    if isinstance(line, int) and not isinstance(line, bool):
        return f"Line {line}: {message}"
    return message


def _resolve_source_and_cards(ctx: AppContext, target: str) -> Tuple[str, List[str]]:
    candidate = Path(target)
    if candidate.is_file():
        return _read_yaml_file(candidate), []
    if _looks_like_path(target):
        raise ConfigError(f"Workflow file not found: {target}")
    definition_id = validate_uuid(target, "workflow ID or file path")
    with human_client(ctx) as client:
        data = client.request_json("GET", f"/api/workflow-definitions/{definition_id}")
    if not isinstance(data, Mapping) or not isinstance(data.get("source"), str):
        raise ConfigError(f"Server did not return YAML source for workflow '{definition_id}'.")
    picture = data.get("picture") if isinstance(data.get("picture"), Mapping) else {}
    cards = picture.get("cards") if isinstance(picture.get("cards"), list) else []
    card_ids = [str(c["id"]) for c in cards if isinstance(c, Mapping) and c.get("id")]
    return data["source"], card_ids


def _emit_validation_failure(ctx: AppContext, file_path: str, problem: Mapping[str, Any]) -> None:
    payload = {"valid": False, "file": file_path, "problem": dict(problem)}
    if ctx.output_mode == OutputMode.JSON:
        emit_json(payload)
    click.echo(f"Error: {_format_problem(problem)}", err=True)


def _emit_simulation_text(payload: Mapping[str, Any]) -> None:
    ran = payload.get("ran") or []
    skipped = payload.get("skipped") or []
    transforms = payload.get("transforms") or {}
    questions = payload.get("questions") or []
    click.echo(f"Execution path ({len(ran)}): {', '.join(str(s) for s in ran) or '(none)'}")
    click.echo(f"Skipped ({len(skipped)}): {', '.join(str(s) for s in skipped) or '(none)'}")
    if isinstance(transforms, Mapping) and transforms:
        click.echo("Transform outputs:")
        for step_id, values in transforms.items():
            click.echo(f"  {step_id}: {json.dumps(values, ensure_ascii=False, sort_keys=True)}")
    if isinstance(questions, list) and questions:
        click.echo("Branch inputs:")
        for q in questions:
            if isinstance(q, Mapping):
                click.echo(f"  {q.get('path')}: {json.dumps(q.get('taken'), ensure_ascii=False)}")


def _build_simulation_payload(result: Mapping[str, Any], known_cards: List[str]) -> Dict[str, Any]:
    ran = [str(s) for s in result.get("ran", [])] if isinstance(result.get("ran"), list) else []
    if isinstance(result.get("skipped"), list):
        skipped = [str(s) for s in result["skipped"]]
    else:
        ran_set = set(ran)
        skipped = [card_id for card_id in known_cards if card_id not in ran_set]
    transforms = result.get("transformed")
    if transforms is None:
        transforms = result.get("transforms")
    if transforms is None:
        transforms = result.get("outputs")
    payload: Dict[str, Any] = {
        "ran": ran,
        "skipped": skipped,
        "questions": result.get("questions") if isinstance(result.get("questions"), list) else [],
    }
    if isinstance(transforms, Mapping):
        payload["transforms"] = dict(transforms)
    return payload


@click.group(
    name="workflows",
    help="Validate and simulate PRD-320/PRD-324 workflow YAML definitions.",
)
@common_options
def workflows_group() -> None:
    pass


@workflows_group.command("validate", help="Validate a local workflow YAML file against the backend.")
@click.argument("file", type=click.Path(dir_okay=False))
@common_options
@click.pass_obj
def validate_cmd(ctx: AppContext, file: str) -> None:
    source = _read_yaml_file(Path(file))
    with human_client(ctx) as client:
        resp = client.request_json("POST", "/api/workflow-definitions/picture", json_body={"source": source})
    problem = resp.get("problem") if isinstance(resp, Mapping) else None
    if isinstance(problem, Mapping):
        _emit_validation_failure(ctx, file, problem)
        sys.exit(int(ExitCode.ACTION_ERROR))
    picture = resp.get("picture") if isinstance(resp, Mapping) and isinstance(resp.get("picture"), Mapping) else {}
    head = picture.get("head") if isinstance(picture.get("head"), Mapping) else {}
    cards = picture.get("cards") if isinstance(picture.get("cards"), list) else []
    summary: Dict[str, Any] = {
        "valid": True,
        "file": file,
        "name": head.get("name"),
        "title": head.get("title"),
        "steps": len(cards),
        "problem": None,
    }
    emit_data(
        summary,
        ctx.output_mode,
        table_headers=("FIELD", "VALUE"),
        table_rows=[("valid", True), ("file", file), ("name", summary["name"]), ("title", summary["title"]), ("steps", len(cards))],
    )


@workflows_group.command("simulate", help="Run a what-if simulation for a workflow file or definition ID.")
@click.argument("workflow_id_or_file")
@click.option("--facts", "facts_json", default=None, help="JSON object of input facts (inline, @file, or '-' for stdin).")
@click.option("--fact", "fact_pairs", multiple=True, help="Fact override as key=value or key:=<json> (repeatable).")
@common_options
@click.pass_obj
def simulate_cmd(
    ctx: AppContext,
    workflow_id_or_file: str,
    facts_json: Optional[str],
    fact_pairs: Tuple[str, ...],
) -> None:
    given = parse_call_params(fact_pairs, input_spec=facts_json, stdin=sys.stdin)
    source, known_cards = _resolve_source_and_cards(ctx, workflow_id_or_file)
    with human_client(ctx) as client:
        result = client.request_json(
            "POST",
            "/api/workflow-definitions/path",
            json_body={"source": source, "given": given},
        )
    result_map = result if isinstance(result, Mapping) else {}
    payload = _build_simulation_payload(result_map, known_cards)
    if ctx.output_mode == OutputMode.TABLE:
        _emit_simulation_text(payload)
        return
    if ctx.output_mode == OutputMode.QUIET:
        if payload["ran"]:
            click.echo("\n".join(payload["ran"]))
        return
    emit_data(payload, ctx.output_mode, raw_payload=result)


__all__ = ["workflows_group"]
