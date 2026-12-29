"""PRD-324 Wave 1 & 2 (US-104, US-203): ``automatos workflows`` CLI commands."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.parse import quote

import click

from automatos_cli.commands.options import common_options
from automatos_cli.commands.pdlc_common import human_client, validate_uuid
from automatos_cli.commands.workflows_ops import signals_group, triggers_group
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.exit_codes import ExitCode
from automatos_cli.output import OutputMode, emit_data, emit_json
from automatos_cli.params import load_json_object, parse_call_params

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


def _validate_delivery_id(raw: str) -> str:
    cleaned = (raw or "").strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ConfigError(f"Invalid delivery ID '{raw}'.")
    return quote(cleaned, safe="")


def _resolve_rotate_secret(secret: Optional[str], secret_stdin: bool) -> Optional[str]:
    if secret is not None and secret_stdin:
        raise ConfigError("Specify either --secret or --secret-stdin, not both.")
    if secret_stdin:
        raw = sys.stdin.read()
        if raw.endswith("\r\n"):
            raw = raw[:-2]
        elif raw.endswith("\n"):
            raw = raw[:-1]
        if not raw.strip():
            raise ConfigError("Secret from stdin cannot be empty.")
        return raw
    if secret is not None:
        if not secret.strip():
            raise ConfigError("Secret cannot be empty.")
        return secret
    return None


def _emit_webhook_test_text(payload: Mapping[str, Any]) -> None:
    click.echo(f"ok: {bool(payload.get('ok'))}")
    if payload.get("error"):
        click.echo(f"error: {payload['error']}")
    ran = payload.get("ran") or []
    skipped = payload.get("skipped") or []
    click.echo(f"ran ({len(ran)}): {', '.join(str(s) for s in ran) or '(none)'}")
    click.echo(f"skipped ({len(skipped)}): {', '.join(str(s) for s in skipped) or '(none)'}")
    click.echo(f"mapped_facts: {json.dumps(payload.get('mapped_facts') or {}, ensure_ascii=False, sort_keys=True)}")
    transformed = payload.get("transformed") or {}
    if isinstance(transformed, Mapping) and transformed:
        click.echo(f"transformed: {json.dumps(transformed, ensure_ascii=False, sort_keys=True)}")


def _sanitize_rotate_response(resp: Any, supplied_secret: Optional[str]) -> Dict[str, Any]:
    data = dict(resp) if isinstance(resp, Mapping) else {}
    if supplied_secret is not None:
        data["secret"] = None
    return data


@workflows_group.group(
    name="webhook",
    help="Inspect, test, replay, and rotate secrets for workflow webhook triggers.",
)
@common_options
def webhook_group() -> None:
    pass


@webhook_group.command("info", help="Show webhook trigger status, endpoint, and signature profile.")
@click.argument("definition_id")
@common_options
@click.pass_obj
def webhook_info_cmd(ctx: AppContext, definition_id: str) -> None:
    wf_id = validate_uuid(definition_id, "workflow ID")
    with human_client(ctx) as client:
        data = client.request_json("GET", f"/api/workflow-definitions/{wf_id}")
    itself = data.get("by_itself") if isinstance(data, Mapping) and isinstance(data.get("by_itself"), Mapping) else {}
    info: Dict[str, Any] = {
        "id": wf_id,
        "sort": itself.get("sort"),
        "on": bool(itself.get("on")),
        "address": itself.get("address"),
        "signature_profile": itself.get("signature_profile"),
        "secret_configured": bool(itself.get("secret_configured")),
        "grace_expires_at": itself.get("grace_expires_at"),
        "replay_retention_days": itself.get("replay_retention_days"),
        "problem": itself.get("problem"),
    }
    rows = [(k, v) for k, v in info.items()]
    emit_data(info, ctx.output_mode, raw_payload=itself, table_headers=("FIELD", "VALUE"), table_rows=rows)


@webhook_group.command("test", help="Send a dry-run webhook payload against a workflow definition.")
@click.argument("definition_id")
@click.option("--payload", "payload_spec", required=True, help="JSON object payload (inline, @file, or '-' for stdin).")
@click.option("--headers", "headers_spec", default=None, help="Optional JSON object of headers (inline, @file, or '-').")
@common_options
@click.pass_obj
def webhook_test_cmd(
    ctx: AppContext,
    definition_id: str,
    payload_spec: str,
    headers_spec: Optional[str],
) -> None:
    wf_id = validate_uuid(definition_id, "workflow ID")
    payload = load_json_object(payload_spec, sys.stdin, option="--payload")
    body: Dict[str, Any] = {"payload": payload}
    if headers_spec is not None:
        raw_headers = load_json_object(headers_spec, sys.stdin, option="--headers")
        body["headers"] = {str(k): str(v) for k, v in raw_headers.items()}
    with human_client(ctx) as client:
        resp = client.request_json("POST", f"/api/workflow-definitions/{wf_id}/webhook/test", json_body=body)
    resp_map = resp if isinstance(resp, Mapping) else {}
    if ctx.output_mode == OutputMode.TABLE:
        _emit_webhook_test_text(resp_map)
    else:
        emit_data(dict(resp_map), ctx.output_mode, raw_payload=resp)
    if not resp_map.get("ok"):
        sys.exit(int(ExitCode.ACTION_ERROR))


@webhook_group.command("deliveries", help="List redacted webhook delivery receipts for a workflow.")
@click.argument("definition_id")
@click.option("--limit", type=click.IntRange(1, 100), default=50, show_default=True, help="Maximum receipts to return (1..100).")
@click.option(
    "--outcome",
    default=None,
    help=(
        "Optional outcome filter "
        "(accepted, duplicate, rejected_auth, rejected_payload, rate_limited, forbidden_edition, failed_start)."
    ),
)
@common_options
@click.pass_obj
def webhook_deliveries_cmd(
    ctx: AppContext,
    definition_id: str,
    limit: int,
    outcome: Optional[str],
) -> None:
    wf_id = validate_uuid(definition_id, "workflow ID")
    params: Dict[str, Any] = {"limit": limit}
    if outcome:
        params["outcome"] = outcome
    with human_client(ctx) as client:
        resp = client.request_json("GET", f"/api/workflow-definitions/{wf_id}/webhook/deliveries", params=params)
    items = resp.get("deliveries") if isinstance(resp, Mapping) and isinstance(resp.get("deliveries"), list) else []
    if ctx.output_mode == OutputMode.QUIET:
        ids = [str(d["id"]) for d in items if isinstance(d, Mapping) and d.get("id")]
        if ids:
            click.echo("\n".join(ids))
        return
    rows = [
        (
            d.get("id"),
            d.get("received_at"),
            d.get("outcome"),
            d.get("http_status"),
            d.get("run_id") or "-",
            bool(d.get("can_replay")),
        )
        for d in items
        if isinstance(d, Mapping)
    ]
    emit_data(
        {"deliveries": items},
        ctx.output_mode,
        raw_payload=resp,
        table_headers=("ID", "RECEIVED_AT", "OUTCOME", "STATUS", "RUN_ID", "CAN_REPLAY"),
        table_rows=rows,
    )


@webhook_group.command("replay", help="Replay a retained webhook delivery receipt.")
@click.argument("definition_id")
@click.argument("delivery_id")
@click.option("--override", "override_spec", default=None, help="Optional JSON object of field overrides (inline, @file, or '-').")
@common_options
@click.pass_obj
def webhook_replay_cmd(
    ctx: AppContext,
    definition_id: str,
    delivery_id: str,
    override_spec: Optional[str],
) -> None:
    wf_id = validate_uuid(definition_id, "workflow ID")
    dlv_id = _validate_delivery_id(delivery_id)
    body: Dict[str, Any] = {}
    if override_spec is not None:
        body["override_fields"] = load_json_object(override_spec, sys.stdin, option="--override")
    with human_client(ctx) as client:
        resp = client.request_json(
            "POST",
            f"/api/workflow-definitions/{wf_id}/webhook/deliveries/{dlv_id}/replay",
            json_body=body,
        )
    data = dict(resp) if isinstance(resp, Mapping) else {}
    rows = [(k, v) for k, v in data.items()]
    emit_data(data, ctx.output_mode, raw_payload=resp, table_headers=("FIELD", "VALUE"), table_rows=rows)


@webhook_group.command("rotate-secret", help="Rotate a workflow webhook signing secret with optional grace window.")
@click.argument("definition_id")
@click.option("--secret", "secret_value", default=None, help="New signing secret (prefer --secret-stdin for automation).")
@click.option("--secret-stdin", is_flag=True, help="Read the new signing secret from stdin without echoing it.")
@click.option("--grace-minutes", type=click.IntRange(0, 1440), default=None, help="Minutes to keep the old secret valid (0..1440).")
@common_options
@click.pass_obj
def webhook_rotate_secret_cmd(
    ctx: AppContext,
    definition_id: str,
    secret_value: Optional[str],
    secret_stdin: bool,
    grace_minutes: Optional[int],
) -> None:
    wf_id = validate_uuid(definition_id, "workflow ID")
    supplied_secret = _resolve_rotate_secret(secret_value, secret_stdin)
    body: Dict[str, Any] = {}
    if supplied_secret is not None:
        body["secret"] = supplied_secret
    if grace_minutes is not None:
        body["grace_minutes"] = grace_minutes
    with human_client(ctx) as client:
        resp = client.request_json("POST", f"/api/workflow-definitions/{wf_id}/webhook/rotate-secret", json_body=body)
    safe = _sanitize_rotate_response(resp, supplied_secret)
    if ctx.output_mode == OutputMode.QUIET:
        if safe.get("secret"):
            click.echo(str(safe["secret"]))
        return
    rows = [(k, v) for k, v in safe.items()]
    emit_data(safe, ctx.output_mode, raw_payload=safe, table_headers=("FIELD", "VALUE"), table_rows=rows)


workflows_group.add_command(triggers_group)
workflows_group.add_command(signals_group)

__all__ = ["workflows_group"]
