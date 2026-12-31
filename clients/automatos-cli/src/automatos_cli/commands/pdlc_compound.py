"""``automatos pdlc compound`` — PRD-325 Wave 3 Compound Learning commands (human auth)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import click

from automatos_cli.commands.options import common_options
from automatos_cli.commands.pdlc_common import human_client, validate_uuid
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.output import OutputMode, emit_data


def _require_non_empty(raw: str, label: str) -> str:
    cleaned = (raw or "").strip()
    if not cleaned:
        raise ConfigError(f"{label} must not be empty.")
    return cleaned


def _optional_uuid(raw: Optional[str], label: str) -> Optional[str]:
    if raw is None:
        return None
    return validate_uuid(raw, label)


def _format_list(value: Any) -> str:
    if not isinstance(value, list) or not value:
        return "-"
    return ", ".join(str(item) for item in value)


def _pick_nli_relation(verdicts: List[Any]) -> str:
    relations = [
        str(v.get("relation") or "").strip().lower()
        for v in verdicts
        if isinstance(v, dict) and v.get("relation")
    ]
    if "contradicts" in relations:
        return "contradicts"
    if "entails" in relations:
        return "entails"
    return relations[0] if relations else "evaluated"


def _format_stage_b2(nli: Any) -> Optional[str]:
    if not nli:
        return None
    if isinstance(nli, str):
        return nli.strip() or None
    if not isinstance(nli, dict):
        return str(nli)
    status = str(nli.get("status") or "").strip().lower()
    if status == "evaluated" and isinstance(nli.get("verdicts"), list):
        return _pick_nli_relation(nli["verdicts"])
    return status or "present"


def _format_stage_b(item: Dict[str, Any]) -> str:
    b1 = item.get("stage_b1_decision") or "-"
    b2 = _format_stage_b2(item.get("stage_b2_nli"))
    return f"B1:{b1} B2:{b2}" if b2 else f"B1:{b1}"


def _short_sha(value: Any) -> str:
    if isinstance(value, str) and value:
        return value[:12]
    return "-"


def _emit_compound_item(ctx: AppContext, data: Any, extra_rows: Optional[List[Tuple[str, Any]]] = None) -> None:
    if not isinstance(data, dict) or ctx.output_mode != OutputMode.TABLE:
        emit_data(data, ctx.output_mode)
        return
    rows: List[Tuple[str, Any]] = [
        ("id", data.get("id") or "-"),
        ("decision", data.get("decision") or "-"),
        ("status", data.get("status") or "-"),
        ("kind", data.get("kind") or "-"),
        ("title", data.get("title") or "-"),
        ("target_artifact", data.get("target_artifact") or "-"),
        ("stage_b", _format_stage_b(data)),
        ("reason_code", data.get("reason_code") or "-"),
        ("conflicting_rule_ids", _format_list(data.get("conflicting_rule_ids"))),
        ("stale_paths", _format_list(data.get("stale_paths"))),
        ("supersede_grant_id", data.get("supersede_approval_grant_id") or "-"),
        ("patch_diff_sha256", _short_sha(data.get("patch_diff_sha256"))),
        ("proposed_pr_url", data.get("proposed_pr_url") or "-"),
        ("has_academy_drill", bool(data.get("has_academy_drill"))),
    ]
    if extra_rows:
        rows.extend(extra_rows)
    emit_data(data, OutputMode.TABLE, table_headers=("FIELD", "VALUE"), table_rows=rows)


def _emit_compound_list(ctx: AppContext, data: Any, *, show_summary: bool = False) -> None:
    if not isinstance(data, dict) or ctx.output_mode != OutputMode.TABLE:
        emit_data(data, ctx.output_mode)
        return
    raw_items = data.get("items")
    items: List[Dict[str, Any]] = [i for i in raw_items if isinstance(i, dict)] if isinstance(raw_items, list) else []
    rows = [
        (
            item.get("id") or "-",
            item.get("decision") or "-",
            item.get("status") or "-",
            item.get("kind") or "-",
            item.get("target_artifact") or "-",
            item.get("title") or "-",
            "yes" if item.get("has_academy_drill") else "no",
        )
        for item in items
    ]
    emit_data(
        data,
        OutputMode.TABLE,
        table_headers=("ID", "DECISION", "STATUS", "KIND", "TARGET", "TITLE", "DRILL"),
        table_rows=rows,
    )
    if show_summary:
        click.echo(f"created={data.get('created_count', 0)} skipped_duplicates={data.get('skipped_duplicates', 0)}")


def _emit_drill(ctx: AppContext, data: Any) -> None:
    if not isinstance(data, dict) or ctx.output_mode != OutputMode.TABLE:
        emit_data(data, ctx.output_mode)
        return
    rows: List[Tuple[str, Any]] = [(str(k), v) for k, v in data.items()]
    emit_data(data, OutputMode.TABLE, table_headers=("FIELD", "VALUE"), table_rows=rows)


def _build_extract_payload(
    app_id: Optional[str],
    run_id: Optional[str],
    source_type: Optional[str],
    emit_academy_drills: bool,
    allow_capability_specs: bool,
    require_nli: bool,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {}
    clean_app = _optional_uuid(app_id, "app_id")
    if clean_app is not None:
        body["app_id"] = clean_app
    clean_run = _optional_uuid(run_id, "run_id")
    if clean_run is not None:
        body["run_id"] = clean_run
    if source_type is not None:
        body["source_type"] = _require_non_empty(source_type, "source_type")
    if emit_academy_drills:
        body["emit_academy_drills"] = True
    if allow_capability_specs:
        body["allow_capability_specs"] = True
    if require_nli:
        body["require_nli"] = True
    return body


def _build_propose_pr_payload(
    target_artifact: Optional[str],
    base_branch: Optional[str],
    open_draft_pr: bool,
    apply_to_memory: bool,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {}
    if target_artifact is not None:
        body["target_artifact"] = _require_non_empty(target_artifact, "target_artifact")
    if base_branch is not None:
        body["base_branch"] = _require_non_empty(base_branch, "base_branch")
    if open_draft_pr:
        body["open_draft_pr"] = True
    if apply_to_memory:
        body["apply_to_memory"] = True
    return body


@click.group("compound", help="Manage compound learnings (the Lessons page) and academy drills (human auth).")
def compound_group() -> None:
    pass


@compound_group.command("list", help="List compound learning candidates in the active workspace.")
@common_options
@click.option("--status", default=None, help="Filter by workflow status.")
@click.option("--decision", default=None, help="Filter by decision (ACCEPT, SUPERSEDE_REQUIRED, HOLD_FOR_HUMAN, REJECT).")
@click.option("--kind", default=None, help="Filter by learning kind.")
@click.option("--app-id", default=None, help="Filter by connected PDLC app UUID.")
@click.option("--limit", type=click.IntRange(1, 200), default=50, show_default=True, help="Maximum records to return.")
@click.option("--offset", type=click.IntRange(min=0), default=0, show_default=True, help="Pagination offset.")
@click.pass_obj
def compound_list(
    ctx: AppContext,
    status: Optional[str],
    decision: Optional[str],
    kind: Optional[str],
    app_id: Optional[str],
    limit: int,
    offset: int,
) -> None:
    params: Dict[str, Any] = {"limit": limit, "offset": offset}
    clean_app = _optional_uuid(app_id, "app_id")
    if clean_app is not None:
        params["app_id"] = clean_app
    for key, val in (("status", status), ("decision", decision), ("kind", kind)):
        if val is not None:
            params[key] = _require_non_empty(val, key)
    with human_client(ctx) as client:
        data = client.request_json("GET", "/api/v1/pdlc/compound", params=params)
    _emit_compound_list(ctx, data)


@compound_group.command("show", help="Fetch one compound learning record by UUID.")
@common_options
@click.argument("learning_id")
@click.pass_obj
def compound_show(ctx: AppContext, learning_id: str) -> None:
    clean_id = validate_uuid(learning_id, "learning_id")
    with human_client(ctx) as client:
        data = client.request_json("GET", f"/api/v1/pdlc/compound/{clean_id}")
    _emit_compound_item(ctx, data)


@compound_group.command("extract", help="Extract compound learning candidates from run evidence.")
@common_options
@click.option("--app-id", default=None, help="Optional connected PDLC app UUID.")
@click.option("--run-id", default=None, help="Optional PDLC workflow run UUID.")
@click.option("--source-type", default=None, help="Optional evidence source type.")
@click.option("--emit-academy-drills", is_flag=True, help="Generate academy_drill@1 previews when supported.")
@click.option("--allow-capability-specs", is_flag=True, help="Allow capability-spec learning extraction.")
@click.option("--require-nli", is_flag=True, help="Require Stage B2 NLI verification.")
@click.pass_obj
def compound_extract(
    ctx: AppContext,
    app_id: Optional[str],
    run_id: Optional[str],
    source_type: Optional[str],
    emit_academy_drills: bool,
    allow_capability_specs: bool,
    require_nli: bool,
) -> None:
    body = _build_extract_payload(
        app_id,
        run_id,
        source_type,
        emit_academy_drills,
        allow_capability_specs,
        require_nli,
    )
    with human_client(ctx) as client:
        data = client.request_json("POST", "/api/v1/pdlc/compound/extract", json_body=body)
    _emit_compound_list(ctx, data, show_summary=True)


@compound_group.command("approve-supersede", help="Grant human approval to supersede conflicting rules.")
@common_options
@click.argument("learning_id")
@click.option("--reason", required=True, help="Non-empty human justification for superseding existing rule(s).")
@click.pass_obj
def compound_approve_supersede(ctx: AppContext, learning_id: str, reason: str) -> None:
    clean_id = validate_uuid(learning_id, "learning_id")
    clean_reason = _require_non_empty(reason, "reason")
    with human_client(ctx) as client:
        data = client.request_json(
            "POST",
            f"/api/v1/pdlc/compound/{clean_id}/approve-supersede",
            json_body={"reason": clean_reason},
        )
    _emit_compound_item(ctx, data)


@compound_group.command("propose-pr", help="Propose a patch diff / draft PR for an approved compound learning.")
@common_options
@click.argument("learning_id")
@click.option("--target-artifact", default=None, help="Override destination artifact path.")
@click.option("--base-branch", default=None, help="Override repository base branch.")
@click.option("--open-draft-pr", is_flag=True, help="Open a draft GitHub pull request.")
@click.option("--apply-to-memory", is_flag=True, help="Also persist the accepted learning into workspace memory.")
@click.pass_obj
def compound_propose_pr(
    ctx: AppContext,
    learning_id: str,
    target_artifact: Optional[str],
    base_branch: Optional[str],
    open_draft_pr: bool,
    apply_to_memory: bool,
) -> None:
    clean_id = validate_uuid(learning_id, "learning_id")
    body = _build_propose_pr_payload(target_artifact, base_branch, open_draft_pr, apply_to_memory)
    with human_client(ctx) as client:
        data = client.request_json(
            "POST",
            f"/api/v1/pdlc/compound/{clean_id}/propose-pr",
            json_body=body,
        )
    extra: List[Tuple[str, Any]] = []
    if isinstance(data, dict) and data.get("branch_name"):
        extra.append(("branch_name", data.get("branch_name")))
    _emit_compound_item(ctx, data, extra_rows=extra)


@compound_group.command("reject", help="Reject a compound learning candidate with a human reason.")
@common_options
@click.argument("learning_id")
@click.option("--reason", required=True, help="Non-empty human justification for rejection.")
@click.pass_obj
def compound_reject(ctx: AppContext, learning_id: str, reason: str) -> None:
    clean_id = validate_uuid(learning_id, "learning_id")
    clean_reason = _require_non_empty(reason, "reason")
    with human_client(ctx) as client:
        data = client.request_json(
            "POST",
            f"/api/v1/pdlc/compound/{clean_id}/reject",
            json_body={"reason": clean_reason},
        )
    _emit_compound_item(ctx, data)


@compound_group.command("drill", help="Fetch the opt-in academy_drill@1 preview for a compound learning.")
@common_options
@click.argument("learning_id")
@click.pass_obj
def compound_drill(ctx: AppContext, learning_id: str) -> None:
    clean_id = validate_uuid(learning_id, "learning_id")
    with human_client(ctx) as client:
        data = client.request_json("GET", f"/api/v1/pdlc/compound/{clean_id}/drill")
    _emit_drill(ctx, data)


__all__ = ["compound_group"]
