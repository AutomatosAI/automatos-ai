"""``automatos pdlc`` — human-authenticated Product Development Lifecycle commands (PRD-321)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import click

from automatos_cli.commands.options import common_options
from automatos_cli.commands.pdlc_common import (
    emit_change_proof,
    emit_kv_table,
    human_client,
    validate_commit_sha,
    validate_digest,
    validate_repo_slug,
    validate_uuid,
)
from automatos_cli.commands.pdlc_approvals import approval_policy_group, github_link_group
from automatos_cli.commands.pdlc_blueprints import blueprint_group
from automatos_cli.commands.pdlc_clusters import cluster_group
from automatos_cli.commands.pdlc_targets import targets_group
from automatos_cli.commands.pdlc_releases import incidents_group, releases_group
from automatos_cli.commands.pdlc_reviews import (
    review_attestation,
    review_config,
    review_runs,
    review_show,
    review_start,
)
from automatos_cli.commands.pdlc_compound import compound_group
from automatos_cli.commands.pdlc_environments import envs_group, timeline_command
from automatos_cli.commands.pdlc_scorecard import scorecard_command
from automatos_cli.commands.pdlc_specs import context_packet_group, spec_group
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.output import emit_data


def _format_workflow_status(summary: Any) -> str:
    if not isinstance(summary, dict) or not summary.get("installed"):
        return "not installed"
    ver = summary.get("version")
    suffix = " (awaiting confirmation)" if summary.get("waits_for_confirmation") else ""
    return f"v{ver}{suffix}" if ver is not None else f"installed{suffix}"


def _build_prove_payload(
    pr_url: Optional[str],
    repo: Optional[str],
    pr_number: Optional[int],
    app_id: Optional[str],
) -> Dict[str, Any]:
    if (pr_url is not None) and (repo is not None or pr_number is not None):
        raise ConfigError("Pass either --pr-url or --repo with --pr, not both.")
    clean_url = (pr_url or "").strip() or None
    if clean_url:
        body: Dict[str, Any] = {"pr_url": clean_url}
    elif repo is not None and pr_number is not None:
        body = {"repo": validate_repo_slug(repo), "pull": pr_number}
    else:
        raise ConfigError("Provide --pr-url or both --repo <owner/repo> and --pr <number>.")
    if app_id is not None:
        body["app_id"] = validate_uuid(app_id, "app_id")
    return body


@click.group("pdlc", help="Manage PDLC apps, Change Proofs, signed releases, and incident traceability (human auth).")
def pdlc_group() -> None:
    pass


@pdlc_group.command("status", help="Show workspace PDLC enablement and built-in workflow readiness.")
@common_options
@click.pass_obj
def pdlc_status(ctx: AppContext) -> None:
    with human_client(ctx) as client:
        data = client.request_json("GET", "/api/v1/pdlc/changes/status")
    if not isinstance(data, dict):
        emit_data(data, ctx.output_mode)
        return
    rows = [
        ("enabled", data.get("enabled")),
        ("module_id", data.get("module_id")),
        ("source", data.get("source")),
        ("reason", data.get("reason") or "-"),
        ("sandboxes_enabled", data.get("sandboxes_enabled")),
        ("webhook_triggers_allowed", data.get("webhook_triggers_allowed")),
        ("prove_pr_workflow", _format_workflow_status(data.get("workflow"))),
        ("ticket_workflow", _format_workflow_status(data.get("ticket_workflow"))),
        ("release_workflow", _format_workflow_status(data.get("release_workflow"))),
    ]
    emit_data(data, ctx.output_mode, table_headers=("FIELD", "VALUE"), table_rows=rows)


def _words_rows(items: Any) -> List[tuple]:
    """Changes in words, one row for each. The words are the server's."""
    changes = [c for c in items if isinstance(c, dict)] if isinstance(items, list) else []
    return [(c.get("run_id"), c.get("what"), c.get("headline"), c.get("why") or "-") for c in changes]


@pdlc_group.command("home", help="Show what waits for you, what is happening now, and how each app stands.")
@common_options
@click.pass_obj
def pdlc_home(ctx: AppContext) -> None:
    with human_client(ctx) as client:
        data = client.request_json("GET", "/api/v1/pdlc/home")
    page = data if isinstance(data, dict) else {}
    apps = [a for a in page.get("apps") or [] if isinstance(a, dict)]
    rows = [("waiting", *row) for row in _words_rows(page.get("waiting"))]
    rows += [("checking", *row) for row in _words_rows(page.get("checking"))]
    rows += [("app", a.get("id"), a.get("name"), a.get("state"), a.get("text")) for a in apps]
    emit_data(data, ctx.output_mode, table_headers=("KIND", "ID", "WHAT", "STATE", "WHY"), table_rows=rows)


@pdlc_group.group("apps", help="Inspect, detect, and verify connected PDLC apps (human auth).")
def apps_group() -> None:
    pass


def _app_sandbox_mode(app: Dict[str, Any]) -> str:
    cfg = app.get("detected_config")
    mode = cfg.get("sandbox_mode") if isinstance(cfg, dict) else None
    return str(mode) if isinstance(mode, str) and mode.strip() else "container"


@apps_group.command("list", help="List connected PDLC apps in the active workspace.")
@common_options
@click.pass_obj
def apps_list(ctx: AppContext) -> None:
    with human_client(ctx) as client:
        data = client.request_json("GET", "/api/v1/pdlc/apps")
    raw_items = data.get("items") if isinstance(data, dict) else None
    items: List[Dict[str, Any]] = [a for a in raw_items if isinstance(a, dict)] if isinstance(raw_items, list) else []
    rows = [
        (
            a.get("id"),
            a.get("name"),
            a.get("repository"),
            a.get("folder") or ".",
            a.get("default_branch") or "main",
            a.get("level") or "-",
            _app_sandbox_mode(a),
        )
        for a in items
    ]
    emit_data(
        data,
        ctx.output_mode,
        table_headers=("ID", "NAME", "REPOSITORY", "FOLDER", "BRANCH", "LEVEL", "SANDBOX"),
        table_rows=rows,
    )


@apps_group.command("get", help="Fetch details for one connected PDLC app.")
@common_options
@click.argument("app_id")
@click.pass_obj
def apps_get(ctx: AppContext, app_id: str) -> None:
    clean_id = validate_uuid(app_id, "app_id")
    with human_client(ctx) as client:
        data = client.request_json("GET", f"/api/v1/pdlc/apps/{clean_id}")
    emit_kv_table(ctx, data)


@apps_group.command("open-changes", help="List an app's open pull requests, with what the newest check of each said.")
@common_options
@click.argument("app_id")
@click.pass_obj
def apps_open_changes(ctx: AppContext, app_id: str) -> None:
    clean_id = validate_uuid(app_id, "app_id")
    with human_client(ctx) as client:
        data = client.request_json("GET", f"/api/v1/pdlc/apps/{clean_id}/open-changes")
    items = [one for one in (data.get("items") if isinstance(data, dict) else None) or [] if isinstance(one, dict)]
    rows = [
        (f"#{one.get('pull')}", one.get("title"), one.get("made_by"), (one.get("last_check") or {}).get("headline") or "Not checked yet")
        for one in items
    ]
    emit_data(data, ctx.output_mode, table_headers=("PR", "TITLE", "MADE BY", "LAST CHECK"), table_rows=rows)


@apps_group.command("detect", help="Detect app setup/check configuration from a GitHub repository.")
@common_options
@click.argument("repository")
@click.option("--folder", default=".", show_default=True, help="Relative folder inside the repository.")
@click.option("--branch", default="main", show_default=True, help="Protected branch name to inspect.")
@click.pass_obj
def apps_detect(ctx: AppContext, repository: str, folder: str, branch: str) -> None:
    clean_repo = validate_repo_slug(repository)
    with human_client(ctx) as client:
        data = client.request_json(
            "POST",
            "/api/v1/pdlc/apps/detect",
            json_body={"repository": clean_repo, "folder": folder, "branch": branch},
        )
    emit_kv_table(ctx, data)


@apps_group.command("protection", help="Inspect GitHub branch protection & rulesets for an app's default branch.")
@common_options
@click.argument("app_id")
@click.pass_obj
def apps_protection(ctx: AppContext, app_id: str) -> None:
    clean_id = validate_uuid(app_id, "app_id")
    with human_client(ctx) as client:
        data = client.request_json("GET", f"/api/v1/pdlc/apps/{clean_id}/protection")
    emit_kv_table(ctx, data)


@apps_group.command("verify-traceable", help="Verify runbook + alert rules and promote an app to traceable.")
@common_options
@click.argument("app_id")
@click.option("--commit", default=None, help="Optional 40-char commit SHA to verify.")
@click.pass_obj
def apps_verify_traceable(ctx: AppContext, app_id: str, commit: Optional[str]) -> None:
    clean_id = validate_uuid(app_id, "app_id")
    body: Dict[str, Any] = {}
    if commit is not None:
        body["commit"] = validate_commit_sha(commit)
    with human_client(ctx) as client:
        data = client.request_json("POST", f"/api/v1/pdlc/apps/{clean_id}/verify-traceable", json_body=body)
    if not isinstance(data, dict):
        emit_data(data, ctx.output_mode)
        return
    app = data.get("app") if isinstance(data.get("app"), dict) else {}
    check = data.get("check") if isinstance(data.get("check"), dict) else {}
    rows = [
        ("status", data.get("status")),
        ("run_id", data.get("run_id")),
        ("verified", data.get("verified")),
        ("promoted", data.get("promoted")),
        ("level", app.get("level")),
        ("outcome", check.get("outcome")),
    ]
    emit_data(data, ctx.output_mode, table_headers=("FIELD", "VALUE"), table_rows=rows)


@apps_group.command("verify-releasable", help="Verify signed-build + Executor readiness and promote an app to releasable.")
@common_options
@click.argument("app_id")
@click.pass_obj
def apps_verify_releasable(ctx: AppContext, app_id: str) -> None:
    clean_id = validate_uuid(app_id, "app_id")
    with human_client(ctx) as client:
        data = client.request_json("POST", f"/api/v1/pdlc/apps/{clean_id}/verify-releasable")
    if not isinstance(data, dict):
        emit_data(data, ctx.output_mode)
        return
    app = data.get("app") if isinstance(data.get("app"), dict) else {}
    rows = [
        ("verified", data.get("verified")),
        ("promoted", data.get("promoted")),
        ("level", app.get("level")),
        ("reasons", data.get("reasons")),
    ]
    emit_data(data, ctx.output_mode, table_headers=("FIELD", "VALUE"), table_rows=rows)


@pdlc_group.group("changes", help="List, inspect, prove, and release PDLC Change Proofs (human auth).")
def changes_group() -> None:
    pass


@changes_group.command("list", help="List recent PDLC Change Proof runs.")
@common_options
@click.option("--limit", type=click.IntRange(1, 100), default=20, show_default=True, help="Maximum runs to return.")
@click.option("--offset", type=click.IntRange(min=0), default=0, show_default=True, help="Pagination offset.")
@click.pass_obj
def changes_list(ctx: AppContext, limit: int, offset: int) -> None:
    with human_client(ctx) as client:
        data = client.request_json("GET", "/api/v1/pdlc/changes", params={"limit": limit, "offset": offset})
    items: List[Dict[str, Any]] = list(data.get("items") or []) if isinstance(data, dict) else []
    rows = [
        (
            c.get("run_id"),
            c.get("workflow_kind") or "-",
            c.get("state") or "-",
            c.get("repo") or "-",
            f"#{c['pull']}" if c.get("pull") is not None else "-",
            c.get("risk_tier") or "-",
            c.get("check_outcome") or "-",
        )
        for c in items
    ]
    emit_data(
        data,
        ctx.output_mode,
        table_headers=("RUN_ID", "KIND", "STATE", "REPO", "PR", "RISK", "CHECK"),
        table_rows=rows,
    )


@changes_group.command("get", help="Fetch the unified Change Proof record for one run.")
@common_options
@click.argument("run_id")
@click.pass_obj
def changes_get(ctx: AppContext, run_id: str) -> None:
    clean_id = validate_uuid(run_id, "run_id")
    with human_client(ctx) as client:
        data = client.request_json("GET", f"/api/v1/pdlc/changes/{clean_id}")
    emit_change_proof(ctx, data)


@changes_group.command("send-back", help="Tell whoever made a change what is wrong, as one comment on its pull request.")
@common_options
@click.argument("run_id")
@click.option("--note", default=None, help="Your own words, added to the comment (at most 1000 characters).")
@click.pass_obj
def changes_send_back(ctx: AppContext, run_id: str, note: Optional[str]) -> None:
    clean_id = validate_uuid(run_id, "run_id")
    with human_client(ctx) as client:
        data = client.request_json("POST", f"/api/v1/pdlc/changes/{clean_id}/send-back", json_body={"note": note})
    emit_change_proof(ctx, data)


@changes_group.command("prove", help="Start a 'Prove a pull request' workflow run.")
@common_options
@click.option("--pr-url", default=None, help="GitHub pull request URL.")
@click.option("--repo", default=None, help="GitHub repository slug (owner/repo); pair with --pr.")
@click.option("--pr", "pr_number", type=click.IntRange(min=1), default=None, help="Pull request number; pair with --repo.")
@click.option("--app-id", default=None, help="Optional connected PDLC app UUID.")
@click.pass_obj
def changes_prove(
    ctx: AppContext,
    pr_url: Optional[str],
    repo: Optional[str],
    pr_number: Optional[int],
    app_id: Optional[str],
) -> None:
    payload = _build_prove_payload(pr_url, repo, pr_number, app_id)
    with human_client(ctx) as client:
        data = client.request_json("POST", "/api/v1/pdlc/changes/prove", json_body=payload)
    emit_change_proof(ctx, data)


@changes_group.command("from-ticket", help="Start a 'Take a ticket to a merge' workflow run.")
@common_options
@click.argument("task_id", type=click.IntRange(min=1))
@click.option("--app-id", required=True, help="Connected PDLC app UUID.")
@click.pass_obj
def changes_from_ticket(ctx: AppContext, task_id: int, app_id: str) -> None:
    clean_app_id = validate_uuid(app_id, "app_id")
    with human_client(ctx) as client:
        data = client.request_json(
            "POST",
            "/api/v1/pdlc/changes/from-ticket",
            json_body={"app_id": clean_app_id, "ticket_id": task_id},
        )
    emit_change_proof(ctx, data)


@changes_group.command("release", help="Start a signed 'release-a-build' workflow run linked to a Change Proof run.")
@common_options
@click.argument("run_id")
@click.option("--digest", required=True, help="OCI SHA-256 artifact digest (sha256:<64 hex chars>).")
@click.option("--app-id", default=None, help="Optional connected PDLC app UUID.")
@click.option("--commit", default=None, help="Optional 40-char commit SHA.")
@click.pass_obj
def changes_release(
    ctx: AppContext,
    run_id: str,
    digest: str,
    app_id: Optional[str],
    commit: Optional[str],
) -> None:
    clean_run_id = validate_uuid(run_id, "run_id")
    body: Dict[str, Any] = {"digest": validate_digest(digest)}
    if app_id is not None:
        body["app_id"] = validate_uuid(app_id, "app_id")
    if commit is not None:
        body["commit"] = validate_commit_sha(commit)
    with human_client(ctx) as client:
        data = client.request_json("POST", f"/api/v1/pdlc/changes/{clean_run_id}/release", json_body=body)
    emit_change_proof(ctx, data)


pdlc_group.add_command(releases_group, name="releases")
pdlc_group.add_command(incidents_group, name="incidents")
pdlc_group.add_command(approval_policy_group, name="approval-policy")
pdlc_group.add_command(github_link_group, name="github-link")
pdlc_group.add_command(review_start, name="review")
pdlc_group.add_command(review_runs, name="review-runs")
pdlc_group.add_command(review_show, name="review-show")
pdlc_group.add_command(review_attestation, name="review-attestation")
pdlc_group.add_command(review_config, name="review-config")
pdlc_group.add_command(spec_group, name="spec")
pdlc_group.add_command(context_packet_group, name="context-packet")
pdlc_group.add_command(scorecard_command, name="scorecard")
pdlc_group.add_command(compound_group, name="compound")
pdlc_group.add_command(envs_group, name="envs")
pdlc_group.add_command(timeline_command, name="timeline")
pdlc_group.add_command(blueprint_group, name="blueprint")
pdlc_group.add_command(cluster_group, name="cluster")
pdlc_group.add_command(targets_group, name="targets")

__all__ = ["pdlc_group"]
