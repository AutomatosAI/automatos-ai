"""``automatos pdlc review*`` — Sovereign PR Review Bot CLI commands (PRD-323 Wave 2)."""
from __future__ import annotations

import inspect
import math
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, TypeVar

import click

from automatos_cli.commands.options import _set_attr, _set_mode, common_options
from automatos_cli.commands.pdlc_common import human_client, validate_repo_slug, validate_uuid
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError, WaitTimeoutError
from automatos_cli.exit_codes import ExitCode
from automatos_cli.output import OutputMode, emit_data

TERMINAL_STATES = frozenset({"finished", "failed", "stopped", "cancelled"})
FAILED_TERMINAL_STATES = frozenset({"failed", "stopped", "cancelled"})
_PR_URL_RE = re.compile(r"^https://github\.com/([A-Za-z0-9._-]+)/([A-Za-z0-9._-]+)/pull/([1-9][0-9]*)/?$")
_MR_URL_RE = re.compile(
    r"^https://[A-Za-z0-9.-]+(?::[0-9]{1,5})?/([A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+){1,5})/-/merge_requests/([1-9][0-9]*)/?$"
)
_PR_SHORT_RE = re.compile(r"^([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)#([1-9][0-9]*)$")
_MR_SHORT_RE = re.compile(r"^([A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+){1,5})!([1-9][0-9]*)$")

F = TypeVar("F", bound=Callable[..., Any])


def _review_start_options(fn: F) -> F:
    """Common CLI options with ``--http-timeout`` so ``--timeout`` cleanly controls ``--wait``."""
    options = [
        click.option("--json", "as_json", is_flag=True, expose_value=False, is_eager=False,
                     callback=_set_mode(OutputMode.JSON), help="Output valid JSON to stdout."),
        click.option("-q", "--quiet", is_flag=True, expose_value=False, is_eager=False,
                     callback=_set_mode(OutputMode.QUIET), help="Output primary IDs only, one per line."),
        click.option("--raw", is_flag=True, expose_value=False, is_eager=False,
                     callback=_set_mode(OutputMode.RAW), help="Output verbatim payload."),
        click.option("--profile", "opt_profile", default=None, expose_value=False,
                     callback=_set_attr("profile"), help="Named profile from config.toml."),
        click.option("--url", "opt_url", default=None, expose_value=False,
                     callback=_set_attr("url"), help="Automatos API URL override."),
        click.option("--http-timeout", "opt_http_timeout", type=float, default=None, expose_value=False,
                     callback=_set_attr("timeout"), help="Per-request HTTP timeout in seconds."),
        click.option("--allow-insecure-http", is_flag=True, expose_value=False,
                     callback=_set_attr("allow_insecure_http"), help="Allow non-HTTPS URLs outside localhost."),
        click.option("-v", "--verbose", is_flag=True, expose_value=False,
                     callback=_set_attr("verbose"), help="Print redacted request diagnostics to stderr."),
    ]
    wrapped: Any = fn
    for opt in reversed(options):
        wrapped = opt(wrapped)
    return wrapped


def _validate_gitlab_project(project: str) -> str:
    cleaned = (project or "").strip().strip("/")
    parts = cleaned.split("/")
    if len(parts) < 2 or len(parts) > 6 or any(p in ("", ".", "..") or not re.fullmatch(r"[A-Za-z0-9._-]+", p) for p in parts):
        raise ConfigError(f"Invalid GitLab project path '{project}': expected group/project.")
    return "/".join(parts)


def parse_review_target(target: str, *, forge: Optional[str] = None) -> Dict[str, Any]:
    """Parse a GitHub PR URL/slug or GitLab MR URL/slug into a review start payload."""
    cleaned = (target or "").strip()
    url_match = _PR_URL_RE.fullmatch(cleaned)
    if url_match:
        validate_repo_slug(f"{url_match.group(1)}/{url_match.group(2)}")
        return {"pr_url": cleaned}
    mr_url_match = _MR_URL_RE.fullmatch(cleaned)
    if mr_url_match:
        _validate_gitlab_project(mr_url_match.group(1))
        return {"pr_url": cleaned, "forge": "gitlab"}
    mr_short_match = _MR_SHORT_RE.fullmatch(cleaned)
    if mr_short_match:
        return {"repo": _validate_gitlab_project(mr_short_match.group(1)), "pull": int(mr_short_match.group(2)), "forge": "gitlab"}
    short_match = _PR_SHORT_RE.fullmatch(cleaned)
    if short_match:
        payload: Dict[str, Any] = {"repo": validate_repo_slug(short_match.group(1)), "pull": int(short_match.group(2))}
        if forge and forge.strip().lower() == "gitlab":
            payload["forge"] = "gitlab"
        return payload
    raise ConfigError(
        f"Invalid review target '{target}': expected GitHub PR URL (owner/repo#N) or GitLab MR URL (group/project!N)."
    )


def _client_accepts_timeout(client: Any) -> bool:
    try:
        sig = inspect.signature(client.request_json)
    except (TypeError, ValueError):
        return False
    return "timeout" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _poll_review_run(
    client: Any,
    run_id: str,
    *,
    timeout_s: float,
    poll_interval_s: float,
) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    accepts_timeout = _client_accepts_timeout(client)
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise WaitTimeoutError(f"Timed out after {timeout_s:g}s waiting for review run {run_id}.")
        kwargs: Dict[str, Any] = {"timeout": min(timeout_s, remaining)} if accepts_timeout else {}
        data = client.request_json("GET", f"/api/v1/pdlc/reviews/runs/{run_id}", **kwargs)
        if time.monotonic() > deadline:
            raise WaitTimeoutError(f"Timed out after {timeout_s:g}s waiting for review run {run_id}.")
        if not isinstance(data, dict):
            raise WaitTimeoutError(f"Review run {run_id} returned an unexpected payload.")
        state = str(data.get("state") or "").lower()
        if state in TERMINAL_STATES:
            return data
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise WaitTimeoutError(f"Timed out after {timeout_s:g}s waiting for review run {run_id} (state={state or 'unknown'}).")
        time.sleep(min(poll_interval_s, remaining))


def _emit_review_detail(ctx: AppContext, data: Any) -> None:
    if not isinstance(data, dict):
        emit_data(data, ctx.output_mode)
        return
    if ctx.output_mode != OutputMode.TABLE:
        emit_data(data, ctx.output_mode)
        return
    pull_glyph = "!" if str(data.get("forge") or "").lower() == "gitlab" else "#"
    summary_rows = [
        ("run_id", data.get("run_id")),
        ("state", data.get("state")),
        ("outcome", data.get("outcome") or "-"),
        ("repo", data.get("repo") or "-"),
        ("pull", f"{pull_glyph}{data['pull']}" if data.get("pull") is not None else "-"),
        ("commit", data.get("commit") or "-"),
        ("branch", data.get("branch") or "-"),
        ("blocking", data.get("blocking")),
        ("inline_count", data.get("inline_count", 0)),
        ("demoted_count", data.get("demoted_count", 0)),
        ("resolved_stale_count", data.get("resolved_stale_count", 0)),
        ("event", data.get("event") or "-"),
        ("review_url", data.get("review_url") or "-"),
        ("check_url", data.get("check_url") or "-"),
        ("summary", data.get("summary") or "-"),
    ]
    emit_data(data, OutputMode.TABLE, table_headers=("FIELD", "VALUE"), table_rows=summary_rows)
    findings = data.get("findings")
    if isinstance(findings, list) and findings:
        click.echo()
        finding_rows = [
            (
                str(f.get("severity") or "-").upper(),
                f"{f.get('path') or '?'}:{f.get('line') or '?'}",
                f.get("side") or "-",
                f.get("title") or "-",
            )
            for f in findings
            if isinstance(f, dict)
        ]
        emit_data(findings, OutputMode.TABLE, table_headers=("SEVERITY", "LOCATION", "SIDE", "TITLE"), table_rows=finding_rows)


@click.command("review", help="Start a Sovereign PR/MR Review Bot run for a GitHub PR or GitLab MR.")
@_review_start_options
@click.argument("target")
@click.option("--forge", type=click.Choice(["github", "gitlab"], case_sensitive=False), default=None,
              help="Explicit forge override (auto-detected from URL/syntax when omitted).")
@click.option("--wait", is_flag=True, help="Poll until the review run reaches a terminal state.")
@click.option("--timeout", "wait_timeout", type=click.FloatRange(min=0.05), default=180.0, show_default=True,
              help="Seconds to wait when --wait is set.")
@click.option("--poll-interval", type=click.FloatRange(min=0.01), default=3.0, show_default=True,
              help="Seconds between polls when --wait is set.")
@click.pass_obj
def review_start(
    ctx: AppContext,
    target: str,
    forge: Optional[str],
    wait: bool,
    wait_timeout: float,
    poll_interval: float,
) -> None:
    if not math.isfinite(wait_timeout):
        raise click.BadParameter("must be a finite number.", param_hint="--timeout")
    if not math.isfinite(poll_interval):
        raise click.BadParameter("must be a finite number.", param_hint="--poll-interval")
    payload = parse_review_target(target, forge=forge)
    with human_client(ctx) as client:
        data = client.request_json("POST", "/api/v1/pdlc/reviews/start", json_body=payload)
        if wait and isinstance(data, dict) and data.get("run_id"):
            clean_run_id = validate_uuid(str(data["run_id"]), "run_id")
            data = _poll_review_run(
                client, clean_run_id, timeout_s=wait_timeout, poll_interval_s=poll_interval,
            )
    _emit_review_detail(ctx, data)
    if wait and isinstance(data, dict) and str(data.get("state") or "").lower() in FAILED_TERMINAL_STATES:
        sys.exit(int(ExitCode.ACTION_ERROR))


@click.command("review-runs", help="List recent PR review runs and aggregate metrics.")
@common_options
@click.option("--repo", default=None, help="Filter runs by repository slug (owner/repo).")
@click.option("--limit", type=click.IntRange(1, 100), default=25, show_default=True, help="Maximum runs to return.")
@click.pass_obj
def review_runs(ctx: AppContext, repo: Optional[str], limit: int) -> None:
    params: Dict[str, Any] = {"limit": limit}
    if repo is not None:
        params["repo"] = _validate_gitlab_project(repo)
    with human_client(ctx) as client:
        data = client.request_json("GET", "/api/v1/pdlc/reviews/runs", params=params)
    raw_items = data.get("runs") if isinstance(data, dict) else None
    if not isinstance(raw_items, list) and isinstance(data, dict):
        raw_items = data.get("items")
    items: List[Dict[str, Any]] = [r for r in raw_items if isinstance(r, dict)] if isinstance(raw_items, list) else []
    rows = [
        (
            r.get("run_id"),
            r.get("state") or "-",
            r.get("repo") or "-",
            (
                f"{'!' if str(r.get('forge') or '').lower() == 'gitlab' else '#'}{r['pull']}"
                if r.get("pull") is not None
                else "-"
            ),
            r.get("blocking"),
            r.get("inline_count", 0),
            r.get("demoted_count", 0),
            r.get("event") or "-",
        )
        for r in items
    ]
    emit_data(
        data,
        ctx.output_mode,
        table_headers=("RUN_ID", "STATE", "REPO", "PR", "BLOCKING", "INLINE", "DEMOTED", "EVENT"),
        table_rows=rows,
    )


@click.command("review-show", help="Show one PR review run with its parsed findings.")
@common_options
@click.argument("run_id")
@click.pass_obj
def review_show(ctx: AppContext, run_id: str) -> None:
    clean_id = validate_uuid(run_id, "run_id")
    with human_client(ctx) as client:
        data = client.request_json("GET", f"/api/v1/pdlc/reviews/runs/{clean_id}")
    _emit_review_detail(ctx, data)


@click.command("review-attestation", help="Show and verify the PRD-313 Evidence Plane attestation for a review run.")
@common_options
@click.argument("run_id")
@click.pass_obj
def review_attestation(ctx: AppContext, run_id: str) -> None:
    clean_id = validate_uuid(run_id, "run_id")
    with human_client(ctx) as client:
        data = client.request_json("GET", f"/api/v1/pdlc/reviews/runs/{clean_id}/attestation")
    if not isinstance(data, dict) or ctx.output_mode != OutputMode.TABLE:
        emit_data(data, ctx.output_mode)
        return
    att = data.get("attestation") if isinstance(data.get("attestation"), dict) else {}
    rows = [
        ("event_id", data.get("event_id") or "-"),
        ("verified", data.get("verified")),
        ("signature_status", data.get("signature_status") or "-"),
        ("key_id", data.get("key_id") or "-"),
        ("forge", att.get("forge") or "-"),
        ("repo", att.get("repo") or "-"),
        ("pull", att.get("pull")),
        ("commit", att.get("commit") or "-"),
        ("diff_sha256", att.get("diff_sha256") or "-"),
        ("config_digest", att.get("config_digest") or "-"),
        ("attestation_sha256", att.get("attestation_sha256") or "-"),
        ("resolved_stale_count", att.get("resolved_stale_count", 0)),
    ]
    emit_data(data, OutputMode.TABLE, table_headers=("FIELD", "VALUE"), table_rows=rows)


@click.command("review-config", help="Load and display the validated .automatos-review.yaml for a repository.")
@common_options
@click.argument("repo")
@click.option("--forge", type=click.Choice(["github", "gitlab"], case_sensitive=False), default="github", show_default=True,
              help="Forge hosting the repository.")
@click.pass_obj
def review_config(ctx: AppContext, repo: str, forge: str) -> None:
    clean_forge = forge.lower()
    clean_repo = _validate_gitlab_project(repo) if clean_forge == "gitlab" else validate_repo_slug(repo)
    params: Dict[str, Any] = {"repo": clean_repo}
    if clean_forge != "github":
        params["forge"] = clean_forge
    with human_client(ctx) as client:
        data = client.request_json("GET", "/api/v1/pdlc/reviews/config", params=params)
    if not isinstance(data, dict) or ctx.output_mode != OutputMode.TABLE:
        emit_data(data, ctx.output_mode)
        return
    cfg = data.get("config") if isinstance(data.get("config"), dict) else {}
    rows = [("forge", data.get("forge") or clean_forge), ("repo", data.get("repo")), ("source", data.get("source"))]
    rows.extend((k, v) for k, v in cfg.items())
    emit_data(data, OutputMode.TABLE, table_headers=("FIELD", "VALUE"), table_rows=rows)


__all__ = [
    "parse_review_target",
    "review_attestation",
    "review_config",
    "review_runs",
    "review_show",
    "review_start",
]
