"""PRD-321 US-108: Branch-scoped GitHub commit check (`github.commit-check`) and branch protection inspection.

Posts ``automatos/approved (<branch>)`` on one exact commit SHA using the workspace's
connected GitHub App installation, ignores check runs created by any other app, withdraws
via ``conclusion="cancelled"`` on retarget/rollback, and inspects GitHub branch protection
and rulesets to verify both the branch-scoped check name and the Automatos App ID lock.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.parse import quote
from uuid import UUID

import httpx

from core.credentials.drivers.github_app import (
    GitHubAppError,
    mint_installation_token,
    normalize_api_base_url,
)
from core.database.database import SessionLocal
from services.git_proxy.grants import GitGrantError, validate_repo_slug
from services.native_github import _github_request, find_workspace_github_app
from services.pdlc.app_yaml import AppYamlError, validate_branch_name
from services.sandbox.protocol import SandboxError, validate_commit_sha

CHECK_NAME_TEMPLATE = "automatos/approved ({branch})"
COMMIT_CHECK_PERMISSION = "workspace:manage"
ALLOWED_CHECK_CONCLUSIONS = frozenset({"success", "neutral", "failure", "cancelled"})
_CHECK_NAME_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_TRANSPORT_OVERRIDE: Optional[httpx.AsyncBaseTransport] = None


class GithubCheckFailedError(RuntimeError):
    """Non-retryable GitHub commit-check failure (configuration, validation, or missing app)."""


class GithubCheckTransientError(RuntimeError):
    """Retryable GitHub API failure when reading/posting/withdrawing commit checks."""


def commit_check_name(branch: str) -> str:
    """Return the branch-scoped GitHub check name ``automatos/approved (<branch>)``."""
    clean_branch = validate_branch_name(branch, field="branch")
    return CHECK_NAME_TEMPLATE.format(branch=clean_branch)


def _resolve_check_name(branch: str, check_name: Optional[str]) -> str:
    if check_name is None:
        return commit_check_name(branch)
    clean = str(check_name).strip()
    if not clean or len(clean) > 120 or _CHECK_NAME_CTRL_RE.search(clean):
        raise GithubCheckFailedError("check_name must be 1..120 characters with no control characters.")
    if clean.lower().startswith("automatos/approved"):
        raise GithubCheckFailedError("Explicit check_name cannot start with reserved prefix 'automatos/approved'.")
    return clean


def _validate_conclusion(conclusion: str) -> str:
    clean = str(conclusion or "").strip().lower()
    if clean not in ALLOWED_CHECK_CONCLUSIONS:
        allowed = ", ".join(sorted(ALLOWED_CHECK_CONCLUSIONS))
        raise GithubCheckFailedError(f"Check run conclusion '{clean}' must be one of: {allowed}.")
    return clean


def _validate_target(repo: str, commit: str, branch: str) -> Tuple[str, str, str, str, str]:
    try:
        clean_repo = validate_repo_slug(repo)
        clean_commit = validate_commit_sha(commit)
        clean_branch = validate_branch_name(branch, field="branch")
    except (GitGrantError, SandboxError, AppYamlError) as exc:
        raise GithubCheckFailedError(str(exc)) from None
    owner, name = clean_repo.split("/", 1)
    return clean_repo, owner, name, clean_commit, clean_branch


async def _mint_token(
    workspace_id: UUID,
    repo: str,
    permissions: Mapping[str, str],
    *,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> Tuple[str, str, int]:
    """Return ``(token, api_base_url, our_app_id)`` for the workspace's connected GitHub App."""
    db = SessionLocal()
    try:
        found = find_workspace_github_app(db, workspace_id)
        if found is None:
            raise GithubCheckFailedError("GitHub App is not connected for this workspace.")
        cred, fields = found
        base = normalize_api_base_url(fields.get("api_base_url"))
        app_id_str = str(fields["app_id"]).strip()
        try:
            app_id_int = int(app_id_str)
        except ValueError as exc:
            raise GithubCheckFailedError(f"Invalid GitHub App app_id '{app_id_str}'.") from exc
        try:
            minted = await mint_installation_token(
                app_id=app_id_str,
                private_key_pem=str(fields["private_key_pem"]),
                installation_id=str(fields["installation_id"]),
                api_base_url=base,
                repository=repo,
                permissions=permissions,
                allowed_repositories=fields.get("allowed_repositories"),
                transport=transport or _TRANSPORT_OVERRIDE,
                db=db,
                credential=cred,
                workspace_id=workspace_id,
            )
        except GitHubAppError as exc:
            raise GithubCheckFailedError(str(exc)) from None
        return minted.token, base, app_id_int
    finally:
        db.close()


def _matches_our_approved_run(
    run: Mapping[str, Any],
    *,
    our_app_id: int,
    expected_name: str,
    commit: str,
    conclusions: frozenset[str] = frozenset({"success"}),
) -> bool:
    app_info = run.get("app") if isinstance(run.get("app"), Mapping) else {}
    run_app_id = app_info.get("id")
    if run_app_id is None or str(run_app_id).strip() != str(our_app_id):
        return False
    if run.get("name") != expected_name:
        return False
    if str(run.get("head_sha") or "").lower() != commit.lower():
        return False
    return run.get("status") == "completed" and str(run.get("conclusion") or "").lower() in conclusions


async def _find_all_our_commit_checks(
    workspace_id: UUID,
    repo: str,
    commit: str,
    branch: str,
    *,
    check_name: Optional[str] = None,
    conclusions: frozenset[str] = frozenset({"success"}),
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> List[Dict[str, Any]]:
    """Return all completed check runs owned by OUR GitHub App for ``(commit, check_name)``."""
    clean_repo, owner, name, clean_commit, clean_branch = _validate_target(repo, commit, branch)
    expected_name = _resolve_check_name(clean_branch, check_name)
    token, base, our_app_id = await _mint_token(
        workspace_id, clean_repo, {"checks": "read"}, transport=transport,
    )
    query = f"check_name={quote(expected_name, safe='')}&app_id={our_app_id}&per_page=100"
    url = f"{base}/repos/{owner}/{name}/commits/{clean_commit}/check-runs?{query}"
    resp = await _github_request("GET", url, token, transport=transport or _TRANSPORT_OVERRIDE)
    if not 200 <= resp.status_code < 300:
        raise GithubCheckTransientError(f"GitHub check-runs read failed (HTTP {resp.status_code}).")
    payload = resp.json() if resp.content else {}
    runs = payload.get("check_runs") if isinstance(payload, Mapping) else None
    if not isinstance(runs, list):
        raise GithubCheckTransientError("GitHub check-runs response was unreadable.")
    matches: List[Dict[str, Any]] = []
    for item in runs:
        if isinstance(item, Mapping) and _matches_our_approved_run(
            item, our_app_id=our_app_id, expected_name=expected_name, commit=clean_commit,
            conclusions=conclusions,
        ):
            matches.append({
                "check_run_id": int(item["id"]),
                "name": expected_name,
                "commit": clean_commit,
                "branch": clean_branch,
                "conclusion": str(item.get("conclusion") or "success").lower(),
                "html_url": str(item.get("html_url") or ""),
            })
    return matches


async def find_our_commit_check(
    workspace_id: UUID,
    repo: str,
    commit: str,
    branch: str,
    *,
    check_name: Optional[str] = None,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> Optional[Dict[str, Any]]:
    """Return existing completed/success check run owned by OUR GitHub App, or None."""
    matches = await _find_all_our_commit_checks(
        workspace_id, repo, commit, branch, check_name=check_name, transport=transport,
    )
    return matches[0] if matches else None


def _build_check_run_body(
    *,
    expected_name: str,
    clean_commit: str,
    clean_branch: str,
    clean_conclusion: str,
    approvers: str,
    run_id: UUID,
    title: Optional[str],
    summary: Optional[str],
) -> Dict[str, Any]:
    from services.pdlc.app_check import redact_secrets

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    approver_list = redact_secrets((approvers or "").strip() or "workspace approvers")
    out_title = redact_secrets((title or "").strip() or f"Approved for {clean_branch}")
    out_summary = redact_secrets((summary or "").strip() or (
        f"Approved in Automatos by: {approver_list}\n"
        f"Workflow run: {run_id}\n"
        f"Commit: {clean_commit}\n"
        f"Target branch: {clean_branch}"
    ))
    return {
        "name": expected_name,
        "head_sha": clean_commit,
        "status": "completed",
        "conclusion": clean_conclusion,
        "completed_at": now_iso,
        "external_id": str(run_id),
        "output": {"title": out_title, "summary": out_summary},
    }


async def post_commit_check(
    workspace_id: UUID,
    repo: str,
    commit: str,
    branch: str,
    approvers: str,
    *,
    run_id: UUID,
    check_name: Optional[str] = None,
    conclusion: str = "success",
    title: Optional[str] = None,
    summary: Optional[str] = None,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> Dict[str, Any]:
    """Post a completed GitHub check run (defaults to ``automatos/approved (<branch>)`` / ``success``)."""
    clean_repo, owner, name, clean_commit, clean_branch = _validate_target(repo, commit, branch)
    expected_name = _resolve_check_name(clean_branch, check_name)
    clean_conclusion = _validate_conclusion(conclusion)
    token, base, _ = await _mint_token(
        workspace_id, clean_repo, {"checks": "write"}, transport=transport,
    )
    body = _build_check_run_body(
        expected_name=expected_name,
        clean_commit=clean_commit,
        clean_branch=clean_branch,
        clean_conclusion=clean_conclusion,
        approvers=approvers,
        run_id=run_id,
        title=title,
        summary=summary,
    )
    url = f"{base}/repos/{owner}/{name}/check-runs"
    resp = await _github_request("POST", url, token, json_body=body, transport=transport or _TRANSPORT_OVERRIDE)
    if not 200 <= resp.status_code < 300:
        raise GithubCheckTransientError(f"GitHub check-run creation failed (HTTP {resp.status_code}).")
    data = resp.json() if resp.content else {}
    return {
        "check_run_id": int(data.get("id") or 0),
        "name": expected_name,
        "commit": clean_commit,
        "branch": clean_branch,
        "conclusion": clean_conclusion,
        "html_url": str(data.get("html_url") or ""),
    }


async def withdraw_commit_check(
    workspace_id: UUID,
    repo: str,
    commit: str,
    branch: str,
    *,
    reason: str = "",
    check_name: Optional[str] = None,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> bool:
    """Cancel ALL existing matching check runs owned by our GitHub App."""
    target_conclusions = (
        frozenset({"success", "neutral", "failure"})
        if check_name is not None
        else frozenset({"success"})
    )
    matches = await _find_all_our_commit_checks(
        workspace_id, repo, commit, branch,
        check_name=check_name, conclusions=target_conclusions, transport=transport,
    )
    if not matches:
        return False
    clean_repo, owner, name, _, clean_branch = _validate_target(repo, commit, branch)
    token, base, _ = await _mint_token(
        workspace_id, clean_repo, {"checks": "write"}, transport=transport,
    )
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    body = {
        "status": "completed",
        "conclusion": "cancelled",
        "completed_at": now_iso,
        "output": {
            "title": f"Approval withdrawn for {clean_branch}",
            "summary": reason or "Approval withdrawn because the pull request was retargeted or the run stopped.",
        },
    }
    for run in matches:
        url = f"{base}/repos/{owner}/{name}/check-runs/{run['check_run_id']}"
        resp = await _github_request("PATCH", url, token, json_body=body, transport=transport or _TRANSPORT_OVERRIDE)
        if not 200 <= resp.status_code < 300:
            raise GithubCheckTransientError(f"GitHub check-run withdrawal failed (HTTP {resp.status_code}).")
    return True


def _check_entry_matches(
    entry: Any, *, expected_name: str, our_app_id: int, app_id_key: str,
) -> Tuple[bool, bool]:
    if not isinstance(entry, Mapping) or entry.get("context") != expected_name:
        return False, False
    raw_id = entry.get(app_id_key)
    return True, (raw_id is not None and str(raw_id) == str(our_app_id))


def _inspect_classic_protection(
    data: Any, *, expected_name: str, our_app_id: int,
) -> Tuple[bool, bool]:
    if not isinstance(data, Mapping):
        return False, False
    rsc = data.get("required_status_checks")
    if not isinstance(rsc, Mapping):
        return False, False
    requires_check = any(str(c) == expected_name for c in (rsc.get("contexts") or ()))
    requires_our_app = False
    for entry in rsc.get("checks") or ():
        hit, locked = _check_entry_matches(entry, expected_name=expected_name, our_app_id=our_app_id, app_id_key="app_id")
        requires_check = requires_check or hit
        requires_our_app = requires_our_app or locked
    return requires_check, requires_our_app


def _inspect_rulesets(
    data: Any, *, expected_name: str, our_app_id: int,
) -> Tuple[bool, bool]:
    if not isinstance(data, list):
        return False, False
    requires_check = False
    requires_our_app = False
    for rule in data:
        if not isinstance(rule, Mapping) or rule.get("type") != "required_status_checks":
            continue
        params = rule.get("parameters") if isinstance(rule.get("parameters"), Mapping) else {}
        for entry in params.get("required_status_checks") or ():
            hit, locked = _check_entry_matches(
                entry, expected_name=expected_name, our_app_id=our_app_id, app_id_key="integration_id",
            )
            requires_check = requires_check or hit
            requires_our_app = requires_our_app or locked
    return requires_check, requires_our_app


async def _fetch_protection_payloads(
    base: str, owner: str, name: str, branch: str, token: str, transport: Optional[httpx.AsyncBaseTransport],
) -> Tuple[Optional[Any], Optional[Any], Optional[str]]:
    encoded_branch = quote(branch, safe="")
    classic_resp = await _github_request(
        "GET", f"{base}/repos/{owner}/{name}/branches/{encoded_branch}/protection",
        token, transport=transport,
    )
    rules_resp = await _github_request(
        "GET", f"{base}/repos/{owner}/{name}/rules/branches/{encoded_branch}",
        token, transport=transport,
    )
    classic = classic_resp.json() if 200 <= classic_resp.status_code < 300 and classic_resp.content else None
    rules = rules_resp.json() if 200 <= rules_resp.status_code < 300 and rules_resp.content else None
    statuses = {classic_resp.status_code, rules_resp.status_code}
    if 403 in statuses and classic is None and rules is None:
        return None, None, "GitHub App lacks administration:read permission to inspect branch protection."
    if classic is None and rules is None and not statuses <= {404}:
        return None, None, f"GitHub branch protection lookup failed (HTTP {classic_resp.status_code}/{rules_resp.status_code})."
    return classic, rules, None


async def check_branch_protection(
    workspace_id: UUID,
    repo: str,
    branch: str,
    *,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> Dict[str, Any]:
    """Inspect classic branch protection and rulesets for ``automatos/approved (<branch>)`` + app lock."""
    clean_repo = validate_repo_slug(repo)
    clean_branch = validate_branch_name(branch, field="branch")
    owner, name = clean_repo.split("/", 1)
    expected_name = commit_check_name(clean_branch)
    used_transport = transport or _TRANSPORT_OVERRIDE

    try:
        token, base, our_app_id = await _mint_token(
            workspace_id, clean_repo, {"administration": "read"}, transport=used_transport,
        )
    except (GithubCheckFailedError, GitHubAppError, httpx.HTTPError, ValueError) as exc:
        return _protection_result(
            clean_repo, clean_branch, expected_name, None, False, False, [str(exc)],
        )

    try:
        classic, rules, fetch_error = await _fetch_protection_payloads(
            base, owner, name, clean_branch, token, used_transport,
        )
    except (httpx.HTTPError, GitHubAppError, ValueError) as exc:
        return _protection_result(
            clean_repo, clean_branch, expected_name, our_app_id, False, False,
            [f"Could not read GitHub branch protection ({exc})."],
        )
    if fetch_error:
        return _protection_result(
            clean_repo, clean_branch, expected_name, our_app_id, False, False, [fetch_error],
        )

    c_chk, c_app = _inspect_classic_protection(classic, expected_name=expected_name, our_app_id=our_app_id)
    r_chk, r_app = _inspect_rulesets(rules, expected_name=expected_name, our_app_id=our_app_id)
    requires_check = c_chk or r_chk
    requires_our_app = c_app or r_app

    reasons: List[str] = []
    if not requires_check:
        reasons.append(f"Branch '{clean_branch}' does not require the check '{expected_name}'.")
    elif not requires_our_app:
        reasons.append(
            f"Required check '{expected_name}' is not locked to the Automatos GitHub App (app_id={our_app_id})."
        )
    return _protection_result(
        clean_repo, clean_branch, expected_name, our_app_id, requires_check, requires_our_app, reasons,
    )


def _protection_result(
    repo: str,
    branch: str,
    expected_name: str,
    app_id: Optional[int],
    requires_check: bool,
    requires_our_app: bool,
    missing_reasons: List[str],
) -> Dict[str, Any]:
    protected = bool(requires_check and requires_our_app)
    return {
        "repository": repo,
        "branch": branch,
        "status": "protected" if protected else "not protected",
        "protected": protected,
        "requires_check": requires_check,
        "requires_our_app": requires_our_app,
        "expected_check_name": expected_name,
        "expected_app_id": app_id,
        "missing_reasons": missing_reasons,
    }
