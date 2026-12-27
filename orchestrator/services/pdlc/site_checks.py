"""PRD-322 Wave 3 (US-303) — Zero-to-Site workflow checks:
`pdlc.commit-site-draft`, `pdlc.site-approval-mode`, and `pdlc.merge-site-pr`.

Leaves `github.merge`'s `TICKET_APPROVE_MERGES_PR_REPOS` and `NO_CHECKS` guards 100% untouched.
"""
from __future__ import annotations

import asyncio
import base64
import html
import json
import posixpath
from typing import Any, Dict, List, Mapping, Optional
from uuid import UUID

from sqlalchemy import func

from core import editions
from core.database.database import SessionLocal
from core.models.pdlc_apps import PdlcApp
from core.models.workflow_definitions import WorkflowRun
from modules.tools.execution.key_card import looks_like_a_key
from services import ticket_pr_merge as gh_merge
from services.git_proxy.grants import GitGrantError, validate_exact_branch
from services.native_github import find_workspace_github_app
from services.pdlc.app_yaml import AppYamlError, validate_branch_name
from services.pdlc.approvals import get_approval_policy
from services.sandbox.protocol import SandboxError, validate_commit_sha
from services.workflow_engine import cards, people
from services.workflow_engine.approval_independence import stricter_org_lock
from services.workflow_engine.checks import github as gh_checks
from services.workflow_engine.checks.base import Answer, Call, CheckFailed, NoAnswer
from services.workflow_engine.checks.github_pr import _fetch_branch_head_raw, _payload_of, _split_repo

SITE_CHECK_PERMISSION = "workspace:manage"
SITE_BRANCH_PREFIX = "automatos/task-draft-site-"
_CREATE_REF_ACTION = "GITHUB_CREATE_A_REFERENCE"
_GET_CONTENT_ACTION = "GITHUB_GET_REPOSITORY_CONTENT"
_GET_TREE_ACTION = "GITHUB_GET_A_TREE"
_PUT_FILE_ACTION = "GITHUB_CREATE_OR_UPDATE_FILE_CONTENTS"
_GET_PR_ACTION = "GITHUB_GET_A_PULL_REQUEST"
_PLATFORM_AGENT_ID = 0
_PROTECTED_BRANCHES = frozenset({"main", "master"})
_MAX_DRAFT_FILES = 25
_MAX_DRAFT_FILE_BYTES = 256 * 1024
_MAX_DRAFT_TOTAL_BYTES = 2 * 1024 * 1024
_APP_YAML_PATH = ".automatos/app.yaml"
_MINIMAL_APP_YAML = "version: 1\nsandbox_mode: none\n"


def verify_zero_sandbox_site_app_sync(
    workspace_id: UUID,
    clean_repo: str,
    *,
    expected_base: Optional[str] = None,
    expected_credential_id: Optional[int] = None,
) -> PdlcApp:
    """Case-insensitive, monorepo-safe verification that ``clean_repo`` is a ``sandbox_mode='none'`` site app."""
    db = SessionLocal()
    try:
        rows = (
            db.query(PdlcApp)
            .filter(
                PdlcApp.workspace_id == workspace_id,
                func.lower(PdlcApp.repository) == clean_repo.lower(),
            )
            .order_by(PdlcApp.folder.asc(), PdlcApp.id.asc())
            .all()
        )
        if not rows:
            raise CheckFailed(f"Repository '{clean_repo}' is not registered as a PDLC app in this workspace.")
        for row in rows:
            cfg = row.detected_config if isinstance(row.detected_config, Mapping) else {}
            if cfg.get("sandbox_mode") != "none":
                raise CheckFailed(
                    f"Zero-to-Site operations are restricted to sandbox_mode='none' site apps; "
                    f"repository '{clean_repo}' has container-sandboxed PDLC app '{row.name}'."
                )
        app = next((r for r in rows if r.folder == "."), rows[0])
        cfg = app.detected_config if isinstance(app.detected_config, Mapping) else {}
        if expected_base is not None:
            registered_base = str(app.default_branch or "main").strip()
            if expected_base != registered_base:
                raise CheckFailed(
                    f"Branch '{expected_base}' does not match registered default branch '{registered_base}' for '{clean_repo}'."
                )
        if expected_credential_id is not None:
            pinned_cred = cfg.get("deploy_credential_id")
            if isinstance(pinned_cred, bool) or not isinstance(pinned_cred, int) or pinned_cred != expected_credential_id:
                raise CheckFailed(
                    f"Credential #{expected_credential_id} does not match the pinned deploy credential for '{clean_repo}'."
                )
        return app
    finally:
        db.rollback()
        db.close()


def _validate_site_branch(branch: str, *, base: str) -> str:
    try:
        clean = validate_exact_branch(str(branch or "").strip())
    except GitGrantError as exc:
        raise CheckFailed(str(exc)) from None
    if not clean.startswith(SITE_BRANCH_PREFIX):
        raise CheckFailed(f"Site draft branch must start with '{SITE_BRANCH_PREFIX}'.")
    if clean in _PROTECTED_BRANCHES or clean == base:
        raise CheckFailed(f"Site draft branch '{clean}' cannot target protected or base branch '{base}'.")
    return clean


def _validate_draft_relpath(raw: str) -> str:
    cleaned = str(raw or "").strip()
    if not cleaned or cleaned.startswith("/") or "\\" in cleaned or "\x00" in cleaned:
        raise CheckFailed(f"Invalid draft file path '{cleaned}'.")
    norm = posixpath.normpath(cleaned)
    if norm in (".", "..") or norm.startswith("../") or "/../" in f"/{norm}/":
        raise CheckFailed(f"Draft file path '{cleaned}' escapes repository root.")
    if any(seg.startswith(".") for seg in norm.split("/")):
        raise CheckFailed(f"Draft file path '{cleaned}' cannot write hidden dotfiles.")
    return norm


def _default_site_files(title: str, summary: str) -> Dict[str, str]:
    safe_title = html.escape(title[:120] or "Draft Site")
    safe_summary = html.escape(summary[:1000] or "Published via Automatos Zero-to-Site PDLC.")
    index_html = (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
        "  <meta charset=\"utf-8\" />\n"
        "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />\n"
        f"  <title>{safe_title}</title>\n  <link rel=\"stylesheet\" href=\"styles.css\" />\n"
        "</head>\n<body>\n  <main class=\"hero\">\n"
        f"    <h1>{safe_title}</h1>\n    <p>{safe_summary}</p>\n"
        "  </main>\n</body>\n</html>\n"
    )
    styles_css = (
        ":root { color-scheme: light dark; font-family: system-ui, -apple-system, sans-serif; }\n"
        "body { margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 2rem; }\n"
        ".hero { max-width: 42rem; text-align: center; }\n"
        "h1 { font-size: clamp(2rem, 5vw, 3.25rem); margin-bottom: 0.75rem; }\n"
        "p { font-size: 1.125rem; line-height: 1.6; opacity: 0.85; }\n"
    )
    return {"index.html": index_html, "styles.css": styles_css}


def _validate_single_draft_file(raw_path: Any, content: Any) -> tuple[str, str, int]:
    if not isinstance(content, str):
        raise CheckFailed(f"Content for '{raw_path}' must be UTF-8 text.")
    if looks_like_a_key(content):
        raise CheckFailed(f"Refusing to commit secret-looking token in '{raw_path}'.")
    rel = _validate_draft_relpath(str(raw_path))
    size = len(content.encode("utf-8"))
    if size > _MAX_DRAFT_FILE_BYTES:
        raise CheckFailed(f"File '{rel}' exceeds 256 KiB draft limit.")
    return rel, content, size


def _normalize_draft_public_dir(raw: Any) -> str:
    cleaned = str(raw or "").strip().strip("/")
    if not cleaned or cleaned == ".":
        return ""
    return _validate_draft_relpath(cleaned)


def _prefix_public_dir(path: str, public_dir: str) -> str:
    if not public_dir:
        return path
    return path if path == public_dir or path.startswith(f"{public_dir}/") else f"{public_dir}/{path}"


def _parse_draft_files(call: Call) -> Dict[str, str]:
    public_dir = _normalize_draft_public_dir(call.inputs.get("public_dir"))
    raw_json = str(call.inputs.get("files_json") or "").strip()
    if not raw_json:
        title = str(call.inputs.get("site_title") or "Draft Site").strip()
        summary = str(call.inputs.get("site_summary") or "").strip()
        if looks_like_a_key(title) or looks_like_a_key(summary):
            raise CheckFailed("Site title or summary appears to contain a secret token.")
        return {_prefix_public_dir(k, public_dir): v for k, v in _default_site_files(title, summary).items()}
    try:
        parsed = json.loads(raw_json)
    except ValueError as exc:
        raise CheckFailed(f"files_json is not valid JSON: {exc}") from None
    if not isinstance(parsed, dict) or not parsed:
        raise CheckFailed("files_json must be a non-empty JSON object mapping paths to content.")
    if len(parsed) > _MAX_DRAFT_FILES:
        raise CheckFailed(f"Draft exceeds maximum of {_MAX_DRAFT_FILES} files.")
    files: Dict[str, str] = {}
    total_bytes = 0
    for raw_path, content in parsed.items():
        rel, clean_content, size = _validate_single_draft_file(raw_path, content)
        total_bytes += size
        if total_bytes > _MAX_DRAFT_TOTAL_BYTES:
            raise CheckFailed("Draft files exceed 2 MiB total size limit.")
        files[_prefix_public_dir(rel, public_dir)] = clean_content
    return files


async def _get_file_content_optional(
    executor: Any, workspace_id: UUID, *, owner: str, repo: str, path: str, ref: str
) -> Optional[tuple[str, Optional[str]]]:
    res = await executor.execute(
        action=_GET_CONTENT_ACTION,
        params={"owner": owner, "repo": repo, "path": path, "ref": ref},
        agent_id=_PLATFORM_AGENT_ID, workspace_id=workspace_id, app_name="GITHUB", skip_validation=True,
    )
    if not isinstance(res, Mapping):
        raise NoAnswer("GitHub returned an unreadable content response.")
    if not res.get("success"):
        status = res.get("status_code")
        err = str(res.get("error") or "").lower()
        if status == 404 or "not found" in err or "404" in err:
            return None
        raise NoAnswer(f"GitHub did not answer content check ({str(res.get('error') or '')[:200]}).")
    payload = _payload_of(res) or {}
    sha = str(payload.get("sha") or "").strip()
    if not sha:
        return None
    raw_content = payload.get("content")
    decoded: Optional[str] = None
    if isinstance(raw_content, str):
        try:
            decoded = base64.b64decode(raw_content.encode("ascii"), validate=False).decode("utf-8")
        except Exception:  # noqa: BLE001 — unreadable content treated as mismatch
            decoded = None
    return sha, decoded


async def _get_file_sha_optional(
    executor: Any, workspace_id: UUID, *, owner: str, repo: str, path: str, ref: str
) -> Optional[str]:
    info = await _get_file_content_optional(executor, workspace_id, owner=owner, repo=repo, path=path, ref=ref)
    return info[0] if info is not None else None


async def _ensure_branch_exists(
    executor: Any, workspace_id: UUID, *, owner: str, repo: str, branch: str, base_sha: str
) -> None:
    exists, _ = await _fetch_branch_head_raw(workspace_id, owner, repo, branch)
    if exists:
        return
    res = await executor.execute(
        action=_CREATE_REF_ACTION,
        params={"owner": owner, "repo": repo, "ref": f"refs/heads/{branch}", "sha": base_sha},
        agent_id=_PLATFORM_AGENT_ID, workspace_id=workspace_id, app_name="GITHUB", skip_validation=True,
    )
    if not isinstance(res, Mapping) or not res.get("success"):
        err = str((res or {}).get("error") or "failed to create branch ref")[:200]
        if "already exists" not in err.lower():
            raise NoAnswer(f"Could not create branch '{branch}': {err}")


async def _commit_file(
    executor: Any, workspace_id: UUID, *, owner: str, repo: str,
    branch: str, path: str, content: str, message: str,
) -> Optional[str]:
    existing_sha = await _get_file_sha_optional(
        executor, workspace_id, owner=owner, repo=repo, path=path, ref=branch
    )
    params: Dict[str, Any] = {
        "owner": owner, "repo": repo, "path": path, "branch": branch, "message": message,
        "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
    }
    if existing_sha:
        params["sha"] = existing_sha
    res = await executor.execute(
        action=_PUT_FILE_ACTION, params=params, agent_id=_PLATFORM_AGENT_ID,
        workspace_id=workspace_id, app_name="GITHUB", skip_validation=True,
    )
    if not isinstance(res, Mapping) or not res.get("success"):
        err = str((res or {}).get("error") or "file commit failed")[:200]
        raise NoAnswer(f"GitHub refused commit to '{path}' on '{branch}': {err}")
    payload = _payload_of(res) or {}
    commit_obj = payload.get("commit") if isinstance(payload.get("commit"), Mapping) else {}
    return str(commit_obj.get("sha") or "").strip() or None


async def do_commit_site_draft(call: Call) -> Answer:
    """Commit static site files strictly to `automatos/task-draft-site-*` on a registered `sandbox_mode='none'` app."""
    clean_repo, owner, repo = _split_repo(call.inputs.get("repo"))
    try:
        base = validate_branch_name(str(call.inputs.get("base") or "main"), field="base")
    except AppYamlError as exc:
        raise CheckFailed(str(exc)) from None
    branch = _validate_site_branch(str(call.inputs.get("branch") or ""), base=base)
    files = _parse_draft_files(call)
    await asyncio.to_thread(verify_zero_sandbox_site_app_sync, call.workspace_id, clean_repo, expected_base=base)

    base_exists, base_sha = await _fetch_branch_head_raw(call.workspace_id, owner, repo, base)
    if not base_exists or not base_sha:
        raise CheckFailed(f"Base branch '{base}' does not exist in '{owner}/{repo}'.")

    committed: List[str] = []
    last_sha: Optional[str] = None
    async with gh_checks._executor(call.workspace_id) as executor:
        await _ensure_branch_exists(
            executor, call.workspace_id, owner=owner, repo=repo, branch=branch, base_sha=base_sha
        )
        base_app_yaml = await _get_file_sha_optional(
            executor, call.workspace_id, owner=owner, repo=repo, path=_APP_YAML_PATH, ref=base
        )
        ordered = list(sorted(files.items()))
        if base_app_yaml is None:
            ordered.append((_APP_YAML_PATH, _MINIMAL_APP_YAML))
        for path, content in ordered:
            last_sha = await _commit_file(
                executor, call.workspace_id, owner=owner, repo=repo, branch=branch,
                path=path, content=content, message=f"chore(site): update {path} via Automatos Zero-to-Site",
            ) or last_sha
            committed.append(path)

    _, head_sha = await _fetch_branch_head_raw(call.workspace_id, owner, repo, branch)
    try:
        clean_sha = validate_commit_sha(head_sha or last_sha or "")
    except SandboxError as exc:
        raise NoAnswer(f"Could not verify committed branch head SHA: {exc}") from None
    return {"branch": branch, "commit_sha": clean_sha, "files_committed": ", ".join(committed)}


def _recorded_step_answer_sync(workspace_id: UUID, run_id: UUID, step: str) -> Optional[Dict[str, Any]]:
    db = SessionLocal()
    try:
        run = db.query(WorkflowRun).filter(WorkflowRun.id == run_id, WorkflowRun.workspace_id == workspace_id).first()
        steps = (run.record or {}).get("steps", {}) if (run and isinstance(run.record, Mapping)) else {}
        entry = steps.get(step)
        if not isinstance(entry, Mapping) or entry.get("state") != "done":
            return None
        ans = entry.get("answer") or entry.get("gave")
        return dict(ans) if isinstance(ans, Mapping) else None
    finally:
        db.rollback()
        db.close()


async def _commit_has_all_expected_files(
    workspace_id: UUID, *, owner: str, repo: str, base_sha: str, commit_sha: str, expected: Mapping[str, str]
) -> Optional[List[str]]:
    async with gh_checks._executor(workspace_id) as executor:
        base_app_yaml = await _get_file_sha_optional(
            executor, workspace_id, owner=owner, repo=repo, path=_APP_YAML_PATH, ref=base_sha
        )
        needed: Dict[str, str] = dict(sorted(expected.items()))
        if base_app_yaml is None and _APP_YAML_PATH not in needed:
            needed[_APP_YAML_PATH] = _MINIMAL_APP_YAML
        for path, want_text in needed.items():
            info = await _get_file_content_optional(
                executor, workspace_id, owner=owner, repo=repo, path=path, ref=commit_sha
            )
            if info is None or info[1] != want_text:
                return None
    return list(needed.keys())


async def already_commit_site_draft(call: Call) -> Optional[Answer]:
    """Idempotency probe: verify all expected files match content at the exact captured ``branch_sha``."""
    recorded = await asyncio.to_thread(_recorded_step_answer_sync, call.workspace_id, call.run_id, call.step)
    if recorded and recorded.get("commit_sha") and recorded.get("branch"):
        return {
            "branch": str(recorded["branch"]),
            "commit_sha": str(recorded["commit_sha"]),
            "files_committed": str(recorded.get("files_committed") or ""),
        }
    try:
        _, owner, repo = _split_repo(call.inputs.get("repo"))
        base = validate_branch_name(str(call.inputs.get("base") or "main"), field="base")
        branch = _validate_site_branch(str(call.inputs.get("branch") or ""), base=base)
        expected = _parse_draft_files(call)
    except (CheckFailed, AppYamlError):
        return None
    base_exists, base_sha = await _fetch_branch_head_raw(call.workspace_id, owner, repo, base)
    branch_exists, branch_sha = await _fetch_branch_head_raw(call.workspace_id, owner, repo, branch)
    if not (base_exists and branch_exists and branch_sha and branch_sha.lower() != base_sha.lower()):
        return None
    present = await _commit_has_all_expected_files(
        call.workspace_id, owner=owner, repo=repo, base_sha=base_sha, commit_sha=branch_sha, expected=expected,
    )
    if present is None:
        return None
    return {"branch": branch, "commit_sha": branch_sha, "files_committed": ", ".join(present)}


def _evaluate_site_approval_mode_sync(workspace_id: UUID, run_id: UUID) -> Answer:
    db = SessionLocal()
    try:
        run = db.query(WorkflowRun).filter(WorkflowRun.id == run_id, WorkflowRun.workspace_id == workspace_id).first()
        live_lock = editions.current().independent_approval_lock
        if run is not None:
            snap = cards.policy_snapshot_for_run(db, run)
            policy = str(snap.get("policy") or get_approval_policy(db, workspace_id)["policy"])
            org_lock = stricter_org_lock(snap.get("org_lock"), live_lock)
        else:
            info = get_approval_policy(db, workspace_id)
            policy = str(info["policy"])
            org_lock = stricter_org_lock(info.get("org_lock"), live_lock)
        members = people.members_of(db, workspace_id)
        active_members = len(members.roles)
        is_solo = policy == "flexible" and active_members <= 1 and org_lock == editions.LOCK_OFF
        has_github_app = find_workspace_github_app(db, workspace_id) is not None
        return {
            "policy": policy,
            "active_members": active_members,
            "org_lock": org_lock,
            "mode": "solo" if is_solo else "independent",
            "approval_step_id": "approve-live-solo" if is_solo else "approve-live-independent",
            "has_github_app": has_github_app,
        }
    finally:
        db.rollback()
        db.close()


async def do_site_approval_mode(call: Call) -> Answer:
    """Runtime check returning solo vs independent approval branch per PRD-322 D5."""
    return await asyncio.to_thread(_evaluate_site_approval_mode_sync, call.workspace_id, call.run_id)


def _pr_repo_and_branch_ok(pull: Mapping[str, Any], *, clean_repo: str) -> tuple[bool, str]:
    head = pull.get("head") if isinstance(pull.get("head"), Mapping) else {}
    base = pull.get("base") if isinstance(pull.get("base"), Mapping) else {}
    head_repo = str(((head.get("repo") or {}).get("full_name") if isinstance(head.get("repo"), Mapping) else "") or "").strip()
    base_repo = str(((base.get("repo") or {}).get("full_name") if isinstance(base.get("repo"), Mapping) else "") or "").strip()
    if head_repo.lower() != clean_repo.lower() or base_repo.lower() != clean_repo.lower():
        return False, "Refusing to merge a pull request from a fork or different repository."
    head_ref = str(head.get("ref") or "").strip()
    if not head_ref.startswith(SITE_BRANCH_PREFIX):
        return False, f"Refusing to merge branch '{head_ref}'; expected prefix '{SITE_BRANCH_PREFIX}'."
    return True, ""


def _verify_site_pr_mergeable(pull: Mapping[str, Any], *, clean_repo: str, commit: str, into: str) -> None:
    if pull.get("merged") is True:
        raise CheckFailed("Pull request was already merged.")
    if pull.get("state") != "open":
        raise CheckFailed("Pull request is closed on GitHub.")
    if pull.get("draft") is True:
        raise CheckFailed("Pull request is still marked as draft.")
    if pull.get("mergeable") is False:
        raise CheckFailed("Pull request has merge conflicts on GitHub.")
    ok, reason = _pr_repo_and_branch_ok(pull, clean_repo=clean_repo)
    if not ok:
        raise CheckFailed(reason)
    base_ref = gh_merge.base_branch(pull) or ""
    if base_ref != into:
        raise CheckFailed(f"Pull request targets '{base_ref}', not expected branch '{into}'.")
    head_sha = gh_merge.head_sha(pull) or ""
    if head_sha.lower() != commit.lower():
        raise CheckFailed(f"Pull request head moved to '{head_sha[:12]}', not pinned commit '{commit[:12]}'.")


async def do_merge_site_pr(call: Call) -> Answer:
    """Commit-pinned merge strictly for registered ``sandbox_mode='none'`` site apps (PRD-322 US-303)."""
    if not editions.current().core_pr_merge:
        raise CheckFailed(f"The pull request was not merged: {gh_merge.ENTERPRISE_MERGE_DISABLED}")
    clean_repo, owner, repo = _split_repo(call.inputs.get("repo"))
    try:
        pull_num = int(call.inputs.get("number") or 0)
        commit = validate_commit_sha(str(call.inputs.get("commit") or "").strip())
        into = validate_branch_name(str(call.inputs.get("into") or ""), field="into")
    except (SandboxError, AppYamlError, TypeError, ValueError) as exc:
        raise CheckFailed(str(exc)) from None
    if pull_num < 1:
        raise CheckFailed("Pull request number must be a positive integer.")

    await asyncio.to_thread(verify_zero_sandbox_site_app_sync, call.workspace_id, clean_repo, expected_base=into)

    async with gh_checks._executor(call.workspace_id) as executor:
        pr_data, err = await gh_merge.ask_github(
            executor, call.workspace_id, _GET_PR_ACTION, {"owner": owner, "repo": repo, "pull_number": pull_num}
        )
        if pr_data is None:
            raise NoAnswer(f"Could not read pull request #{pull_num}: {err}")
        _verify_site_pr_mergeable(pr_data, clean_repo=clean_repo, commit=commit, into=into)
        answer, merge_err = await gh_merge.ask_github(
            executor,
            call.workspace_id,
            gh_merge.MERGE_PULL_REQUEST,
            {"owner": owner, "repo": repo, "pull_number": pull_num, "merge_method": gh_merge.MERGE_METHOD, "sha": commit},
        )
    if answer is None or answer.get("merged") is not True:
        raise NoAnswer(gh_merge.MERGE_REFUSED.format(error=merge_err or gh_merge.said((answer or {}).get("message"))))
    return {"merged_as": str(answer.get("sha") or commit), "commit_sha": commit}


async def already_merge_site_pr(call: Call) -> Optional[Answer]:
    """Read-only recovery probe for ``pdlc.merge-site-pr`` (does not discard a real merge on later policy drift)."""
    try:
        clean_repo, owner, repo = _split_repo(call.inputs.get("repo"))
        pull_num = int(call.inputs.get("number") or 0)
        commit = validate_commit_sha(str(call.inputs.get("commit") or "").strip())
        into = validate_branch_name(str(call.inputs.get("into") or ""), field="into")
    except (CheckFailed, SandboxError, AppYamlError, TypeError, ValueError):
        return None
    if pull_num < 1:
        return None
    async with gh_checks.reading(call.workspace_id) as ask:
        pull = await ask(_GET_PR_ACTION, {"owner": owner, "repo": repo, "pull_number": pull_num})
    head_sha = gh_merge.head_sha(pull)
    base_ref = gh_merge.base_branch(pull)
    if not isinstance(pull.get("merged"), bool) or head_sha is None or base_ref is None:
        raise NoAnswer(gh_merge.UNREADABLE)
    ok, _ = _pr_repo_and_branch_ok(pull, clean_repo=clean_repo)
    if not ok or not pull["merged"] or head_sha.lower() != commit.lower() or base_ref != into:
        return None
    return {"merged_as": str(pull.get("merge_commit_sha") or commit), "commit_sha": commit}


__all__ = [
    "SITE_BRANCH_PREFIX",
    "SITE_CHECK_PERMISSION",
    "already_commit_site_draft",
    "already_merge_site_pr",
    "do_commit_site_draft",
    "do_merge_site_pr",
    "do_site_approval_mode",
    "verify_zero_sandbox_site_app_sync",
]
