"""PRD-325 Wave 3: GitHub protected base-ref snapshot, draft PR creation, and merge reconciliation."""

from __future__ import annotations

import base64
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from services.pdlc.base_ref_files import (
    MAX_BASE_FILE_BYTES,
    BaseRefError,
    InMemoryBaseRefProvider,
    _decode_github_blob,
    fetch_github_base_files,
    unwrap_github_payload,
    validate_protected_ref,
    validate_repo_relpath,
)
from services.ticket_pull_request import parse_pull_request_url
from services.workflow_engine.checks import github as gh
from services.workflow_engine.checks.github_pr import (
    CREATE_PR_ACTION,
    GET_BRANCH_ACTION,
    GET_FILE_CONTENT_ACTION,
    GET_PULL_REQUEST_ACTION,
)

_GET_TREE_ACTION = "GITHUB_GET_A_TREE"
_CREATE_REF_ACTION = "GITHUB_CREATE_A_REFERENCE"
_PUT_FILE_ACTION = "GITHUB_CREATE_OR_UPDATE_FILE_CONTENTS"
_PLATFORM_AGENT_ID = 0


class CompoundGitHubError(RuntimeError):
    """Raised when a GitHub operation for Compound Learning fails."""


class _InventoryBaseRefProvider(InMemoryBaseRefProvider):
    """In-memory snapshot backed by a full protected base-tree file inventory."""

    def __init__(
        self,
        files: Mapping[str, str],
        *,
        base_ref: str,
        tree_paths: Sequence[str] = (),
    ) -> None:
        super().__init__(files, base_ref=base_ref)
        all_paths = set(self._files)
        for p in tree_paths:
            try:
                all_paths.add(validate_repo_relpath(p))
            except BaseRefError:
                continue
        self._tree_paths = tuple(sorted(all_paths))

    def list_files(self, prefixes: Sequence[str] = ()) -> List[str]:
        if not prefixes:
            return list(self._tree_paths)
        norm = tuple(p.strip("/") for p in prefixes if p.strip("/"))
        return [f for f in self._tree_paths if any(f == pre or f.startswith(pre + "/") for pre in norm)]


async def _fetch_tree_paths(workspace_id: UUID, owner: str, name: str, base_ref: str) -> List[str]:
    async with gh.reading(workspace_id) as ask:
        branch_res = await ask(GET_BRANCH_ACTION, {"owner": owner, "repo": name, "branch": base_ref})
        branch = unwrap_github_payload(branch_res)
        commit_sha = ""
        if isinstance(branch, Mapping):
            commit = branch.get("commit")
            commit_sha = str(commit.get("sha") or "") if isinstance(commit, Mapping) else ""
        if not commit_sha:
            raise BaseRefError(f"Could not resolve protected branch '{base_ref}' commit SHA.")
        tree_res = await ask(_GET_TREE_ACTION, {"owner": owner, "repo": name, "tree_sha": commit_sha, "recursive": "1"})
    tree = unwrap_github_payload(tree_res)
    if isinstance(tree, Mapping) and tree.get("truncated") is True:
        raise BaseRefError(
            f"GitHub tree listing at '{base_ref}' was truncated; refusing partial repository inventory."
        )
    entries = tree.get("tree") if isinstance(tree, Mapping) else None
    if not isinstance(entries, list):
        raise BaseRefError("GitHub tree listing returned an unreadable response.")
    return [str(e["path"]) for e in entries if isinstance(e, Mapping) and e.get("type") == "blob" and e.get("path")]


async def fetch_protected_base_snapshot(
    workspace_id: UUID,
    owner: str,
    name: str,
    base_ref: str,
    extra_paths: Sequence[str] = (),
) -> InMemoryBaseRefProvider:
    """Fetch complete tree inventory + core governance/capability files strictly at ``base_ref``."""
    safe_ref = validate_protected_ref(base_ref)
    try:
        tree_paths = await _fetch_tree_paths(workspace_id, owner, name, safe_ref)
    except BaseRefError:
        raise
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        raise BaseRefError(f"Failed to list protected base tree at '{safe_ref}': {exc}") from None
    cap_docs = [p for p in tree_paths if p.startswith("docs/specs/capabilities/") and p.endswith(".md")]
    targets = list(dict.fromkeys([".automatos/app.yaml", "AGENTS.md", "CLAUDE.md", *cap_docs, *extra_paths]))
    provider = await fetch_github_base_files(workspace_id, owner, name, safe_ref, targets, raise_on_error=True)
    files = {p: txt for p in targets if (txt := provider.read_text(p)) is not None}
    return _InventoryBaseRefProvider(files, base_ref=safe_ref, tree_paths=tree_paths)


async def fetch_single_base_file(
    workspace_id: UUID,
    owner: str,
    name: str,
    base_ref: str,
    rel_path: str,
) -> Tuple[str, Optional[str]]:
    """Fetch one file's UTF-8 content and blob SHA from ``base_ref`` (empty string if 404)."""
    safe_ref = validate_protected_ref(base_ref)
    clean = validate_repo_relpath(rel_path)
    async with gh.reading(workspace_id) as ask:
        try:
            res = await ask(GET_FILE_CONTENT_ACTION, {"owner": owner, "repo": name, "path": clean, "ref": safe_ref})
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            text = str(exc).lower()
            if "404" in text or "not found" in text:
                return "", None
            raise CompoundGitHubError(f"Failed to read '{clean}' from '{safe_ref}': {exc}") from None
    payload = unwrap_github_payload(res)
    if isinstance(payload, Mapping):
        reported_size = payload.get("size")
        if isinstance(reported_size, int) and not isinstance(reported_size, bool) and reported_size > MAX_BASE_FILE_BYTES:
            raise CompoundGitHubError(
                f"Refusing to patch '{clean}' because file size ({reported_size} bytes) exceeds safe limit ({MAX_BASE_FILE_BYTES} bytes)."
            )
        raw_content = payload.get("content")
        if isinstance(raw_content, str):
            enc = str(payload.get("encoding") or "").lower()
            raw_bytes = (
                base64.b64decode(raw_content.encode("ascii"), validate=False)
                if enc == "base64"
                else raw_content.encode("utf-8")
            )
            if len(raw_bytes) > MAX_BASE_FILE_BYTES:
                raise CompoundGitHubError(
                    f"Refusing to patch '{clean}' because decoded size ({len(raw_bytes)} bytes) exceeds safe limit ({MAX_BASE_FILE_BYTES} bytes)."
                )
    content = _decode_github_blob(payload) or ""
    blob_sha = str(payload.get("sha") or "") or None if isinstance(payload, Mapping) else None
    return content, blob_sha


async def _create_branch_and_commit(
    executor: Any,
    workspace_id: UUID,
    owner: str,
    name: str,
    *,
    base_branch: str,
    branch_name: str,
    target_path: str,
    content: str,
    existing_sha: Optional[str],
    commit_message: str,
) -> None:
    branch_res = await executor.execute(
        action=GET_BRANCH_ACTION, params={"owner": owner, "repo": name, "branch": base_branch},
        agent_id=_PLATFORM_AGENT_ID, workspace_id=workspace_id, app_name="GITHUB", skip_validation=True,
    )
    if not isinstance(branch_res, Mapping) or not branch_res.get("success"):
        raise CompoundGitHubError(
            f"Failed to resolve base branch '{base_branch}': {(branch_res or {}).get('error') if isinstance(branch_res, Mapping) else 'unreadable response'}"
        )
    branch = unwrap_github_payload(branch_res)
    commit = branch.get("commit") if isinstance(branch, Mapping) else None
    base_sha = str(commit.get("sha") or "") if isinstance(commit, Mapping) else ""
    if not base_sha:
        raise CompoundGitHubError(f"Could not resolve base branch '{base_branch}' SHA.")
    ref_res = await executor.execute(
        action=_CREATE_REF_ACTION,
        params={"owner": owner, "repo": name, "ref": f"refs/heads/{branch_name}", "sha": base_sha},
        agent_id=_PLATFORM_AGENT_ID, workspace_id=workspace_id, app_name="GITHUB", skip_validation=True,
    )
    if not isinstance(ref_res, Mapping) or not ref_res.get("success"):
        raise CompoundGitHubError(f"Failed to create branch '{branch_name}': {(ref_res or {}).get('error')}")
    put_params: Dict[str, object] = {
        "owner": owner, "repo": name, "path": target_path, "branch": branch_name,
        "message": commit_message, "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
    }
    if existing_sha:
        put_params["sha"] = existing_sha
    put_res = await executor.execute(
        action=_PUT_FILE_ACTION, params=put_params,
        agent_id=_PLATFORM_AGENT_ID, workspace_id=workspace_id, app_name="GITHUB", skip_validation=True,
    )
    if not isinstance(put_res, Mapping) or not put_res.get("success"):
        raise CompoundGitHubError(f"Failed to commit '{target_path}': {(put_res or {}).get('error')}")


async def open_compound_draft_pr(
    workspace_id: UUID,
    owner: str,
    name: str,
    *,
    base_branch: str,
    branch_name: str,
    target_path: str,
    content: str,
    existing_sha: Optional[str],
    commit_message: str,
    pr_title: str,
    pr_body: str,
) -> str:
    """Create a branch, commit ``target_path``, and open a real draft PR on GitHub. Returns HTML URL."""
    async with gh._executor(workspace_id) as executor:
        await _create_branch_and_commit(
            executor, workspace_id, owner, name, base_branch=base_branch, branch_name=branch_name,
            target_path=target_path, content=content, existing_sha=existing_sha, commit_message=commit_message,
        )
        pr_res = await executor.execute(
            action=CREATE_PR_ACTION,
            params={"owner": owner, "repo": name, "title": pr_title, "head": branch_name, "base": base_branch, "body": pr_body, "draft": True},
            agent_id=_PLATFORM_AGENT_ID, workspace_id=workspace_id, app_name="GITHUB", skip_validation=True,
        )
    if not isinstance(pr_res, Mapping) or not pr_res.get("success"):
        raise CompoundGitHubError(
            f"Failed to open draft PR on '{owner}/{name}': {(pr_res or {}).get('error') if isinstance(pr_res, Mapping) else 'unreadable response'}"
        )
    pr_payload = unwrap_github_payload(pr_res)
    html_url = str(pr_payload.get("html_url") or pr_payload.get("url") or "").strip() if isinstance(pr_payload, Mapping) else ""
    if not html_url.startswith("https://"):
        raise CompoundGitHubError("GitHub draft PR creation succeeded without returning an HTTPS PR URL.")
    return html_url


async def check_pr_merged(workspace_id: UUID, pr_url: str) -> Tuple[bool, Optional[str]]:
    """Query GitHub to verify whether ``pr_url`` is merged."""
    addr = parse_pull_request_url(pr_url)
    if addr is None:
        raise CompoundGitHubError(f"Cannot reconcile non-GitHub PR URL '{pr_url}'.")
    async with gh.reading(workspace_id) as ask:
        res = await ask(GET_PULL_REQUEST_ACTION, {"owner": addr.owner, "repo": addr.repo, "pull_number": addr.number})
    payload = unwrap_github_payload(res)
    if not isinstance(payload, Mapping) or not isinstance(payload.get("merged"), bool):
        raise CompoundGitHubError("GitHub PR status response was unreadable.")
    merge_sha = str(payload.get("merge_commit_sha") or "") or None
    return bool(payload["merged"]), merge_sha


__all__ = [
    "CompoundGitHubError",
    "check_pr_merged",
    "fetch_protected_base_snapshot",
    "fetch_single_base_file",
    "open_compound_draft_pr",
]
