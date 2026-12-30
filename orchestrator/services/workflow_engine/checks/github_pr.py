"""PRD-321 Wave 2A GitHub checks: `github.branch-head`, `github.open-draft-pr`, `github.pr-diff`, `github.mark-pr-ready`.

Enforces Rule 4 (engine reads authoritative head commit from GitHub, never trusts an agent's
claim), Rule 3 (draft PR heads must be under ``automatos/task-*`` and distinct from base),
Rule 10 (diffs are redacted, bounded, and fenced as untrusted data), and TOCTOU revision
consistency across PR file pagination.
"""

from __future__ import annotations

import base64
import json
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

from modules.tools.untrusted_output import fence_external_tool_output
from services.git_proxy.grants import GitGrantError, validate_exact_branch, validate_repo_slug
from services.pdlc.app_check import redact_secrets
from services.pdlc.app_yaml import AppYamlError, validate_branch_name
from services.pdlc.pr_diff_mapper import parse_unified_diff
from services.pdlc.pr_review_bot import build_standards_context
from services.sandbox.protocol import SandboxError, truncate_output, validate_commit_sha
from services.workflow_engine.checks.base import Answer, Call, Check, CheckFailed, NoAnswer
from services.workflow_engine.format.spec import CheckSpec

GET_BRANCH_ACTION = "GITHUB_GET_A_BRANCH"
GET_PULL_REQUEST_ACTION = "GITHUB_GET_A_PULL_REQUEST"
GET_FILE_CONTENT_ACTION = "GITHUB_GET_REPOSITORY_CONTENT"
LIST_PRS_ACTION = "GITHUB_LIST_PULL_REQUESTS"
CREATE_PR_ACTION = "GITHUB_CREATE_A_PULL_REQUEST"
LIST_PR_FILES_ACTION = "GITHUB_LIST_PULL_REQUEST_FILES"
MARK_PR_READY_ACTION = "GITHUB_MARK_PR_READY_FOR_REVIEW"

_PR_OPEN = "open"
_GITHUB_APP = "GITHUB"
_PLATFORM_AGENT_ID = 0
_PR_WRITE_PERMISSION = "workspace:manage"
_DRAFT_PR_PERMISSION = "playbooks:create"
_UNREADABLE = "GitHub answered in a shape that could not be read"
_NO_ANSWER = "GitHub did not answer ({error})"

MAX_PR_FILE_PAGES = 3
PR_FILES_PER_PAGE = 100
MAX_PR_DIFF_BYTES = 32 * 1024
MAX_CHANGED_FILES_BYTES = 8 * 1024
MAX_STANDARDS_FILE_BYTES = 64 * 1024
STANDARDS_FILENAMES = ("AGENTS.md", "CLAUDE.md")
_FILENAME_CTRL_RE = re.compile(r"[\x00-\x1f\x7f\r\n]+")
_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_PEM_OPEN_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*")


def _said(error: Any) -> str:
    text = str(error or "").strip()
    return text[:300] if text else "unknown error"


def _head_sha(pull: Mapping[str, Any]) -> Optional[str]:
    head = pull.get("head")
    if isinstance(head, Mapping) and isinstance(head.get("sha"), str) and head["sha"].strip():
        return head["sha"].strip()
    return None


def _base_branch(pull: Mapping[str, Any]) -> Optional[str]:
    base = pull.get("base")
    if isinstance(base, Mapping) and isinstance(base.get("ref"), str) and base["ref"].strip():
        return base["ref"].strip()
    return None


def _payload_of(result: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    data = result.get("data")
    if isinstance(data, Mapping) and "data" in data and ("successful" in data or "error" in data or len(data) == 1):
        data = data["data"]
    if isinstance(data, str) and data.strip()[:1] == "{":
        try:
            data = json.loads(data)
        except ValueError:
            return None
    if isinstance(data, Mapping) and set(data) == {"details"} and isinstance(data["details"], Mapping):
        data = data["details"]
    return data if isinstance(data, Mapping) else None


def _split_repo(repo: Any) -> Tuple[str, str, str]:
    try:
        clean = validate_repo_slug(str(repo or ""))
    except GitGrantError as exc:
        raise CheckFailed(str(exc)) from None
    owner, name = clean.split("/", 1)
    return clean, owner, name


def _validate_sha(commit: Any) -> str:
    try:
        return validate_commit_sha(str(commit or ""))
    except SandboxError as exc:
        raise CheckFailed(str(exc)) from None


def _validate_pull_num(raw: Any) -> int:
    try:
        num = int(raw)
    except (TypeError, ValueError):
        raise CheckFailed("Pull request number must be a positive integer.") from None
    if num < 1:
        raise CheckFailed("Pull request number must be a positive integer.")
    return num


def _validate_draft_pr_inputs(call: Call) -> Tuple[str, str, str, str, str]:
    clean_repo, owner, name = _split_repo(call.inputs.get("repo"))
    try:
        head = validate_exact_branch(str(call.inputs.get("head") or ""))
        base = validate_branch_name(str(call.inputs.get("base") or ""), field="base")
    except (GitGrantError, AppYamlError) as exc:
        raise CheckFailed(str(exc)) from None
    if head == base:
        raise CheckFailed(f"Draft PR head branch '{head}' cannot match base branch '{base}'.")
    return clean_repo, owner, name, head, base


def _format_pr_answer(pr: Mapping[str, Any], *, branch: str, fallback_sha: str = "") -> Dict[str, Any]:
    raw_sha = _head_sha(pr) or fallback_sha
    clean_sha = _validate_sha(raw_sha)
    return {
        "pull": _validate_pull_num(pr.get("number")),
        "pr_url": str(pr.get("html_url") or ""),
        "commit": clean_sha,
        "branch": branch,
        "node_id": str(pr.get("node_id") or ""),
        "draft": bool(pr.get("draft", False)),
    }


async def _fetch_branch_head_raw(workspace_id: Any, owner: str, name: str, branch: str) -> Tuple[bool, str]:
    from services.workflow_engine.checks import github as gh

    async with gh._executor(workspace_id) as executor:
        result = await executor.execute(
            action=GET_BRANCH_ACTION,
            params={"owner": owner, "repo": name, "branch": branch},
            agent_id=_PLATFORM_AGENT_ID,
            workspace_id=workspace_id,
            app_name=_GITHUB_APP,
            skip_validation=True,
        )
    if not isinstance(result, Mapping):
        raise NoAnswer(_UNREADABLE)
    if not result.get("success"):
        err_text = str(result.get("error") or "")
        status_code = result.get("status_code")
        if status_code in (None, 404) and "branch not found" in err_text.lower():
            return False, ""
        raise NoAnswer(_NO_ANSWER.format(error=_said(err_text)))
    payload = _payload_of(result)
    commit_obj = payload.get("commit") if isinstance(payload, Mapping) and isinstance(payload.get("commit"), Mapping) else {}
    raw_sha = str(commit_obj.get("sha") or "").strip()
    if not raw_sha:
        raise NoAnswer(_UNREADABLE)
    return True, _validate_sha(raw_sha)


async def do_branch_head(call: Call) -> Answer:
    """Read a branch's authoritative head commit SHA directly from GitHub (Rule 4)."""
    _, owner, name = _split_repo(call.inputs.get("repo"))
    try:
        clean_branch = validate_branch_name(str(call.inputs.get("branch") or ""), field="branch")
    except AppYamlError as exc:
        raise CheckFailed(str(exc)) from None
    exists, sha = await _fetch_branch_head_raw(call.workspace_id, owner, name, clean_branch)
    return {"commit": sha, "branch": clean_branch, "exists": exists}


def _is_matching_same_repo_open_pr(pr: Any, *, clean_repo: str, head: str, base: str) -> bool:
    if not isinstance(pr, Mapping):
        return False
    if pr.get("state") != _PR_OPEN or pr.get("merged") is True:
        return False
    head_obj = pr.get("head") if isinstance(pr.get("head"), Mapping) else {}
    base_obj = pr.get("base") if isinstance(pr.get("base"), Mapping) else {}
    head_repo = head_obj.get("repo") if isinstance(head_obj.get("repo"), Mapping) else {}
    base_repo = base_obj.get("repo") if isinstance(base_obj.get("repo"), Mapping) else {}
    head_full = str(head_repo.get("full_name") or "").strip().lower()
    base_full = str(base_repo.get("full_name") or "").strip().lower()
    if head_full != clean_repo.lower() or base_full != clean_repo.lower():
        return False
    return head_obj.get("ref") == head and _base_branch(pr) == base


async def already_open_draft_pr(call: Call) -> Optional[Answer]:
    """Return an existing open same-repo PR for ``(head, base)`` to avoid duplicates."""
    from services.workflow_engine.checks import github as gh

    clean_repo, owner, name, head, base = _validate_draft_pr_inputs(call)
    async with gh.reading(call.workspace_id) as ask:
        resp = await ask(
            LIST_PRS_ACTION,
            {"owner": owner, "repo": name, "head": f"{owner}:{head}", "base": base, "state": "open", "per_page": 10},
        )
    items = resp.get("items") if isinstance(resp.get("items"), list) else resp.get("files")
    if not isinstance(items, list):
        raise NoAnswer(_UNREADABLE)
    for pr in items:
        if _is_matching_same_repo_open_pr(pr, clean_repo=clean_repo, head=head, base=base):
            return _format_pr_answer(pr, branch=head)
    return None


async def do_open_draft_pr(call: Call) -> Answer:
    """Verify ``head`` exists on GitHub under ``automatos/task-*`` and open a draft PR."""
    from services.workflow_engine.checks import github as gh

    _, owner, name, head, base = _validate_draft_pr_inputs(call)
    title = str(call.inputs.get("title") or "").strip()
    if not title:
        raise CheckFailed("Pull request title cannot be empty.")
    body = str(call.inputs.get("body") or "")
    exists, head_sha = await _fetch_branch_head_raw(call.workspace_id, owner, name, head)
    if not exists:
        raise CheckFailed(f"Branch '{head}' does not exist on GitHub yet.")
    async with gh.reading(call.workspace_id) as ask:
        pr = await ask(
            CREATE_PR_ACTION,
            {"owner": owner, "repo": name, "title": title, "head": head, "base": base, "body": body, "draft": True},
        )
    return _format_pr_answer(pr, branch=head, fallback_sha=head_sha)


async def _verify_pr_pinned_sha(ask: Any, owner: str, name: str, pull_num: int, pinned: str) -> Mapping[str, Any]:
    pull_data = await ask(GET_PULL_REQUEST_ACTION, {"owner": owner, "repo": name, "pull_number": pull_num})
    live_sha = str(_head_sha(pull_data) or "").strip()
    if not live_sha or live_sha.lower() != pinned.lower():
        raise CheckFailed(
            f"Pull request #{pull_num} head commit is {live_sha[:12] or 'unknown'}, not pinned commit {pinned[:12]}."
        )
    return pull_data


def _sanitize_filename(raw: Any) -> str:
    return _FILENAME_CTRL_RE.sub(" ", str(raw or "")).strip()


def _append_pr_diff_items(raw_list: List[Any], filenames: List[str], chunks: List[str]) -> None:
    for item in raw_list:
        if not isinstance(item, Mapping):
            continue
        fname = _sanitize_filename(item.get("filename"))
        if not fname:
            continue
        filenames.append(fname)
        patch = item.get("patch")
        status = _sanitize_filename(item.get("status") or "modified") or "modified"
        patch_text = str(patch) if isinstance(patch, str) else "[binary or omitted patch]"
        chunks.append(f"--- {fname} ({status})\n{patch_text}")


def _protected_base_ref(pull_data: Mapping[str, Any]) -> str:
    """Return the PR's protected base commit/ref, never falling back to untrusted head."""
    base = pull_data.get("base") if isinstance(pull_data.get("base"), Mapping) else {}
    base_sha = str(base.get("sha") or "").strip()
    if base_sha:
        try:
            return validate_commit_sha(base_sha)
        except SandboxError:
            return ""
    base_ref = str(base.get("ref") or "").strip()
    if base_ref:
        try:
            return validate_branch_name(base_ref, field="base")
        except AppYamlError:
            return ""
    return ""


def _decode_standards_blob(data: Any) -> str:
    if not isinstance(data, Mapping):
        return ""
    size = data.get("size")
    if isinstance(size, bool) or (isinstance(size, int) and size > MAX_STANDARDS_FILE_BYTES):
        return ""
    if str(data.get("encoding") or "").strip().lower() != "base64":
        return ""
    raw_content = data.get("content")
    if not isinstance(raw_content, str):
        return ""
    try:
        decoded = base64.b64decode(raw_content, validate=False)
    except ValueError:
        return ""
    if len(decoded) > MAX_STANDARDS_FILE_BYTES:
        return ""
    return decoded.decode("utf-8", errors="ignore")


async def _fetch_base_standards_context(
    workspace_id: Any, owner: str, name: str, base_ref: str,
) -> str:
    """Load optional AGENTS.md / CLAUDE.md strictly from the PR's protected base branch."""
    if not base_ref:
        return ""
    from services.workflow_engine.checks import github as gh

    files: Dict[str, str] = {}
    async with gh._executor(workspace_id) as executor:
        for fname in STANDARDS_FILENAMES:
            res = await executor.execute(
                action=GET_FILE_CONTENT_ACTION,
                params={"owner": owner, "repo": name, "path": fname, "ref": base_ref},
                agent_id=_PLATFORM_AGENT_ID,
                workspace_id=workspace_id,
                app_name=_GITHUB_APP,
                skip_validation=True,
            )
            if not isinstance(res, Mapping) or not res.get("success"):
                continue
            text = _decode_standards_blob(_payload_of(res))
            if text:
                files[fname] = text
    return build_standards_context(files)


def _redact_match_preserving_diff_lines(match: re.Match[str]) -> str:
    lines = match.group(0).split("\n")
    out: List[str] = []
    for idx, ln in enumerate(lines):
        if idx == 0:
            out.append("[REDACTED]")
        elif ln[:1] in ("+", "-", " "):
            out.append(f"{ln[0]}[REDACTED]")
        else:
            out.append("[REDACTED]")
    return "\n".join(out)


def _redact_chunk_preserving_lines(chunk: str) -> str:
    """Redact secrets inside one file chunk without shifting diff lines or hunk offsets."""
    cleaned = _PEM_BLOCK_RE.sub(_redact_match_preserving_diff_lines, chunk)
    cleaned = _PEM_OPEN_RE.sub(_redact_match_preserving_diff_lines, cleaned)
    return "\n".join(redact_secrets(line) for line in cleaned.split("\n"))


_DIFF_TRUNCATED_NOTICE = "\n\n[... diff truncated at size budget; remaining hunks/files omitted ...]"


def _clip_single_chunk(chunk: str, budget: int) -> str:
    """Keep a line-bounded prefix of one oversized file chunk within ``budget`` UTF-8 bytes."""
    kept: List[str] = []
    used = 0
    for line in chunk.splitlines():
        add = len(line.encode("utf-8")) + (1 if kept else 0)
        if used + add > budget:
            break
        kept.append(line)
        used += add
    return "\n".join(kept)


def _bound_redacted_chunks(redacted_chunks: List[str], max_bytes: int) -> Tuple[str, bool]:
    """Bound per-file redacted chunks strictly on file boundaries within ``max_bytes``.

    Never uses head+tail middle slicing so a later file's hunk lines can never splice
    into an earlier file's diff header, while preserving binary/lockfile entries.
    """
    full = "\n\n".join(redacted_chunks)
    if len(full.encode("utf-8")) <= max_bytes:
        return full, False
    notice_bytes = len(_DIFF_TRUNCATED_NOTICE.encode("utf-8"))
    content_budget = max(0, max_bytes - notice_bytes)
    kept: List[str] = []
    used = 0
    for chunk in redacted_chunks:
        chunk_bytes = len(chunk.encode("utf-8"))
        sep = 2 if kept else 0
        if used + sep + chunk_bytes <= content_budget:
            kept.append(chunk)
            used += sep + chunk_bytes
            continue
        if not kept:
            prefix = _clip_single_chunk(chunk, content_budget)
            if prefix:
                kept.append(prefix)
        break
    joined = "\n\n".join(kept)
    return (f"{joined}{_DIFF_TRUNCATED_NOTICE}" if joined else _DIFF_TRUNCATED_NOTICE.strip()), True


def _fence_pr_diff_outputs(
    clean_repo: str, pull_num: int, filenames: List[str], chunks: List[str],
) -> Tuple[str, str, str, bool]:
    # Redact per chunk preserving diff line counts so hunk numbers never shift and
    # cross-file PEM markers cannot swallow subsequent file headers.
    redacted_chunks = [_redact_chunk_preserving_lines(chunk) for chunk in chunks]
    bounded_diff, diff_truncated = _bound_redacted_chunks(redacted_chunks, MAX_PR_DIFF_BYTES)
    source = f"github:pr-diff:{clean_repo}#{pull_num}"
    fenced_diff = fence_external_tool_output(bounded_diff, source=source, tool_name="github.pr-diff")
    # Build annotated_diff from the exact per-file-bounded diff returned to post-review.
    mapped = parse_unified_diff(bounded_diff, max_bytes=MAX_PR_DIFF_BYTES)
    unbounded_annotated = mapped.format_for_llm(fenced=False, max_bytes=None)
    annotated_clipped = bool(
        mapped.truncated
        or len(unbounded_annotated.encode("utf-8")) > MAX_PR_DIFF_BYTES
    )
    annotated_diff = mapped.format_for_llm(source=source, tool_name="github.pr-diff", max_bytes=MAX_PR_DIFF_BYTES)
    redacted_files = redact_secrets("\n".join(filenames))
    bounded_files, files_truncated = truncate_output(redacted_files, max_bytes=MAX_CHANGED_FILES_BYTES)
    fenced_files = fence_external_tool_output(
        bounded_files, source=f"github:pr-files:{clean_repo}#{pull_num}", tool_name="github.pr-diff:files",
    )
    return fenced_files, fenced_diff, annotated_diff, bool(diff_truncated or files_truncated or annotated_clipped)


async def do_pr_diff(call: Call) -> Answer:
    """Fetch a pinned PR diff with TOCTOU SHA checks, secret redaction, bounding, and Rule 10 fencing."""
    from services.workflow_engine.checks import github as gh

    clean_repo, owner, name = _split_repo(call.inputs.get("repo"))
    pull_num = _validate_pull_num(call.inputs.get("pull"))
    pinned = _validate_sha(call.inputs.get("commit"))
    filenames: List[str] = []
    chunks: List[str] = []
    page_truncated = False

    async with gh.reading(call.workspace_id) as ask:
        pull_data = await _verify_pr_pinned_sha(ask, owner, name, pull_num, pinned)
        base_ref = _protected_base_ref(pull_data)
        raw_total = pull_data.get("changed_files")
        expected_total = int(raw_total) if isinstance(raw_total, int) and not isinstance(raw_total, bool) else None
        for page in range(1, MAX_PR_FILE_PAGES + 1):
            resp = await ask(
                LIST_PR_FILES_ACTION,
                {"owner": owner, "repo": name, "pull_number": pull_num, "per_page": PR_FILES_PER_PAGE, "page": page},
            )
            raw_list = resp.get("files") if isinstance(resp.get("files"), list) else resp.get("items")
            if not isinstance(raw_list, list):
                raise NoAnswer(_UNREADABLE)
            _append_pr_diff_items(raw_list, filenames, chunks)
            if len(raw_list) < PR_FILES_PER_PAGE:
                break
            page_truncated = page == MAX_PR_FILE_PAGES
        await _verify_pr_pinned_sha(ask, owner, name, pull_num, pinned)

    standards = await _fetch_base_standards_context(call.workspace_id, owner, name, base_ref)
    fenced_files, fenced_diff, annotated_diff, text_truncated = _fence_pr_diff_outputs(
        clean_repo, pull_num, filenames, chunks,
    )
    count_truncated = bool(expected_total is not None and len(filenames) < expected_total)
    return {
        "commit": pinned,
        "files_changed": expected_total if expected_total is not None else len(filenames),
        "changed_files": fenced_files,
        "diff": fenced_diff,
        "annotated_diff": annotated_diff,
        "standards": standards,
        "truncated": bool(page_truncated or count_truncated or text_truncated),
    }


async def already_mark_pr_ready(call: Call) -> Optional[Answer]:
    """Return ready status if the PR is already open, non-draft, and at the pinned commit."""
    from services.workflow_engine.checks import github as gh

    _, owner, name = _split_repo(call.inputs.get("repo"))
    pull_num = _validate_pull_num(call.inputs.get("pull"))
    pinned = _validate_sha(call.inputs.get("commit"))
    async with gh.reading(call.workspace_id) as ask:
        pull_data = await ask(GET_PULL_REQUEST_ACTION, {"owner": owner, "repo": name, "pull_number": pull_num})
    if pull_data.get("state") != _PR_OPEN or pull_data.get("merged") is True:
        return None
    live_sha = str(_head_sha(pull_data) or "").strip()
    if live_sha.lower() != pinned.lower() or pull_data.get("draft") is not False:
        return None
    return {"ready": True, "pull": pull_num, "commit": pinned, "pr_url": str(pull_data.get("html_url") or "")}


async def do_mark_pr_ready(call: Call) -> Answer:
    """Verify PR is open at the pinned commit SHA and mark it ready for review via GraphQL."""
    from services.workflow_engine.checks import github as gh

    _, owner, name = _split_repo(call.inputs.get("repo"))
    pull_num = _validate_pull_num(call.inputs.get("pull"))
    pinned = _validate_sha(call.inputs.get("commit"))
    async with gh.reading(call.workspace_id) as ask:
        pull_data = await _verify_pr_pinned_sha(ask, owner, name, pull_num, pinned)
        if pull_data.get("state") != _PR_OPEN or pull_data.get("merged") is True:
            raise CheckFailed(f"Pull request #{pull_num} is not open.")
        pr_url = str(pull_data.get("html_url") or "")
        if pull_data.get("draft") is False:
            return {"ready": True, "pull": pull_num, "commit": pinned, "pr_url": pr_url}
        node_id = str(pull_data.get("node_id") or "").strip()
        if not node_id:
            raise CheckFailed(f"Pull request #{pull_num} has no GitHub node_id for GraphQL mark-ready.")
        result = await ask(
            MARK_PR_READY_ACTION,
            {"owner": owner, "repo": name, "pull_request_id": node_id},
        )
    pr_out = (result.get("markPullRequestReadyForReview") or {}).get("pullRequest") if isinstance(result, Mapping) else None
    if not isinstance(pr_out, Mapping) or pr_out.get("isDraft") is not False:
        raise NoAnswer("GitHub did not confirm the pull request is ready for review.")
    return {"ready": True, "pull": pull_num, "commit": pinned, "pr_url": pr_url}


BRANCH_HEAD = Check(
    spec=CheckSpec(
        takes={"repo": "text", "branch": "text"},
        gives={"commit": "text", "branch": "text", "exists": "yes/no"},
        changes=False,
    ),
    title="Read a branch head commit on GitHub",
    says="Read head commit of branch {branch} in {repo}",
    do=do_branch_head,
    looks=True,
    timeout_seconds=30,
)

OPEN_DRAFT_PR = Check(
    spec=CheckSpec(
        takes={"repo": "text", "head": "text", "base": "text", "title": "text", "body": "text"},
        gives={"pull": "number", "pr_url": "text", "commit": "text", "branch": "text", "node_id": "text", "draft": "yes/no"},
        changes=True,
    ),
    title="Open draft PR",
    says="Open draft pull request from {head} into {base} in {repo}",
    do=do_open_draft_pr,
    already=already_open_draft_pr,
    permission=_DRAFT_PR_PERMISSION,
    timeout_seconds=60,
)

PR_DIFF = Check(
    spec=CheckSpec(
        takes={"repo": "text", "pull": "number", "commit": "text"},
        gives={
            "commit": "text",
            "files_changed": "number",
            "changed_files": "text",
            "diff": "text",
            "annotated_diff": "text",
            "standards": "text",
            "truncated": "yes/no",
        },
        changes=False,
    ),
    title="Read pinned PR diff",
    says="Read diff of pull request {pull} in {repo} at commit {commit}",
    do=do_pr_diff,
    looks=True,
    timeout_seconds=60,
)

MARK_PR_READY = Check(
    spec=CheckSpec(
        takes={"repo": "text", "pull": "number", "commit": "text"},
        gives={"ready": "yes/no", "pull": "number", "commit": "text", "pr_url": "text"},
        changes=True,
    ),
    title="Mark PR ready",
    says="Mark pull request {pull} in {repo} ready for review at commit {commit}",
    do=do_mark_pr_ready,
    already=already_mark_pr_ready,
    permission=_PR_WRITE_PERMISSION,
    timeout_seconds=60,
)
