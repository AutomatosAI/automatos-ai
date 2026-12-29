"""PRD-323 Wave 3: GitLab Merge Request review checks (``gitlab.mr-diff``, ``gitlab.post-review``,
``gitlab.resolve-discussion``, ``gitlab.review-check``) with PRD-313 Evidence Plane attestation.
"""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List, Mapping, Optional, Sequence, Tuple

from services.pdlc.app_check import redact_secrets
from modules.tools.untrusted_output import fence_external_tool_output
from services.native_gitlab import (
    GitLabConfigError,
    GitLabError,
    GitLabTransientError,
    NativeGitLabClient,
    validate_discussion_id,
    validate_gitlab_project_path,
    validate_mr_iid,
)
from services.pdlc.pr_diff_mapper import MAX_DIFF_BYTES, _strip_outer_fences, parse_unified_diff
from services.pdlc.pr_review_bot import (
    MAX_CONFIG_BYTES,
    ReviewBotConfig,
    ReviewConfigError,
    build_standards_context,
    compose_review_payload,
    compute_review_verdict,
    extract_fingerprint_marker,
    filter_findings_by_severity,
    parse_review_config,
    parse_review_findings,
)
from services.pdlc.review_attestation import (
    build_review_attestation,
    find_review_attestation_event_id_best_effort,
    record_review_attestation_best_effort,
    sha256_text,
)
from services.sandbox.protocol import SandboxError, validate_commit_sha
from services.workflow_engine.checks.base import Answer, Call, CannotTell, Check, CheckFailed, CheckSpec, NoAnswer

_REVIEW_WRITE_PERMISSION = "playbooks:execute"
_ALLOWED_EVENTS = frozenset({"COMMENT", "REQUEST_CHANGES"})
_ALLOWED_CONCLUSIONS = frozenset({"success", "neutral", "failure"})
_CONCLUSION_TO_GITLAB_STATE = {"success": "success", "neutral": "success", "failure": "failed"}
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{16}$")
_RUN_MARKER_RE = re.compile(
    r"<!--\s*automatos-review:run=([^\s]+)(?:\s+inline=(\d+)\s+demoted=(\d+))?\s*-->"
)
_STANDARDS_FILES = ("AGENTS.md", "CLAUDE.md")
_REVIEW_CONFIG_PATH = ".automatos-review.yaml"


@asynccontextmanager
async def _gitlab_client(workspace_id: Any) -> AsyncIterator[NativeGitLabClient]:
    try:
        client = await NativeGitLabClient.for_workspace(workspace_id)
    except GitLabConfigError as exc:
        raise CheckFailed(str(exc)) from None
    yield client


def _validate_repo_and_mr(call: Call) -> Tuple[str, int]:
    try:
        repo = validate_gitlab_project_path(str(call.inputs.get("repo") or ""))
        mr_iid = validate_mr_iid(call.inputs.get("pull"))
    except GitLabConfigError as exc:
        raise CheckFailed(str(exc)) from None
    return repo, mr_iid


def _validate_sha_input(raw: Any) -> str:
    try:
        return validate_commit_sha(str(raw or "").strip())
    except SandboxError as exc:
        raise CheckFailed(str(exc)) from None


def _run_marker_key(call: Call) -> str:
    return f"{call.run_id}:{call.step}"


def _format_run_marker(call: Call, inline_count: int, demoted_count: int) -> str:
    return f"<!-- automatos-review:run={_run_marker_key(call)} inline={inline_count} demoted={demoted_count} -->"


def _build_gitlab_position(comment: Mapping[str, Any], diff_refs: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    base_sha = str(diff_refs.get("base_sha") or "").strip()
    start_sha = str(diff_refs.get("start_sha") or "").strip()
    head_sha = str(diff_refs.get("head_sha") or "").strip()
    path = str(comment.get("path") or "").strip()
    line = comment.get("line")
    side = str(comment.get("side") or "RIGHT").upper()
    if not (base_sha and start_sha and head_sha and path and isinstance(line, int) and line >= 1):
        return None
    pos: Dict[str, Any] = {
        "position_type": "text",
        "base_sha": base_sha,
        "start_sha": start_sha,
        "head_sha": head_sha,
        "old_path": path,
        "new_path": path,
    }
    if side == "LEFT":
        pos["old_line"] = line
    else:
        pos["new_line"] = line
    return pos


def _parse_findings_input(raw_findings: str) -> Tuple[str, List[Any]]:
    text = (raw_findings or "").strip()
    if not text:
        return "", []
    try:
        return parse_review_findings(text)
    except (ValueError, json.JSONDecodeError) as exc:
        raise CheckFailed(f"Invalid findings_json: {exc}") from None


async def _load_base_config(client: NativeGitLabClient, repo: str, ref: str) -> ReviewBotConfig:
    raw = await client.get_file_content(repo, _REVIEW_CONFIG_PATH, ref)
    if raw is None:
        return ReviewBotConfig()
    if len(raw.encode("utf-8")) > MAX_CONFIG_BYTES:
        raise CheckFailed(f"{_REVIEW_CONFIG_PATH} exceeds maximum size ({MAX_CONFIG_BYTES} bytes).")
    try:
        return parse_review_config(raw)
    except ReviewConfigError as exc:
        raise CheckFailed(f"Invalid {_REVIEW_CONFIG_PATH}: {exc}") from None


async def _load_base_standards(client: NativeGitLabClient, repo: str, ref: str) -> str:
    docs: Dict[str, str] = {}
    for path in _STANDARDS_FILES:
        content = await client.get_file_content(repo, path, ref)
        if content:
            docs[path] = content
    return build_standards_context(docs) if docs else ""


def _gitlab_username_matches(actual: str, expected: str) -> bool:
    a = str(actual or "").strip().lower()
    b = str(expected or "").strip().lower()
    return bool(a and b and a == b)


def _mr_head_sha(mr: Mapping[str, Any]) -> str:
    diff_refs = mr.get("diff_refs") if isinstance(mr.get("diff_refs"), Mapping) else {}
    return str(diff_refs.get("head_sha") or mr.get("sha") or "").strip().lower()


def _verify_pinned_head(mr: Mapping[str, Any], expected_commit: str, mr_iid: int) -> None:
    live_sha = _mr_head_sha(mr)
    if not live_sha or live_sha != expected_commit.lower():
        raise CheckFailed(
            f"GitLab MR !{mr_iid} head SHA drifted (expected {expected_commit[:12]}, got {live_sha[:12] or 'missing'})."
        )


def _redact_diff_preserving_lines(raw_diff: str) -> str:
    """Redact secrets per file section while preserving line counts and bounding to MAX_DIFF_BYTES."""
    sections = raw_diff.split("\n\n--- ")
    out_parts: List[str] = []
    for idx, sec in enumerate(sections):
        chunk = sec if idx == 0 else f"--- {sec}"
        redacted_lines = [redact_secrets(line) for line in chunk.splitlines()]
        out_parts.append("\n".join(redacted_lines))
    joined = "\n\n".join(out_parts)
    encoded = joined.encode("utf-8")
    if len(encoded) > MAX_DIFF_BYTES:
        joined = encoded[:MAX_DIFF_BYTES].decode("utf-8", errors="ignore")
    return joined


def _discussion_first_note(discussion: Mapping[str, Any]) -> Mapping[str, Any]:
    notes = discussion.get("notes")
    if isinstance(notes, list) and notes and isinstance(notes[0], Mapping):
        return notes[0]
    return {}


def _is_owned_unresolved_discussion(discussion: Mapping[str, Any], viewer_username: str) -> Optional[Tuple[str, str]]:
    """Return ``(discussion_id, fingerprint)`` iff the discussion is unresolved and authored by ``viewer_username``."""
    note = _discussion_first_note(discussion)
    if not note or not note.get("resolvable") or note.get("resolved") is True:
        return None
    author = note.get("author") if isinstance(note.get("author"), Mapping) else {}
    if not _gitlab_username_matches(str(author.get("username") or ""), viewer_username):
        return None
    fp = extract_fingerprint_marker(str(note.get("body") or ""))
    did = str(discussion.get("id") or "").strip()
    return (did, fp) if (fp and did) else None


async def _auto_resolve_stale_discussions(
    client: NativeGitLabClient,
    repo: str,
    mr_iid: int,
    active_fingerprints: Sequence[str],
) -> List[str]:
    user = await client.get_current_user()
    viewer_username = str(user.get("username") or "").strip()
    if not viewer_username:
        return []
    discussions, _ = await client.list_mr_discussions(repo, mr_iid)
    active = {fp.lower() for fp in active_fingerprints}
    resolved_ids: List[str] = []
    for disc in discussions:
        owned = _is_owned_unresolved_discussion(disc, viewer_username)
        if owned is None:
            continue
        did, fp = owned
        if fp in active:
            continue
        try:
            await client.resolve_mr_discussion(repo, mr_iid, did)
            resolved_ids.append(did)
        except GitLabError:
            continue
    return resolved_ids


async def do_mr_diff(call: Call) -> Answer:
    """Fetch pinned GitLab MR unified diff, annotated ``[R:N]``/``[L:N]`` diff, base standards, and ``diff_sha256``."""
    repo, mr_iid = _validate_repo_and_mr(call)
    commit = _validate_sha_input(call.inputs.get("commit"))
    try:
        async with _gitlab_client(call.workspace_id) as client:
            mr = await client.get_merge_request(repo, mr_iid)
            _verify_pinned_head(mr, commit, mr_iid)
            unified = await client.get_mr_diffs_unified(repo, mr_iid)
            mr_after = await client.get_merge_request(repo, mr_iid)
            _verify_pinned_head(mr_after, commit, mr_iid)
            target_branch = str(mr_after.get("target_branch") or "main").strip()
            standards = await _load_base_standards(client, repo, target_branch)
    except GitLabConfigError as exc:
        raise CheckFailed(str(exc)) from None
    except GitLabTransientError as exc:
        raise NoAnswer(str(exc)) from None
    except GitLabError as exc:
        raise CheckFailed(str(exc)) from None

    redacted = _redact_diff_preserving_lines(unified)
    mapped = parse_unified_diff(redacted)
    annotated = mapped.format_for_llm(source=f"gitlab:{repo}!{mr_iid}", tool_name="gitlab.mr-diff")
    fenced_diff = fence_external_tool_output(redacted, source="gitlab", tool_name="gitlab.mr-diff")
    return {
        "diff": fenced_diff,
        "annotated_diff": annotated,
        "standards": standards,
        "diff_sha256": sha256_text(redacted),
        "head_sha": commit,
        "target_branch": target_branch,
    }


async def already_gitlab_post_review(call: Call) -> Optional[Answer]:
    """Return existing bot-authored MR review summary note matching this run's idempotency marker."""
    repo, mr_iid = _validate_repo_and_mr(call)
    commit = _validate_sha_input(call.inputs.get("commit"))
    event = str(call.inputs.get("event") or "COMMENT").strip().upper()
    if event not in _ALLOWED_EVENTS:
        raise CheckFailed(f"Review event '{event}' is not permitted on GitLab MR reviews.")
    key = _run_marker_key(call)
    try:
        async with _gitlab_client(call.workspace_id) as client:
            user = await client.get_current_user()
            viewer_username = str(user.get("username") or "").strip()
            discussions, incomplete = await client.list_mr_discussions(repo, mr_iid)
    except GitLabTransientError as exc:
        raise NoAnswer(str(exc)) from None
    except GitLabError as exc:
        raise CheckFailed(str(exc)) from None

    for disc in discussions:
        note = _discussion_first_note(disc)
        author = note.get("author") if isinstance(note.get("author"), Mapping) else {}
        if viewer_username and not _gitlab_username_matches(str(author.get("username") or ""), viewer_username):
            continue
        body = str(note.get("body") or "")
        for match in _RUN_MARKER_RE.finditer(body):
            if match.group(1) != key:
                continue
            note_id = str(note.get("id") or disc.get("id") or "")
            att_evt = await asyncio.to_thread(
                find_review_attestation_event_id_best_effort, call.workspace_id, call.run_id,
            )
            return {
                "review_id": note_id,
                "event": event,
                "inline_count": int(match.group(2) or 0),
                "demoted_count": int(match.group(3) or 0),
                "resolved_stale_count": 0,
                "commit": commit,
                "html_url": "",
                "attestation_event_id": att_evt,
                "diff_sha256": sha256_text(_strip_outer_fences(str(call.inputs.get("diff") or ""))),
            }
    if incomplete:
        raise CannotTell(f"GitLab MR !{mr_iid} discussion scan truncated before marker check completed.")
    return None


async def _existing_bot_fingerprints_on_head(
    client: NativeGitLabClient, repo: str, mr_iid: int, head_sha: str,
) -> set[str]:
    user = await client.get_current_user()
    viewer = str(user.get("username") or "").strip()
    if not viewer:
        return set()
    discussions, _ = await client.list_mr_discussions(repo, mr_iid)
    existing: set[str] = set()
    for disc in discussions:
        note = _discussion_first_note(disc)
        author = note.get("author") if isinstance(note.get("author"), Mapping) else {}
        if not _gitlab_username_matches(str(author.get("username") or ""), viewer):
            continue
        pos = note.get("position") if isinstance(note.get("position"), Mapping) else {}
        if head_sha and str(pos.get("head_sha") or "").lower() not in ("", head_sha.lower()):
            continue
        fp = extract_fingerprint_marker(str(note.get("body") or ""))
        if fp:
            existing.add(fp)
    return existing


async def _post_inline_discussions(
    client: NativeGitLabClient,
    repo: str,
    mr_iid: int,
    anchored: Sequence[Mapping[str, Any]],
    diff_refs: Mapping[str, Any],
    existing_fps: set[str],
) -> Tuple[int, List[Mapping[str, Any]]]:
    posted = 0
    fallback_demoted: List[Mapping[str, Any]] = []
    for item in anchored:
        fp = extract_fingerprint_marker(str(item.get("body") or ""))
        if fp and fp in existing_fps:
            posted += 1
            continue
        pos = _build_gitlab_position(item, diff_refs)
        if pos is None:
            fallback_demoted.append(item)
            continue
        try:
            await client.create_mr_discussion(repo, mr_iid, body=str(item.get("body") or ""), position=pos)
            posted += 1
        except GitLabTransientError:
            raise
        except GitLabError:
            fallback_demoted.append(item)
    return posted, fallback_demoted


async def _execute_gitlab_review_post(
    call: Call,
    repo: str,
    mr_iid: int,
    commit: str,
    branch: str,
    summary: str,
    findings: Sequence[Any],
    raw_diff: str,
) -> Tuple[ReviewBotConfig, Any, List[Any], int, int, List[str], str, str, str]:
    async with _gitlab_client(call.workspace_id) as client:
        mr = await client.get_merge_request(repo, mr_iid)
        _verify_pinned_head(mr, commit, mr_iid)
        target_branch = str(mr.get("target_branch") or branch).strip()
        cfg = await _load_base_config(client, repo, target_branch)
        filtered = filter_findings_by_severity(findings, cfg.min_severity)
        verdict = compute_review_verdict(filtered, block_on=cfg.block_on, summary=summary)
        mapped = parse_unified_diff(raw_diff, ignore_paths=cfg.ignore_paths)
        body, anchored, demoted = compose_review_payload(
            filtered, mapped, max_comments=cfg.max_comments, summary=summary,
        )
        diff_refs = mr.get("diff_refs") if isinstance(mr.get("diff_refs"), Mapping) else {}
        existing_fps = await _existing_bot_fingerprints_on_head(client, repo, mr_iid, commit) if anchored else set()
        posted_inline, extra_demoted = await _post_inline_discussions(
            client, repo, mr_iid, anchored, diff_refs, existing_fps,
        )
        total_demoted = len(demoted) + len(extra_demoted)
        if extra_demoted:
            extras = "\n".join(
                f"- `{c.get('path')}:{c.get('line')}` — {str(c.get('body') or '')[:240]}" for c in extra_demoted
            )
            body = f"{body}\n\n### Additional findings (unanchored on GitLab diff)\n{extras}"
        note = await client.create_mr_note(repo, mr_iid, f"{body}\n\n{_format_run_marker(call, posted_inline, total_demoted)}")
        resolved_ids: List[str] = []
        if cfg.auto_resolve:
            active_fps = [extract_fingerprint_marker(str(c.get("body") or "")) or "" for c in anchored] + [
                d["fingerprint"]
                for d in demoted
                if d.get("demote_reason") == "max_comments_cap" and d.get("fingerprint")
            ]
            resolved_ids = await _auto_resolve_stale_discussions(client, repo, mr_iid, active_fps)
    review_id = str(note.get("id") or "")
    web_url = str(mr.get("web_url") or "")
    html_url = f"{web_url}#note_{review_id}" if (web_url and review_id) else web_url
    return cfg, verdict, filtered, posted_inline, total_demoted, resolved_ids, target_branch, review_id, html_url


async def do_gitlab_post_review(call: Call) -> Answer:
    """Post anchored inline GitLab MR discussions + summary note, auto-resolve stale ones, and attest."""
    repo, mr_iid = _validate_repo_and_mr(call)
    commit = _validate_sha_input(call.inputs.get("commit"))
    branch = str(call.inputs.get("branch") or "main").strip()
    event = str(call.inputs.get("event") or "COMMENT").strip().upper()
    if event not in _ALLOWED_EVENTS:
        raise CheckFailed(f"Review event '{event}' is not permitted; automated reviews allow COMMENT or REQUEST_CHANGES.")

    parsed_summary, findings = _parse_findings_input(str(call.inputs.get("findings_json") or ""))
    summary = str(call.inputs.get("summary") or "").strip() or parsed_summary or "Automated MR review completed."
    raw_diff = str(call.inputs.get("diff") or "")

    try:
        cfg, verdict, filtered, posted_inline, total_demoted, resolved_ids, target_branch, review_id, html_url = (
            await _execute_gitlab_review_post(call, repo, mr_iid, commit, branch, summary, findings, raw_diff)
        )
    except GitLabConfigError as exc:
        raise CheckFailed(str(exc)) from None
    except GitLabTransientError as exc:
        raise NoAnswer(str(exc)) from None
    except GitLabError as exc:
        raise CheckFailed(str(exc)) from None

    from services.pdlc.scorecard_telemetry import aggregate_review_telemetry_best_effort

    telemetry = await asyncio.to_thread(aggregate_review_telemetry_best_effort, call.workspace_id, call.run_id)
    attestation = build_review_attestation(
        forge="gitlab", repo=repo, pull=mr_iid, commit=commit, branch=target_branch, run_id=str(call.run_id),
        diff_text=raw_diff, config=cfg, verdict=verdict, findings=filtered,
        inline_count=posted_inline, demoted_count=total_demoted, resolved_thread_ids=resolved_ids,
        review_id=review_id, review_url=html_url, telemetry=telemetry,
    )
    att_res = await asyncio.to_thread(record_review_attestation_best_effort, call.workspace_id, attestation)
    return {
        "review_id": review_id, "event": event, "inline_count": posted_inline,
        "demoted_count": total_demoted, "resolved_stale_count": len(resolved_ids),
        "commit": commit, "html_url": html_url,
        "attestation_event_id": att_res[0] if att_res else "",
        "diff_sha256": attestation["diff_sha256"],
    }


async def already_resolve_gitlab_discussion(call: Call) -> Optional[Answer]:
    """Return resolved status if the verified bot-authored GitLab discussion is already resolved."""
    repo, mr_iid = _validate_repo_and_mr(call)
    expected_fp = str(call.inputs.get("expected_fingerprint") or "").strip().lower()
    if not _FINGERPRINT_RE.match(expected_fp):
        return None
    try:
        did = validate_discussion_id(call.inputs.get("discussion_id"))
        async with _gitlab_client(call.workspace_id) as client:
            user = await client.get_current_user()
            viewer_username = str(user.get("username") or "").strip()
            discussions, incomplete = await client.list_mr_discussions(repo, mr_iid)
    except GitLabTransientError as exc:
        raise NoAnswer(str(exc)) from None
    except GitLabError:
        return None
    target = next((d for d in discussions if str(d.get("id") or "") == did), None)
    if target is None:
        if incomplete:
            raise CannotTell(f"GitLab MR !{mr_iid} discussion scan truncated before finding '{did}'.")
        return None
    note = _discussion_first_note(target)
    author = note.get("author") if isinstance(note.get("author"), Mapping) else {}
    fp = extract_fingerprint_marker(str(note.get("body") or ""))
    if (
        note.get("resolved") is True
        and _gitlab_username_matches(str(author.get("username") or ""), viewer_username)
        and fp == expected_fp
    ):
        return {"discussion_id": did, "resolved": True, "fingerprint": expected_fp}
    return None


async def do_resolve_gitlab_discussion(call: Call) -> Answer:
    """Verify bot ownership + Automatos fingerprint on the GitLab MR discussion, then resolve it."""
    repo, mr_iid = _validate_repo_and_mr(call)
    expected_fp = str(call.inputs.get("expected_fingerprint") or "").strip().lower()
    if not _FINGERPRINT_RE.match(expected_fp):
        raise CheckFailed("expected_fingerprint must be a 16-character lowercase hex string.")
    try:
        did = validate_discussion_id(call.inputs.get("discussion_id"))
        async with _gitlab_client(call.workspace_id) as client:
            user = await client.get_current_user()
            viewer_username = str(user.get("username") or "").strip()
            discussions, incomplete = await client.list_mr_discussions(repo, mr_iid)
            target = next((d for d in discussions if str(d.get("id") or "") == did), None)
            if target is None:
                if incomplete:
                    raise CannotTell(f"GitLab MR !{mr_iid} discussion scan truncated before finding '{did}'.")
                raise CheckFailed(f"Discussion '{did}' not found on GitLab MR !{mr_iid}.")
            note = _discussion_first_note(target)
            author = note.get("author") if isinstance(note.get("author"), Mapping) else {}
            fp = extract_fingerprint_marker(str(note.get("body") or ""))
            if not _gitlab_username_matches(str(author.get("username") or ""), viewer_username) or fp != expected_fp:
                raise CheckFailed("Refusing to resolve discussion not authored by the bot or missing expected fingerprint.")
            if note.get("resolved") is True:
                return {"discussion_id": did, "resolved": True, "fingerprint": expected_fp}
            await client.resolve_mr_discussion(repo, mr_iid, did)
    except GitLabConfigError as exc:
        raise CheckFailed(str(exc)) from None
    except GitLabTransientError as exc:
        raise NoAnswer(str(exc)) from None
    except GitLabError as exc:
        raise CheckFailed(str(exc)) from None
    return {"discussion_id": did, "resolved": True, "fingerprint": expected_fp}


async def already_gitlab_review_check(call: Call) -> Optional[Answer]:
    """Return an existing matching GitLab commit status for ``(repo, commit, check_name, conclusion)``."""
    try:
        repo = validate_gitlab_project_path(str(call.inputs.get("repo") or ""))
    except GitLabConfigError as exc:
        raise CheckFailed(str(exc)) from None
    commit = _validate_sha_input(call.inputs.get("commit"))
    branch = str(call.inputs.get("branch") or "main").strip()
    check_name = str(call.inputs.get("check_name") or "").strip()
    conclusion = str(call.inputs.get("conclusion") or "").strip().lower()
    if not check_name or check_name.lower().startswith("automatos/approved") or conclusion not in _ALLOWED_CONCLUSIONS:
        return None
    gl_state = _CONCLUSION_TO_GITLAB_STATE[conclusion]
    try:
        async with _gitlab_client(call.workspace_id) as client:
            statuses, incomplete = await client.list_commit_statuses(repo, commit)
    except GitLabTransientError as exc:
        raise NoAnswer(str(exc)) from None
    except GitLabError as exc:
        raise CheckFailed(str(exc)) from None
    matching = [
        item for item in statuses
        if str(item.get("name") or "") == check_name
        and (not item.get("ref") or str(item.get("ref")) == branch)
    ]
    if matching:
        latest = max(matching, key=lambda x: int(x.get("id") or 0))
        if str(latest.get("status") or "").lower() == gl_state:
            return {
                "status_id": int(latest.get("id") or 0),
                "name": check_name,
                "commit": commit,
                "branch": branch,
                "conclusion": conclusion,
                "html_url": str(latest.get("target_url") or ""),
            }
    if incomplete:
        raise CannotTell(f"GitLab commit status scan truncated for {repo}@{commit[:12]}.")
    return None


async def do_gitlab_review_check(call: Call) -> Answer:
    """Publish a GitLab commit status for the MR review (refuses reserved ``automatos/approved``)."""
    try:
        repo = validate_gitlab_project_path(str(call.inputs.get("repo") or ""))
    except GitLabConfigError as exc:
        raise CheckFailed(str(exc)) from None
    commit = _validate_sha_input(call.inputs.get("commit"))
    branch = str(call.inputs.get("branch") or "main").strip()
    check_name = str(call.inputs.get("check_name") or "").strip()
    if not check_name or check_name.lower().startswith("automatos/approved"):
        raise CheckFailed("gitlab.review-check cannot use reserved prefix 'automatos/approved'.")
    conclusion = str(call.inputs.get("conclusion") or "").strip().lower()
    if conclusion not in _ALLOWED_CONCLUSIONS:
        raise CheckFailed("gitlab.review-check conclusion must be success, neutral, or failure.")
    title = str(call.inputs.get("title") or "").strip() or f"Automatos MR review ({conclusion})"
    gl_state = _CONCLUSION_TO_GITLAB_STATE[conclusion]
    try:
        async with _gitlab_client(call.workspace_id) as client:
            res = await client.set_commit_status(
                repo, commit, state=gl_state, name=check_name, description=title, ref=branch,
            )
    except GitLabConfigError as exc:
        raise CheckFailed(str(exc)) from None
    except GitLabTransientError as exc:
        raise NoAnswer(str(exc)) from None
    except GitLabError as exc:
        raise CheckFailed(str(exc)) from None
    return {
        "status_id": int(res.get("id") or 0),
        "name": check_name,
        "commit": commit,
        "branch": branch,
        "conclusion": conclusion,
        "html_url": str(res.get("target_url") or ""),
    }


MR_DIFF = Check(
    spec=CheckSpec(
        takes={"repo": "text", "pull": "number", "commit": "text"},
        gives={
            "diff": "text", "annotated_diff": "text", "standards": "text",
            "diff_sha256": "text", "head_sha": "text", "target_branch": "text",
        },
        changes=False,
    ),
    title="Read GitLab MR diff",
    says="Read pinned diff and base standards for GitLab MR !{pull} in {repo} at {commit}",
    do=do_mr_diff,
    timeout_seconds=60,
)

POST_REVIEW = Check(
    spec=CheckSpec(
        takes={
            "repo": "text", "pull": "number", "commit": "text", "branch": "text",
            "event": "text", "summary": "text", "findings_json": "text", "diff": "text",
        },
        gives={
            "review_id": "text", "event": "text", "inline_count": "number",
            "demoted_count": "number", "resolved_stale_count": "number",
            "commit": "text", "html_url": "text", "attestation_event_id": "text",
            "diff_sha256": "text",
        },
        changes=True,
    ),
    title="Post GitLab MR review",
    says="Post {event} review on GitLab MR !{pull} in {repo} at {commit}",
    do=do_gitlab_post_review,
    already=already_gitlab_post_review,
    permission=_REVIEW_WRITE_PERMISSION,
    timeout_seconds=60,
)

RESOLVE_DISCUSSION = Check(
    spec=CheckSpec(
        takes={"repo": "text", "pull": "number", "discussion_id": "text", "expected_fingerprint": "text"},
        gives={"discussion_id": "text", "resolved": "yes/no", "fingerprint": "text"},
        changes=True,
    ),
    title="Resolve GitLab discussion",
    says="Resolve discussion {discussion_id} on GitLab MR !{pull} in {repo}",
    do=do_resolve_gitlab_discussion,
    already=already_resolve_gitlab_discussion,
    permission=_REVIEW_WRITE_PERMISSION,
    timeout_seconds=30,
)

REVIEW_CHECK = Check(
    spec=CheckSpec(
        takes={
            "repo": "text", "commit": "text", "branch": "text", "check_name": "text",
            "conclusion": "text", "title": "text", "summary": "text",
        },
        gives={
            "status_id": "number", "name": "text", "commit": "text",
            "branch": "text", "conclusion": "text", "html_url": "text",
        },
        changes=True,
    ),
    title="Post GitLab review status",
    says="Post {check_name} ({conclusion}) for GitLab {repo} at {commit}",
    do=do_gitlab_review_check,
    already=already_gitlab_review_check,
    permission=_REVIEW_WRITE_PERMISSION,
    timeout_seconds=60,
)
