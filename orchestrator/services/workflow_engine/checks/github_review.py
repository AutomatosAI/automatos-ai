"""PRD-323 Wave 1 workflow checks: `github.post-review`, `github.resolve-review-thread`, `github.review-check`.

Enforces fail-closed review governance:
- ``github.post-review`` only allows ``COMMENT`` and ``REQUEST_CHANGES`` (never silent ``APPROVE``),
  loads ``.automatos-review.yaml`` from the PR's protected base branch (never the untrusted PR head
  commit), validates every inline anchor against the parsed diff, redacts secrets, embeds counts in
  the idempotency marker, raises ``CannotTell`` on incomplete review scans, and auto-resolves stale
  bot-owned threads.
- ``github.resolve-review-thread`` paginates PR review threads and verifies BOTH authenticated
  ``viewer`` identity (login + ``__typename``) AND the expected fingerprint before resolving.
- ``github.review-check`` posts review status checks (e.g. ``automatos/pr-review``) with conclusion
  in ``success | neutral | failure`` and refuses the reserved ``automatos/approved`` prefix.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from services.git_proxy.grants import GitGrantError, validate_repo_slug
from services.pdlc.github_checks import (
    GithubCheckFailedError,
    GithubCheckTransientError,
    _find_all_our_commit_checks,
    post_commit_check,
)
from services.pdlc.pr_diff_mapper import _strip_outer_fences, parse_unified_diff
from services.pdlc.pr_review_bot import (
    MAX_CONFIG_BYTES,
    ReviewBotConfig,
    ReviewConfigError,
    actor_matches,
    compose_review_payload,
    compute_review_verdict,
    extract_fingerprint_marker,
    extract_thread_root_comment_with_type,
    filter_findings_by_severity,
    find_threads_to_resolve,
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
from services.workflow_engine.checks.base import Answer, Call, CannotTell, Check, CheckFailed, NoAnswer
from services.workflow_engine.format.spec import CheckSpec

GET_PULL_REQUEST_ACTION = "GITHUB_GET_A_PULL_REQUEST"
GET_FILE_CONTENT_ACTION = "GITHUB_GET_REPOSITORY_CONTENT"
CREATE_PR_REVIEW_ACTION = "GITHUB_CREATE_PR_REVIEW"
LIST_PR_REVIEWS_ACTION = "GITHUB_LIST_PR_REVIEWS"
LIST_PR_REVIEW_THREADS_ACTION = "GITHUB_LIST_PR_REVIEW_THREADS"
RESOLVE_PR_REVIEW_THREAD_ACTION = "GITHUB_RESOLVE_PR_REVIEW_THREAD"
REVIEW_CONFIG_PATH = ".automatos-review.yaml"

ALLOWED_REVIEW_EVENTS = frozenset({"COMMENT", "REQUEST_CHANGES"})
ALLOWED_REVIEW_CONCLUSIONS = frozenset({"success", "neutral", "failure"})
_STATE_TO_EVENT = {"COMMENTED": "COMMENT", "CHANGES_REQUESTED": "REQUEST_CHANGES", "APPROVED": "APPROVE"}
MAX_LIST_PAGES = 5
REVIEWS_PER_PAGE = 100
THREADS_PER_PAGE = 100
_THREAD_ID_RE = re.compile(r"^[A-Za-z0-9_=-]{4,128}$")
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{16}$")
_RUN_MARKER_RE = re.compile(
    r"<!--\s*automatos-review:run=([^\s]+?)(?:\s+inline=(\d+)\s+demoted=(\d+))?\s*-->"
)
_REVIEW_WRITE_PERMISSION = "workspace:manage"


def _split_repo(repo: Any) -> Tuple[str, str, str]:
    try:
        clean = validate_repo_slug(str(repo or ""))
    except GitGrantError as exc:
        raise CheckFailed(str(exc)) from None
    owner, name = clean.split("/", 1)
    return clean, owner, name


def _validate_pull_num(raw: Any) -> int:
    if isinstance(raw, bool):
        raise CheckFailed("Pull request number must be a positive integer.")
    try:
        num = int(raw)
    except (TypeError, ValueError):
        raise CheckFailed("Pull request number must be a positive integer.") from None
    if num < 1:
        raise CheckFailed("Pull request number must be a positive integer.")
    return num


def _validate_sha(commit: Any) -> str:
    try:
        return validate_commit_sha(str(commit or ""))
    except SandboxError as exc:
        raise CheckFailed(str(exc)) from None


def _validate_event(raw: Any) -> str:
    event = str(raw or "COMMENT").strip().upper()
    if event not in ALLOWED_REVIEW_EVENTS:
        raise CheckFailed(
            f"Review event '{event}' is not permitted; automated reviews allow COMMENT or REQUEST_CHANGES only."
        )
    return event


def _validate_review_check_inputs(call: Call) -> Tuple[str, str, str, str, str]:
    check_name = str(call.inputs.get("check_name") or "").strip()
    if not check_name or check_name.lower().startswith("automatos/approved"):
        raise CheckFailed("github.review-check cannot use reserved prefix 'automatos/approved'.")
    conclusion = str(call.inputs.get("conclusion") or "").strip().lower()
    if conclusion not in ALLOWED_REVIEW_CONCLUSIONS:
        raise CheckFailed("github.review-check conclusion must be success, neutral, or failure.")
    return (
        str(call.inputs.get("repo") or ""),
        str(call.inputs.get("commit") or ""),
        str(call.inputs.get("branch") or ""),
        check_name,
        conclusion,
    )


def _parse_findings_input(raw_findings: str) -> Tuple[str, List[Any]]:
    text = (raw_findings or "").strip()
    if not text:
        return "", []
    try:
        return parse_review_findings(text)
    except (ValueError, json.JSONDecodeError) as exc:
        raise CheckFailed(f"Invalid findings_json: {exc}") from None


def _run_marker_key(call: Call) -> str:
    return f"{call.run_id}:{call.step}"


def _format_run_marker(call: Call, inline_count: int, demoted_count: int) -> str:
    return f"<!-- automatos-review:run={_run_marker_key(call)} inline={inline_count} demoted={demoted_count} -->"


def _parse_marker_counts(body: str, key: str) -> Optional[Tuple[Optional[int], Optional[int]]]:
    for match in _RUN_MARKER_RE.finditer(body or ""):
        if match.group(1) != key:
            continue
        inline_raw, demoted_raw = match.group(2), match.group(3)
        if inline_raw is not None and demoted_raw is not None:
            return int(inline_raw), int(demoted_raw)
        return None, None
    return None


def _extract_threads_page(payload: Any) -> Tuple[str, str, List[Mapping[str, Any]], bool, Optional[str]]:
    if not isinstance(payload, Mapping):
        return "", "", [], False, None
    viewer = payload.get("viewer")
    viewer_login = str(viewer.get("login") or "").strip() if isinstance(viewer, Mapping) else ""
    viewer_type = str(viewer.get("__typename") or viewer.get("type") or "").strip() if isinstance(viewer, Mapping) else ""
    repo_obj = payload.get("repository")
    pr_obj = repo_obj.get("pullRequest") if isinstance(repo_obj, Mapping) else payload.get("node")
    conn = pr_obj.get("reviewThreads") if isinstance(pr_obj, Mapping) else None
    if not isinstance(conn, Mapping):
        return viewer_login, viewer_type, [], False, None
    raw_nodes = conn.get("nodes")
    nodes = [n for n in (raw_nodes or ()) if isinstance(n, Mapping)] if isinstance(raw_nodes, list) else []
    page_info = conn.get("pageInfo") if isinstance(conn.get("pageInfo"), Mapping) else {}
    has_next = bool(page_info.get("hasNextPage", False))
    end_cursor = str(page_info.get("endCursor") or "").strip() or None
    return viewer_login, viewer_type, nodes, has_next, end_cursor


async def _resolve_pr_base_ref(
    executor: Any, workspace_id: Any, owner: str, name: str, pull_num: int,
) -> str:
    """Resolve the PR's protected base commit/ref so untrusted PR-head commits cannot alter policy."""
    pr_res = await executor.execute(
        action=GET_PULL_REQUEST_ACTION,
        params={"owner": owner, "repo": name, "pull_number": pull_num},
        agent_id=0,
        workspace_id=workspace_id,
        app_name="GITHUB",
        skip_validation=True,
    )
    if not isinstance(pr_res, Mapping) or not pr_res.get("success"):
        err = str((pr_res or {}).get("error") or "unknown error")[:200]
        raise NoAnswer(f"Could not read PR #{pull_num} base ref for {REVIEW_CONFIG_PATH}: {err}")
    data = pr_res.get("data") if isinstance(pr_res.get("data"), Mapping) else {}
    base = data.get("base") if isinstance(data.get("base"), Mapping) else {}
    base_sha = str(base.get("sha") or "").strip()
    if base_sha:
        return _validate_sha(base_sha)
    base_ref = str(base.get("ref") or "").strip()
    if base_ref:
        return base_ref
    raise NoAnswer(f"PR #{pull_num} response did not include a base ref for {REVIEW_CONFIG_PATH}.")


async def _load_base_review_config(
    executor: Any, workspace_id: Any, owner: str, name: str, pull_num: int,
) -> ReviewBotConfig:
    base_ref = await _resolve_pr_base_ref(executor, workspace_id, owner, name, pull_num)
    result = await executor.execute(
        action=GET_FILE_CONTENT_ACTION,
        params={"owner": owner, "repo": name, "path": REVIEW_CONFIG_PATH, "ref": base_ref},
        agent_id=0,
        workspace_id=workspace_id,
        app_name="GITHUB",
        skip_validation=True,
    )
    if not isinstance(result, Mapping):
        return ReviewBotConfig()
    if not result.get("success"):
        err = str(result.get("error") or "").lower()
        status = result.get("status_code")
        if status == 404 or "not found" in err or "404" in err:
            return ReviewBotConfig()
        raise NoAnswer(f"Could not read {REVIEW_CONFIG_PATH} at base ref {base_ref[:12]}: {err[:200]}")
    return _decode_review_config_payload(result.get("data"))


def _decode_review_config_payload(data: Any) -> ReviewBotConfig:
    if not isinstance(data, Mapping):
        return ReviewBotConfig()
    size = data.get("size")
    if isinstance(size, int) and not isinstance(size, bool) and size > MAX_CONFIG_BYTES:
        raise CheckFailed(f"{REVIEW_CONFIG_PATH} exceeds maximum size ({MAX_CONFIG_BYTES} bytes).")
    encoding = str(data.get("encoding") or "").strip().lower()
    raw_content = data.get("content")
    if encoding == "none" or not isinstance(raw_content, str):
        raise CheckFailed(f"{REVIEW_CONFIG_PATH} content could not be read safely (encoding={encoding or 'missing'}).")
    if encoding == "base64":
        try:
            text = base64.b64decode(raw_content, validate=False).decode("utf-8")
        except (ValueError, UnicodeDecodeError) as exc:
            raise CheckFailed(f"Invalid {REVIEW_CONFIG_PATH} encoding: {exc}") from None
    else:
        text = raw_content
    try:
        return parse_review_config(text)
    except ReviewConfigError as exc:
        raise CheckFailed(f"Invalid {REVIEW_CONFIG_PATH}: {exc}") from None


def _recompute_counts_from_inputs(call: Call, cfg: ReviewBotConfig) -> Tuple[int, int]:
    _, findings = _parse_findings_input(str(call.inputs.get("findings_json") or ""))
    filtered = filter_findings_by_severity(findings, cfg.min_severity)
    mapped = parse_unified_diff(str(call.inputs.get("diff") or ""), ignore_paths=cfg.ignore_paths)
    _, anchored, demoted = compose_review_payload(filtered, mapped, max_comments=cfg.max_comments)
    return len(anchored), len(demoted)


def _match_review_marker(
    items: List[Any], *, call: Call, commit: str, default_event: str,
) -> Optional[Tuple[int, str, Optional[int], Optional[int], str]]:
    key = _run_marker_key(call)
    for item in items:
        if not isinstance(item, Mapping):
            continue
        if str(item.get("commit_id") or "").lower() != commit.lower():
            continue
        counts = _parse_marker_counts(str(item.get("body") or ""), key)
        if counts is None:
            continue
        raw_state = str(item.get("state") or "").upper()
        event = _STATE_TO_EVENT.get(raw_state, raw_state or default_event)
        return int(item.get("id") or 0), event, counts[0], counts[1], str(item.get("html_url") or "")
    return None


async def already_post_review(call: Call) -> Optional[Answer]:
    """Return existing PR review matching this run's marker; raises CannotTell on incomplete scan."""
    from services.workflow_engine.checks import github as gh

    _, owner, name = _split_repo(call.inputs.get("repo"))
    pull_num = _validate_pull_num(call.inputs.get("pull"))
    commit = _validate_sha(call.inputs.get("commit"))
    event = _validate_event(call.inputs.get("event"))

    async with gh._executor(call.workspace_id) as executor:
        matched, incomplete = await _scan_reviews_for_marker(
            executor, call, owner, name, pull_num, commit, event,
        )
        if matched is None:
            if incomplete:
                raise CannotTell(f"Scanned {MAX_LIST_PAGES * REVIEWS_PER_PAGE} PR reviews without confirming absence.")
            return None
        review_id, rev_event, inline_cnt, demoted_cnt, html_url = matched
        if inline_cnt is None or demoted_cnt is None:
            cfg = await _load_base_review_config(executor, call.workspace_id, owner, name, pull_num)
            inline_cnt, demoted_cnt = _recompute_counts_from_inputs(call, cfg)
    att_evt = await asyncio.to_thread(
        find_review_attestation_event_id_best_effort, call.workspace_id, call.run_id,
    )
    return {
        "review_id": review_id,
        "event": rev_event,
        "inline_count": inline_cnt,
        "demoted_count": demoted_cnt,
        "resolved_stale_count": 0,
        "commit": commit,
        "html_url": html_url,
        "attestation_event_id": att_evt,
        "diff_sha256": sha256_text(_strip_outer_fences(str(call.inputs.get("diff") or ""))),
    }


async def _scan_reviews_for_marker(
    executor: Any, call: Call, owner: str, name: str, pull_num: int, commit: str, event: str,
) -> Tuple[Optional[Tuple[int, str, Optional[int], Optional[int], str]], bool]:
    incomplete = False
    for page in range(1, MAX_LIST_PAGES + 1):
        listed = await executor.execute(
            action=LIST_PR_REVIEWS_ACTION,
            params={"owner": owner, "repo": name, "pull_number": pull_num, "per_page": REVIEWS_PER_PAGE, "page": page},
            agent_id=0,
            workspace_id=call.workspace_id,
            app_name="GITHUB",
            skip_validation=True,
        )
        if not isinstance(listed, Mapping) or not listed.get("success"):
            raise NoAnswer(str((listed or {}).get("error") or "Could not list PR reviews.")[:300])
        data = listed.get("data") if isinstance(listed.get("data"), Mapping) else {}
        items = data.get("items") if isinstance(data.get("items"), list) else []
        found = _match_review_marker(items, call=call, commit=commit, default_event=event)
        if found is not None:
            return found, False
        if len(items) < REVIEWS_PER_PAGE:
            return None, False
        incomplete = page == MAX_LIST_PAGES
    return None, incomplete


async def _collect_threads_paginated(
    executor: Any, workspace_id: Any, owner: str, name: str, pull_num: int,
) -> Tuple[str, str, List[Mapping[str, Any]]]:
    after: Optional[str] = None
    viewer_login = viewer_type = ""
    all_threads: List[Mapping[str, Any]] = []
    for _ in range(MAX_LIST_PAGES):
        params: Dict[str, Any] = {"owner": owner, "repo": name, "pull_number": pull_num, "first": THREADS_PER_PAGE}
        if after:
            params["after"] = after
        listed = await executor.execute(
            action=LIST_PR_REVIEW_THREADS_ACTION,
            params=params,
            agent_id=0,
            workspace_id=workspace_id,
            app_name="GITHUB",
            skip_validation=True,
        )
        if not isinstance(listed, Mapping) or not listed.get("success"):
            raise NoAnswer(str((listed or {}).get("error") or "Could not list PR review threads.")[:300])
        v_login, v_type, nodes, has_next, end_cursor = _extract_threads_page(listed.get("data"))
        viewer_login = viewer_login or v_login
        viewer_type = viewer_type or v_type
        all_threads.extend(nodes)
        if not has_next or not end_cursor:
            break
        after = end_cursor
    return viewer_login, viewer_type, all_threads


async def _auto_resolve_stale_threads(
    executor: Any,
    workspace_id: Any,
    owner: str,
    name: str,
    pull_num: int,
    active_fingerprints: Sequence[str],
) -> List[str]:
    try:
        viewer_login, viewer_type, threads = await _collect_threads_paginated(
            executor, workspace_id, owner, name, pull_num,
        )
    except NoAnswer:
        return []
    if not viewer_login or not threads:
        return []
    stale = find_threads_to_resolve(threads, active_fingerprints, bot_login=viewer_login, bot_type=viewer_type)
    resolved_ids: List[str] = []
    for item in stale:
        res = await executor.execute(
            action=RESOLVE_PR_REVIEW_THREAD_ACTION,
            params={"owner": owner, "repo": name, "thread_id": item["thread_id"]},
            agent_id=0,
            workspace_id=workspace_id,
            app_name="GITHUB",
            skip_validation=True,
        )
        out = (((res or {}).get("data") or {}).get("resolveReviewThread") or {}).get("thread") or {}
        if isinstance(res, Mapping) and res.get("success") and out.get("isResolved") is True:
            resolved_ids.append(str(item["thread_id"]))
    return resolved_ids


async def _record_github_attestation(
    call: Call,
    *,
    repo: str,
    pull_num: int,
    commit: str,
    diff_text: str,
    cfg: ReviewBotConfig,
    filtered: Sequence[Any],
    summary: str,
    inline_count: int,
    demoted_count: int,
    resolved_ids: Sequence[str],
    review_id: int,
    html_url: str,
) -> Tuple[str, str]:
    verdict = compute_review_verdict(filtered, block_on=cfg.block_on, summary=summary)
    from services.pdlc.scorecard_telemetry import aggregate_review_telemetry_best_effort

    telemetry = await asyncio.to_thread(aggregate_review_telemetry_best_effort, call.workspace_id, call.run_id)
    attestation = build_review_attestation(
        forge="github",
        repo=repo,
        pull=pull_num,
        commit=commit,
        branch=str(call.inputs.get("branch") or ""),
        run_id=str(call.run_id),
        diff_text=diff_text,
        config=cfg,
        verdict=verdict,
        findings=filtered,
        inline_count=inline_count,
        demoted_count=demoted_count,
        resolved_thread_ids=resolved_ids,
        review_id=str(review_id) if review_id else None,
        review_url=html_url,
        telemetry=telemetry,
    )
    att_res = await asyncio.to_thread(record_review_attestation_best_effort, call.workspace_id, attestation)
    return (att_res[0] if att_res else ""), str(attestation["diff_sha256"])


async def _execute_github_review_post(
    call: Call,
    owner: str,
    name: str,
    pull_num: int,
    commit: str,
    event: str,
    summary_text: str,
    diff_text: str,
    findings: Sequence[Any],
) -> Tuple[ReviewBotConfig, List[Any], int, int, List[str], int, str]:
    from services.workflow_engine.checks import github as gh

    async with gh._executor(call.workspace_id) as executor:
        cfg = await _load_base_review_config(executor, call.workspace_id, owner, name, pull_num)
        filtered = filter_findings_by_severity(findings, cfg.min_severity)
        mapped = parse_unified_diff(diff_text, ignore_paths=cfg.ignore_paths)
        body, anchored, demoted = compose_review_payload(
            filtered, mapped, summary=summary_text, max_comments=cfg.max_comments,
        )
        marker = _format_run_marker(call, len(anchored), len(demoted))
        api_comments = [{"path": c["path"], "line": c["line"], "side": c["side"], "body": c["body"]} for c in anchored]
        result = await executor.execute(
            action=CREATE_PR_REVIEW_ACTION,
            params={
                "owner": owner, "repo": name, "pull_number": pull_num, "commit_id": commit,
                "event": event, "body": f"{body or 'Automated review completed with no inline findings.'}\n\n{marker}",
                "comments": api_comments,
            },
            agent_id=0, workspace_id=call.workspace_id, app_name="GITHUB", skip_validation=True,
        )
        if not isinstance(result, Mapping) or not result.get("success"):
            raise NoAnswer(str((result or {}).get("error") or "GitHub PR review creation failed.")[:300])
        resolved_ids: List[str] = []
        if cfg.auto_resolve:
            active_fps = [c["fingerprint"] for c in anchored] + [
                d["fingerprint"]
                for d in demoted
                if d.get("demote_reason") == "max_comments_cap" and d.get("fingerprint")
            ]
            resolved_ids = await _auto_resolve_stale_threads(
                executor, call.workspace_id, owner, name, pull_num, active_fps,
            )
    data = result.get("data") if isinstance(result.get("data"), Mapping) else {}
    return cfg, filtered, len(api_comments), len(demoted), resolved_ids, int(data.get("id") or 0), str(data.get("html_url") or "")


async def do_post_review(call: Call) -> Answer:
    """Load pinned config, anchor findings, post commit-pinned review, auto-resolve stale threads, and attest."""
    clean_repo, owner, name = _split_repo(call.inputs.get("repo"))
    pull_num = _validate_pull_num(call.inputs.get("pull"))
    commit = _validate_sha(call.inputs.get("commit"))
    event = _validate_event(call.inputs.get("event"))
    summary_input = str(call.inputs.get("summary") or "").strip()
    diff_text = str(call.inputs.get("diff") or "")
    parsed_summary, findings = _parse_findings_input(str(call.inputs.get("findings_json") or ""))
    summary_text = summary_input or parsed_summary

    cfg, filtered, inline_cnt, demoted_cnt, resolved_ids, review_id, html_url = await _execute_github_review_post(
        call, owner, name, pull_num, commit, event, summary_text, diff_text, findings,
    )
    att_event_id, diff_sha256 = await _record_github_attestation(
        call, repo=clean_repo, pull_num=pull_num, commit=commit, diff_text=diff_text, cfg=cfg,
        filtered=filtered, summary=summary_text, inline_count=inline_cnt,
        demoted_count=demoted_cnt, resolved_ids=resolved_ids, review_id=review_id, html_url=html_url,
    )
    return {
        "review_id": review_id, "event": event, "inline_count": inline_cnt,
        "demoted_count": demoted_cnt, "resolved_stale_count": len(resolved_ids),
        "commit": commit, "html_url": html_url,
        "attestation_event_id": att_event_id, "diff_sha256": diff_sha256,
    }


def _verify_thread_ownership(
    thread: Mapping[str, Any], thread_id: str, expected_fp: str, viewer_login: str, viewer_type: str,
) -> Mapping[str, Any]:
    if not str(viewer_login or "").strip():
        raise CheckFailed("GitHub did not return authenticated viewer login to verify thread ownership.")
    author, author_type, body = extract_thread_root_comment_with_type(thread)
    if not actor_matches(viewer_login, author, expected_type=viewer_type, author_type=author_type):
        raise CheckFailed(f"Thread '{thread_id}' is not authored by the authenticated Automatos bot.")
    actual_fp = extract_fingerprint_marker(body)
    if actual_fp != expected_fp:
        raise CheckFailed(f"Thread '{thread_id}' does not carry expected Automatos fingerprint '{expected_fp}'.")
    return thread


async def _find_verified_thread_paginated(
    executor: Any, workspace_id: Any, owner: str, name: str, pull_num: int, thread_id: str, expected_fp: str,
) -> Optional[Mapping[str, Any]]:
    viewer_login, viewer_type, threads = await _collect_threads_paginated(
        executor, workspace_id, owner, name, pull_num,
    )
    for thread in threads:
        if str(thread.get("id") or "") == thread_id:
            return _verify_thread_ownership(thread, thread_id, expected_fp, viewer_login, viewer_type)
    return None


async def already_resolve_review_thread(call: Call) -> Optional[Answer]:
    """Return resolved status if the verified Automatos-authored review thread is already resolved."""
    from services.workflow_engine.checks import github as gh

    _, owner, name = _split_repo(call.inputs.get("repo"))
    pull_num = _validate_pull_num(call.inputs.get("pull"))
    thread_id = str(call.inputs.get("thread_id") or "").strip()
    expected_fp = str(call.inputs.get("expected_fingerprint") or "").strip().lower()
    if not _THREAD_ID_RE.match(thread_id) or not _FINGERPRINT_RE.match(expected_fp):
        return None
    async with gh._executor(call.workspace_id) as executor:
        matched = await _find_verified_thread_paginated(
            executor, call.workspace_id, owner, name, pull_num, thread_id, expected_fp,
        )
    if matched is not None and matched.get("isResolved") is True:
        return {"thread_id": thread_id, "resolved": True, "fingerprint": expected_fp}
    return None


async def do_resolve_review_thread(call: Call) -> Answer:
    """Verify thread ownership by viewer identity + fingerprint on the PR, then resolve via GraphQL."""
    from services.workflow_engine.checks import github as gh

    _, owner, name = _split_repo(call.inputs.get("repo"))
    pull_num = _validate_pull_num(call.inputs.get("pull"))
    thread_id = str(call.inputs.get("thread_id") or "").strip()
    expected_fp = str(call.inputs.get("expected_fingerprint") or "").strip().lower()
    if not _THREAD_ID_RE.match(thread_id):
        raise CheckFailed("Invalid GitHub GraphQL review thread ID.")
    if not _FINGERPRINT_RE.match(expected_fp):
        raise CheckFailed("expected_fingerprint must be a 16-character lowercase hex string.")

    async with gh._executor(call.workspace_id) as executor:
        matched = await _find_verified_thread_paginated(
            executor, call.workspace_id, owner, name, pull_num, thread_id, expected_fp,
        )
        if matched is None:
            raise CheckFailed(f"Review thread '{thread_id}' was not found on PR #{pull_num}.")
        if matched.get("isResolved") is True:
            return {"thread_id": thread_id, "resolved": True, "fingerprint": expected_fp}
        res = await executor.execute(
            action=RESOLVE_PR_REVIEW_THREAD_ACTION,
            params={"owner": owner, "repo": name, "thread_id": thread_id},
            agent_id=0, workspace_id=call.workspace_id, app_name="GITHUB", skip_validation=True,
        )
    if not isinstance(res, Mapping) or not res.get("success"):
        raise NoAnswer(str((res or {}).get("error") or "GitHub resolveReviewThread failed.")[:300])
    out = ((res.get("data") or {}).get("resolveReviewThread") or {}).get("thread") or {}
    if out.get("isResolved") is not True:
        raise NoAnswer("GitHub did not confirm the review thread is resolved.")
    return {"thread_id": thread_id, "resolved": True, "fingerprint": expected_fp}


async def already_review_check(call: Call) -> Optional[Answer]:
    """Return existing matching review check run owned by our GitHub App, or None."""
    repo, commit, branch, check_name, conclusion = _validate_review_check_inputs(call)
    try:
        matches = await _find_all_our_commit_checks(
            call.workspace_id, repo, commit, branch,
            check_name=check_name, conclusions=frozenset({conclusion}),
        )
    except GithubCheckFailedError as exc:
        raise CheckFailed(str(exc)) from None
    except GithubCheckTransientError as exc:
        raise NoAnswer(str(exc)) from None
    return matches[0] if matches else None


async def do_review_check(call: Call) -> Answer:
    """Post a parameterized PR review check run (refuses reserved ``automatos/approved``)."""
    repo, commit, branch, check_name, conclusion = _validate_review_check_inputs(call)
    title = str(call.inputs.get("title") or "").strip() or f"Automatos PR review ({conclusion})"
    summary = str(call.inputs.get("summary") or "").strip() or "Automated PR review completed."
    try:
        return await post_commit_check(
            call.workspace_id, repo, commit, branch, "Automatos PR Review Bot",
            run_id=call.run_id, check_name=check_name, conclusion=conclusion, title=title, summary=summary,
        )
    except GithubCheckFailedError as exc:
        raise CheckFailed(str(exc)) from None
    except GithubCheckTransientError as exc:
        raise NoAnswer(str(exc)) from None


POST_REVIEW = Check(
    spec=CheckSpec(
        takes={
            "repo": "text", "pull": "number", "commit": "text", "event": "text",
            "summary": "text", "findings_json": "text", "diff": "text",
        },
        gives={
            "review_id": "number", "event": "text", "inline_count": "number",
            "demoted_count": "number", "resolved_stale_count": "number",
            "commit": "text", "html_url": "text",
            "attestation_event_id": "text", "diff_sha256": "text",
        },
        changes=True,
    ),
    title="Post PR review",
    says="Post {event} review on PR {pull} in {repo} at {commit}",
    do=do_post_review,
    already=already_post_review,
    permission=_REVIEW_WRITE_PERMISSION,
    timeout_seconds=60,
)

RESOLVE_REVIEW_THREAD = Check(
    spec=CheckSpec(
        takes={"repo": "text", "pull": "number", "thread_id": "text", "expected_fingerprint": "text"},
        gives={"thread_id": "text", "resolved": "yes/no", "fingerprint": "text"},
        changes=True,
    ),
    title="Resolve review thread",
    says="Resolve thread {thread_id} on PR {pull} in {repo}",
    do=do_resolve_review_thread,
    already=already_resolve_review_thread,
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
            "check_run_id": "number", "name": "text", "commit": "text",
            "branch": "text", "conclusion": "text", "html_url": "text",
        },
        changes=True,
    ),
    title="Post review check",
    says="Post {check_name} ({conclusion}) for {repo} at {commit}",
    do=do_review_check,
    already=already_review_check,
    permission=_REVIEW_WRITE_PERMISSION,
    timeout_seconds=60,
)
