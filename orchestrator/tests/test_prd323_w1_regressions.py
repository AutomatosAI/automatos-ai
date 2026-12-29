"""PRD-323 Wave 1 adversarial review regressions (Hydrogen AppSec + SRE audit)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Dict, List
from uuid import uuid4

import httpx
import pytest
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from config import config
from core.credentials.drivers import github_app
from core.credentials.encryption import reset_encryption_service
from services import connector_signals, native_github
from services.pdlc import github_checks, pr_diff_mapper, pr_review_bot, pr_review_runner
from services.pdlc.prove_pr import WorkflowConfirmationRequiredError
from services.workflow_engine.checks import github as gh_checks, github_pr, github_review
from services.workflow_engine.checks.base import Call, CannotTell, CheckFailed

HEAD_SHA = "a" * 40


@pytest.fixture(scope="module")
def rsa_pem() -> str:
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch: pytest.MonkeyPatch) -> Any:
    github_app.clear_token_cache()
    reset_encryption_service()
    monkeypatch.setattr(
        config, "CREDENTIAL_ENCRYPTION_KEY", Fernet.generate_key().decode("utf-8"), raising=False,
    )
    yield
    github_app.clear_token_cache()
    reset_encryption_service()


def _patch_fake_executor(monkeypatch: pytest.MonkeyPatch, fake_exec: Any) -> None:
    @asynccontextmanager
    async def _ctx(_workspace_id: Any) -> Any:
        yield fake_exec

    monkeypatch.setattr(gh_checks, "_executor", _ctx)


def test_diff_mapper_hunk_edge_cases_and_json_fences() -> None:
    tricky_diff = (
        'diff --git "a/dir with spaces/a.cpp" "b/dir with spaces/a.cpp"\n'
        "@@ -1,3 +1,3 @@\n"
        " int x = 0;\n"
        "--- fake.py (modified)\n"
        "--- sql comment\n"
        "+++i;\n"
        "++i;\n"
        "--- app/b.py (changed)\n"
        "@@ -1,1 +1,2 @@\n"
        " ok\n"
        "+new\n"
    )
    mapped = pr_diff_mapper.parse_unified_diff(tricky_diff)
    assert set(mapped.files) == {"dir with spaces/a.cpp", "app/b.py"}
    assert mapped.files["app/b.py"].status == "modified"
    assert mapped.is_valid_anchor("dir with spaces/a.cpp", 2, "LEFT") is True
    assert mapped.is_valid_anchor("dir with spaces/a.cpp", 3, "LEFT") is True
    assert mapped.is_valid_anchor("dir with spaces/a.cpp", 2, "RIGHT") is True
    assert mapped.is_valid_anchor("dir with spaces/a.cpp", 3, "RIGHT") is True
    rendered = mapped.format_for_llm(fenced=False)
    assert "[L:2] --- fake.py (modified)" in rendered
    assert "[L:3] --- sql comment" in rendered
    assert "[R:2] +++i;" in rendered
    assert "[R:3] ++i;" in rendered

    s1, f1 = pr_review_bot.parse_review_findings('```json {"summary": "s", "findings": []} ```')
    assert s1 == "s" and f1 == []
    s2, f2 = pr_review_bot.parse_review_findings(
        'Here is the review:\n```json\n{"summary": "dup", "findings": [\n'
        '{"path": "app/b.py", "line": 2, "side": "RIGHT", "severity": "major", "title": "Bug", "body": "a"},\n'
        '{"path": "app/b.py", "line": 2, "side": "RIGHT", "severity": "major", "title": "Bug", "body": "b"}\n]}\n```\nDone.'
    )
    assert s2 == "dup" and len(f2) == 2
    _, comments, demoted = pr_review_bot.compose_review_payload(f2, mapped, max_comments=10)
    assert len(comments) == 1 and len(demoted) == 1 and demoted[0]["demote_reason"] == "duplicate_fingerprint"

    # Raw JSON whose finding body contains a markdown code block
    raw_with_inner_fence = (
        '{"summary": "raw inner", "findings": ['
        '{"path": "app/b.py", "line": 2, "side": "RIGHT", "severity": "major", '
        '"title": "Use safe call", "body": "Use:\\n```python\\nx = 1\\n```"}]}'
    )
    s3, f3 = pr_review_bot.parse_review_findings(raw_with_inner_fence)
    assert s3 == "raw inner" and len(f3) == 1 and "```python" in f3[0].body

    # Outer ```json fence whose finding body also contains an inner ```python block
    fenced_with_inner = f"```json\n{raw_with_inner_fence}\n```"
    s4, f4 = pr_review_bot.parse_review_findings(fenced_with_inner)
    assert s4 == "raw inner" and len(f4) == 1 and "x = 1" in f4[0].body


def test_thread_author_enforcement_and_issue_comment_filtering() -> None:
    fp = pr_review_bot.compute_finding_fingerprint("app/b.py", "Old", "RIGHT")
    with pytest.raises(ValueError):
        pr_review_bot.find_threads_to_resolve([], [], bot_login="  ")
    nested = [{
        "id": "PRRT_n1",
        "isResolved": False,
        "comments": {"nodes": [{"author": {"login": "automatos-app[bot]", "__typename": "Bot"}, "body": pr_review_bot.format_fingerprint_marker(fp)}]},
    }]
    assert pr_review_bot.find_threads_to_resolve(nested, [], bot_login="automatos-app", bot_type="Bot") == [
        {"thread_id": "PRRT_n1", "fingerprint": fp}
    ]

    bot_sig = connector_signals.map_to_signal("github", "issue_comment", {
        "action": "created", "repository": {"full_name": "acme/demo"},
        "issue": {"number": 4, "pull_request": {"url": "x"}},
        "comment": {"user": {"login": "automatos[bot]", "type": "Bot"}, "body": "@automatos review"},
    }, delivery_id="c1")
    non_pr_sig = connector_signals.map_to_signal("github", "issue_comment", {
        "action": "created", "repository": {"full_name": "acme/demo"},
        "issue": {"number": 4},
        "comment": {"user": {"login": "alice", "type": "User"}, "body": "@automatos review"},
    }, delivery_id="c2")
    no_mention_sig = connector_signals.map_to_signal("github", "issue_comment", {
        "action": "created", "repository": {"full_name": "acme/demo"},
        "issue": {"number": 4, "pull_request": {"url": "x"}},
        "comment": {"user": {"login": "alice", "type": "User"}, "body": "LGTM!"},
    }, delivery_id="c3")
    auto_short_sig = connector_signals.map_to_signal("github", "issue_comment", {
        "action": "created", "repository": {"full_name": "acme/demo"},
        "issue": {"number": 4, "pull_request": {"url": "x"}},
        "comment": {"user": {"login": "alice", "type": "User"}, "body": "Hey @auto please check"},
    }, delivery_id="c4")
    assert connector_signals.is_actionable_signal(bot_sig) is False
    assert connector_signals.is_actionable_signal(non_pr_sig) is False
    assert connector_signals.is_actionable_signal(no_mention_sig) is False
    assert connector_signals.is_actionable_signal(auto_short_sig) is True


@pytest.mark.asyncio
async def test_review_governance_pagination_and_native_validation(
    rsa_pem: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(CheckFailed):
        await github_review.do_post_review(
            Call(
                workspace_id=uuid4(),
                run_id=uuid4(),
                step="post-review",
                inputs={"repo": "acme/demo", "pull": 1, "commit": HEAD_SHA, "event": "APPROVE", "summary": "", "findings_json": "[]", "diff": ""},
            )
        )

    with pytest.raises(CheckFailed):
        await github_review.do_review_check(
            Call(
                workspace_id=uuid4(),
                run_id=uuid4(),
                step="review-check",
                inputs={"repo": "acme/demo", "commit": HEAD_SHA, "branch": "main", "check_name": "automatos/approved (main)", "conclusion": "success", "title": "t", "summary": "s"},
            )
        )

    fp = pr_review_bot.compute_finding_fingerprint("app/main.py", "Old", "RIGHT")
    ws_id, run_id = uuid4(), uuid4()
    seen_after: List[Any] = []
    seen_review_pages: List[int] = []
    marker = f"<!-- automatos-review:run={run_id}:post-review -->"

    static_paged: Dict[str, Dict[str, Any]] = {
        "GITHUB_GET_A_PULL_REQUEST": {"success": True, "data": {"base": {"ref": "main", "sha": "b" * 40}}},
        "GITHUB_GET_REPOSITORY_CONTENT": {"success": False, "status_code": 404, "error": "Not Found"},
    }

    class _PagedExec:
        async def execute(self, *, action: str, params: Dict[str, Any], **_kw: Any) -> Dict[str, Any]:
            if action in static_paged:
                return static_paged[action]
            if action == "GITHUB_LIST_PR_REVIEWS":
                page = int(params.get("page") or 1)
                seen_review_pages.append(page)
                if page == 1:
                    return {"success": True, "data": {"items": [{"id": i, "commit_id": HEAD_SHA, "body": "x"} for i in range(100)]}}
                return {"success": True, "data": {"items": [{"id": 999, "commit_id": HEAD_SHA, "state": "COMMENTED", "body": marker}]}}
            if action == "GITHUB_LIST_PR_REVIEW_THREADS":
                seen_after.append(params.get("after"))
                if not params.get("after"):
                    return {
                        "success": True,
                        "data": {
                            "viewer": {"login": "automatos-bot[bot]"},
                            "repository": {"pullRequest": {"reviewThreads": {"pageInfo": {"hasNextPage": True, "endCursor": "CUR1"}, "nodes": []}}},
                        },
                    }
                return {
                    "success": True,
                    "data": {
                        "viewer": {"login": "automatos-bot[bot]"},
                        "repository": {
                            "pullRequest": {
                                "reviewThreads": {
                                    "pageInfo": {"hasNextPage": False, "endCursor": None},
                                    "nodes": [{"id": "PRRT_p2", "isResolved": False, "comments": {"nodes": [{"author": {"login": "automatos-bot"}, "body": pr_review_bot.format_fingerprint_marker(fp)}]}}],
                                }
                            }
                        },
                    },
                }
            if action == "GITHUB_RESOLVE_PR_REVIEW_THREAD":
                return {"success": True, "data": {"resolveReviewThread": {"thread": {"id": params["thread_id"], "isResolved": True}}}}
            return {"success": False, "error": "unexpected"}

    _patch_fake_executor(monkeypatch, _PagedExec())
    rev_ans = await github_review.already_post_review(
        Call(
            workspace_id=ws_id,
            run_id=run_id,
            step="post-review",
            inputs={"repo": "acme/demo", "pull": 3, "commit": HEAD_SHA, "event": "COMMENT", "summary": "", "findings_json": "[]", "diff": ""},
        )
    )
    assert rev_ans is not None and rev_ans["review_id"] == 999 and seen_review_pages == [1, 2]

    ans = await github_review.do_resolve_review_thread(
        Call(workspace_id=ws_id, run_id=run_id, step="res", inputs={"repo": "acme/demo", "pull": 3, "thread_id": "PRRT_p2", "expected_fingerprint": fp})
    )
    assert ans["resolved"] is True and seen_after == [None, "CUR1"]

    class _NoViewerExec:
        async def execute(self, **_kw: Any) -> Dict[str, Any]:
            return {
                "success": True,
                "data": {
                    "repository": {
                        "pullRequest": {
                            "reviewThreads": {
                                "pageInfo": {"hasNextPage": False, "endCursor": None},
                                "nodes": [{"id": "PRRT_p2", "isResolved": False, "comments": {"nodes": [{"author": {"login": "automatos-bot"}, "body": pr_review_bot.format_fingerprint_marker(fp)}]}}],
                            }
                        }
                    }
                },
            }

    _patch_fake_executor(monkeypatch, _NoViewerExec())
    with pytest.raises(CheckFailed, match="viewer login"):
        await github_review.do_resolve_review_thread(
            Call(workspace_id=ws_id, run_id=run_id, step="res", inputs={"repo": "acme/demo", "pull": 3, "thread_id": "PRRT_p2", "expected_fingerprint": fp})
        )

    async def _allow_all(_action: str) -> None:
        return None

    monkeypatch.setattr("core.composio.deny_list.composio_action_denial_async", _allow_all)
    fields = {"app_id": "101", "installation_id": "999", "private_key_pem": rsa_pem, "api_base_url": "https://api.github.com"}
    executor = native_github.NativeGitHubExecutor(None, None, fields, transport=httpx.MockTransport(lambda _r: httpx.Response(500)))
    assert (await executor.execute(action="GITHUB_CREATE_PR_REVIEW", params={"owner": "acme", "repo": "demo", "pull_number": True, "event": "COMMENT"}, workspace_id=ws_id))["success"] is False
    assert (await executor.execute(action="GITHUB_LIST_PR_REVIEWS", params={"owner": "acme/evil", "repo": "demo", "pull_number": 1}, workspace_id=ws_id))["success"] is False
    assert (await executor.execute(action="GITHUB_LIST_PR_REVIEW_THREADS", params={"owner": "acme", "repo": "demo", "pull_number": 1, "first": False}, workspace_id=ws_id))["success"] is False


def test_coderabbit_mention_regex_octal_paths_redaction_and_yaml12() -> None:
    # Mention regex: exclude hyphenated handles & email fragments; accept punctuation delimiters; check beyond 1500 chars
    def _comment_sig(body: str) -> Dict[str, Any]:
        return connector_signals.map_to_signal("github", "issue_comment", {
            "action": "created", "repository": {"full_name": "acme/demo"},
            "issue": {"number": 5, "pull_request": {"url": "x"}},
            "comment": {"user": {"login": "alice", "type": "User"}, "body": body},
        }, delivery_id="m")

    for bad in ("@auto-merge please", "ops+@auto.example", "see @auto.example", "my@auto"):
        assert connector_signals.is_actionable_signal(_comment_sig(bad)) is False, bad
    for good in ("@auto, please review", "@auto.", "(@automatos)", ("x" * 1600) + " @automatos review"):
        assert connector_signals.is_actionable_signal(_comment_sig(good)) is True, good

    # Octal UTF-8 git quoted path & cross-file BEGIN/END KEY preservation
    pem_begin = "-----" + "BEGIN " + "PRIVATE KEY" + "-----"
    pem_end = "-----" + "END " + "PRIVATE KEY" + "-----"
    utf8_and_key_diff = (
        'diff --git "a/caf\\303\\251.py" "b/caf\\303\\251.py"\n'
        "@@ -1,1 +1,2 @@\n"
        " ok = 1\n"
        f"+header = '{pem_begin}'\n"
        "diff --git a/second.py b/second.py\n"
        "@@ -1,1 +1,2 @@\n"
        " ok = 2\n"
        f"+footer = '{pem_end}'\n"
    )
    mapped = pr_diff_mapper.parse_unified_diff(utf8_and_key_diff)
    assert "café.py" in mapped.files and "second.py" in mapped.files
    rendered = mapped.format_for_llm(fenced=False)
    assert "=== FILE: café.py (modified) ===" in rendered
    assert "=== FILE: second.py (modified) ===" in rendered

    # YAML 1.2 leading-zero decimal int (030 == 30 > 25, NOT octal 24) and alias rejection
    with pytest.raises(pr_review_bot.ReviewConfigError):
        pr_review_bot.parse_review_config("max_comments: 030\n")
    with pytest.raises(pr_review_bot.ReviewConfigError):
        pr_review_bot.parse_review_config("lenses: &l [appsec]\ntriggers: *l\n")
    cfg = pr_review_bot.parse_review_config("max_comments: 010\n")
    assert cfg.max_comments == 10

    # Actor identity mismatch: Bot viewer MUST reject User with same base login
    assert pr_review_bot.actor_matches("sample-app[bot]", "sample-app", expected_type="Bot", author_type="User") is False
    assert pr_review_bot.actor_matches("sample-app[bot]", "sample-app", expected_type="Bot", author_type="Bot") is True


@pytest.mark.asyncio
async def test_coderabbit_withdraw_config_autoresolve_cannot_tell_and_actor_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. withdraw_commit_check cancels neutral/failure for custom check_name, keeps success-only for default
    seen_conclusions: List[str] = []

    async def _fake_mint(_ws: Any, _repo: str, _perms: Any, transport: Any = None) -> Any:
        return "tok", "https://api.github.com", 101

    async def _fake_req(method: str, url: str, _tok: str, *, json_body: Any = None, transport: Any = None) -> httpx.Response:
        if method == "GET":
            return httpx.Response(200, json={"check_runs": [
                {"id": 1, "name": "automatos/pr-review", "head_sha": HEAD_SHA, "status": "completed", "conclusion": "failure", "app": {"id": 101}},
                {"id": 2, "name": "automatos/approved (main)", "head_sha": HEAD_SHA, "status": "completed", "conclusion": "failure", "app": {"id": 101}},
            ]})
        seen_conclusions.append(f"{url.rsplit('/', 1)[-1]}:{json_body['conclusion']}")
        return httpx.Response(200, json={"id": 1})

    monkeypatch.setattr(github_checks, "_mint_token", _fake_mint)
    monkeypatch.setattr(github_checks, "_github_request", _fake_req)
    assert await github_checks.withdraw_commit_check(uuid4(), "acme/demo", HEAD_SHA, "main", check_name="automatos/pr-review") is True
    assert seen_conclusions == ["1:cancelled"]
    seen_conclusions.clear()
    assert await github_checks.withdraw_commit_check(uuid4(), "acme/demo", HEAD_SHA, "main") is False


@pytest.mark.asyncio
async def test_coderabbit_pinned_config_autoresolve_cannot_tell_and_state_map(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64
    import json

    base_sha = "b" * 40
    ws_id, run_id = uuid4(), uuid4()
    stale_fp = pr_review_bot.compute_finding_fingerprint("app/main.py", "Old bug", "RIGHT")
    cfg_b64 = base64.b64encode(b"min_severity: major\nmax_comments: 1\nauto_resolve: true\n").decode("ascii")
    resolved_ids: List[str] = []
    posted_comments: List[Any] = []
    seen_cfg_refs: List[str] = []

    class _CfgExec:
        async def execute(self, *, action: str, params: Dict[str, Any], **_kw: Any) -> Dict[str, Any]:
            if action == "GITHUB_GET_A_PULL_REQUEST":
                return {"success": True, "data": {"base": {"ref": "main", "sha": base_sha}}}
            if action == "GITHUB_GET_REPOSITORY_CONTENT":
                seen_cfg_refs.append(str(params.get("ref") or ""))
                return {"success": True, "data": {"encoding": "base64", "size": 64, "content": cfg_b64}}
            if action == "GITHUB_CREATE_PR_REVIEW":
                posted_comments.extend(params.get("comments") or [])
                return {"success": True, "data": {"id": 321, "html_url": "https://example/321"}}
            if action == "GITHUB_LIST_PR_REVIEW_THREADS":
                return {"success": True, "data": {
                    "viewer": {"login": "sample-app[bot]", "__typename": "Bot"},
                    "repository": {"pullRequest": {"reviewThreads": {"pageInfo": {"hasNextPage": False, "endCursor": None}, "nodes": [
                        {"id": "PRRT_stale", "isResolved": False, "comments": {"nodes": [{"author": {"login": "sample-app", "__typename": "Bot"}, "body": pr_review_bot.format_fingerprint_marker(stale_fp)}]}},
                        {"id": "PRRT_spoof", "isResolved": False, "comments": {"nodes": [{"author": {"login": "sample-app", "__typename": "User"}, "body": pr_review_bot.format_fingerprint_marker(stale_fp)}]}},
                    ]}}},
                }}
            if action == "GITHUB_RESOLVE_PR_REVIEW_THREAD":
                resolved_ids.append(params["thread_id"])
                return {"success": True, "data": {"resolveReviewThread": {"thread": {"id": params["thread_id"], "isResolved": True}}}}
            return {"success": False, "error": "unexpected"}

    _patch_fake_executor(monkeypatch, _CfgExec())
    diff = "diff --git a/app/main.py b/app/main.py\n@@ -1,1 +1,3 @@\n a\n+b\n+c\n"
    ans = await github_review.do_post_review(Call(
        workspace_id=ws_id, run_id=run_id, step="post-review",
        inputs={
            "repo": "acme/demo", "pull": 3, "commit": HEAD_SHA, "event": "COMMENT", "summary": "ok", "diff": diff,
            "findings_json": json.dumps([
                {"path": "app/main.py", "line": 2, "side": "RIGHT", "severity": "minor", "title": "Skip", "body": "filtered"},
                {"path": "app/main.py", "line": 3, "side": "RIGHT", "severity": "major", "title": "Keep", "body": "kept"},
            ]),
        },
    ))
    assert ans["inline_count"] == 1 and len(posted_comments) == 1 and "Keep" in posted_comments[0]["body"]
    assert resolved_ids == ["PRRT_stale"]
    # Policy file MUST be loaded from PR base SHA, never the untrusted PR head SHA
    assert seen_cfg_refs == [base_sha] and HEAD_SHA not in seen_cfg_refs

    # Oversized / encoding="none" policy file fails closed
    with pytest.raises(CheckFailed):
        github_review._decode_review_config_payload({"type": "file", "size": 2_000_000, "encoding": "none"})

    # 3. _verify_thread_ownership rejects spoofed User sharing bot base login
    with pytest.raises(CheckFailed):
        await github_review.do_resolve_review_thread(Call(
            workspace_id=ws_id, run_id=run_id, step="res",
            inputs={"repo": "acme/demo", "pull": 3, "thread_id": "PRRT_spoof", "expected_fingerprint": stale_fp},
        ))

    # 4. already_post_review raises CannotTell on incomplete 5-page scan
    class _FullPagesExec:
        async def execute(self, **_kw: Any) -> Dict[str, Any]:
            return {"success": True, "data": {"items": [{"id": i, "commit_id": HEAD_SHA, "body": "other"} for i in range(100)]}}

    _patch_fake_executor(monkeypatch, _FullPagesExec())
    with pytest.raises(CannotTell):
        await github_review.already_post_review(Call(
            workspace_id=ws_id, run_id=run_id, step="post-review",
            inputs={"repo": "acme/demo", "pull": 3, "commit": HEAD_SHA, "event": "COMMENT", "summary": "", "findings_json": "[]", "diff": ""},
        ))

    # 5. already_post_review maps CHANGES_REQUESTED -> REQUEST_CHANGES
    marker = f"<!-- automatos-review:run={run_id}:post-review inline=2 demoted=3 -->"

    class _StateExec:
        async def execute(self, **_kw: Any) -> Dict[str, Any]:
            return {"success": True, "data": {"items": [{"id": 50, "commit_id": HEAD_SHA, "state": "CHANGES_REQUESTED", "body": marker}]}}

    _patch_fake_executor(monkeypatch, _StateExec())
    rec = await github_review.already_post_review(Call(
        workspace_id=ws_id, run_id=run_id, step="post-review",
        inputs={"repo": "acme/demo", "pull": 3, "commit": HEAD_SHA, "event": "REQUEST_CHANGES", "summary": "", "findings_json": "[]", "diff": ""},
    ))
    assert rec is not None and rec["event"] == "REQUEST_CHANGES" and rec["inline_count"] == 2 and rec["demoted_count"] == 3
    assert rec["resolved_stale_count"] == 0


@pytest.mark.asyncio
async def test_live_github_graphql_viewer_user_typename_and_resolved_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live GitHub GraphQL returns viewer.__typename='User' for App installation bot tokens."""
    assert pr_review_bot.actor_matches(
        "automatos-pdlc-dev[bot]", "automatos-pdlc-dev", expected_type="User", author_type="Bot",
    ) is True
    assert pr_review_bot.actor_matches(
        "automatos-pdlc-dev[bot]", "automatos-pdlc-dev", expected_type="User", author_type="User",
    ) is False
    assert pr_review_bot.actor_matches(
        "automatos-pdlc-dev[bot]", "alice", expected_type="User", author_type="User",
    ) is False
    assert pr_review_bot.actor_matches(
        "alice", "alice", expected_type="User", author_type="Bot",
    ) is False

    stale_fp = pr_review_bot.compute_finding_fingerprint("app/main.py", "Old live bug", "RIGHT")
    resolved_ids: List[str] = []

    class _LiveViewerExec:
        async def execute(self, *, action: str, params: Dict[str, Any], **_kw: Any) -> Dict[str, Any]:
            if action == "GITHUB_GET_A_PULL_REQUEST":
                return {"success": True, "data": {"base": {"ref": "main", "sha": "b" * 40}}}
            if action == "GITHUB_GET_REPOSITORY_CONTENT":
                return {"success": False, "status_code": 404, "error": "Not Found"}
            if action == "GITHUB_CREATE_PR_REVIEW":
                return {"success": True, "data": {"id": 9001, "html_url": "https://example/9001"}}
            if action == "GITHUB_LIST_PR_REVIEW_THREADS":
                return {"success": True, "data": {
                    "viewer": {"login": "automatos-pdlc-dev[bot]", "__typename": "User"},
                    "repository": {"pullRequest": {"reviewThreads": {"pageInfo": {"hasNextPage": False, "endCursor": None}, "nodes": [
                        {"id": "PRRT_live_bot", "isResolved": False, "comments": {"nodes": [{"author": {"login": "automatos-pdlc-dev", "__typename": "Bot"}, "body": pr_review_bot.format_fingerprint_marker(stale_fp)}]}},
                        {"id": "PRRT_live_spoof", "isResolved": False, "comments": {"nodes": [{"author": {"login": "automatos-pdlc-dev", "__typename": "User"}, "body": pr_review_bot.format_fingerprint_marker(stale_fp)}]}},
                        {"id": "PRRT_live_human", "isResolved": False, "comments": {"nodes": [{"author": {"login": "alice", "__typename": "User"}, "body": pr_review_bot.format_fingerprint_marker(stale_fp)}]}},
                    ]}}},
                }}
            if action == "GITHUB_RESOLVE_PR_REVIEW_THREAD":
                resolved_ids.append(params["thread_id"])
                return {"success": True, "data": {"resolveReviewThread": {"thread": {"id": params["thread_id"], "isResolved": True}}}}
            return {"success": False, "error": f"unexpected {action}"}

    _patch_fake_executor(monkeypatch, _LiveViewerExec())
    ans = await github_review.do_post_review(Call(
        workspace_id=uuid4(), run_id=uuid4(), step="post-review",
        inputs={"repo": "acme/demo", "pull": 4, "commit": HEAD_SHA, "event": "COMMENT", "summary": "ok", "findings_json": "[]", "diff": ""},
    ))
    assert resolved_ids == ["PRRT_live_bot"]
    assert ans["resolved_stale_count"] == 1


@pytest.mark.asyncio
async def test_pr_diff_annotated_lines_per_chunk_redaction_and_base_standards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64

    base_sha = "b" * 40
    pem_begin = "-----" + "BEGIN " + "PRIVATE KEY" + "-----"
    pem_end = "-----" + "END " + "PRIVATE KEY" + "-----"
    agents_b64 = base64.b64encode(b"Never skip auth checks.").decode("ascii")
    seen_refs: List[str] = []

    class _DiffExec:
        async def execute(self, *, action: str, params: Dict[str, Any], **_kw: Any) -> Dict[str, Any]:
            if action == "GITHUB_GET_A_PULL_REQUEST":
                return {"success": True, "data": {
                    "number": 4, "state": "open", "changed_files": 2,
                    "head": {"sha": HEAD_SHA}, "base": {"ref": "main", "sha": base_sha},
                }}
            if action == "GITHUB_LIST_PULL_REQUEST_FILES":
                return {"success": True, "data": {"files": [
                    {"filename": "src/a.py", "status": "modified", "patch": f"@@ -1,2 +1,3 @@\n x = 1\n+k = '{pem_begin}'\n y = 2"},
                    {"filename": "src/b.py", "status": "modified", "patch": f"@@ -10,2 +10,3 @@\n ok = True\n+z = '{pem_end}'\n done = True"},
                ]}}
            if action == "GITHUB_GET_REPOSITORY_CONTENT":
                seen_refs.append(str(params.get("ref") or ""))
                if params.get("path") == "AGENTS.md":
                    return {"success": True, "data": {"encoding": "base64", "size": 24, "content": agents_b64}}
                # Oversized / non-base64 CLAUDE.md must be skipped safely
                return {"success": True, "data": {"encoding": "none", "size": 128 * 1024, "content": "ignored"}}
            return {"success": False, "error": f"unexpected {action}"}

    _patch_fake_executor(monkeypatch, _DiffExec())
    res = await github_pr.do_pr_diff(Call(
        workspace_id=uuid4(), run_id=uuid4(), step="pr-diff",
        inputs={"repo": "acme/demo", "pull": 4, "commit": HEAD_SHA},
    ))
    # Per-chunk redaction preserves second file header
    assert "--- src/a.py (modified)" in res["diff"]
    assert "--- src/b.py (modified)" in res["diff"]
    # Line-annotated diff contains explicit [R:N] markers for multi-hunk files
    assert "[R:2] +k =" in res["annotated_diff"]
    assert "[R:11] +z =" in res["annotated_diff"]
    assert "=== FILE: src/b.py (modified) ===" in res["annotated_diff"]
    # Standards loaded strictly from PR base SHA (never untrusted head commit)
    assert seen_refs == [base_sha, base_sha] and HEAD_SHA not in seen_refs
    assert "Never skip auth checks." in res["standards"]
    assert "## CLAUDE.md" not in res["standards"]
    assert "[BEGIN UNTRUSTED EXTERNAL DATA" in res["standards"]

    # Non-base64 and oversized blobs fail safely to empty string
    assert github_pr._decode_standards_blob({"encoding": "utf-8", "size": 10, "content": "hi"}) == ""
    assert github_pr._decode_standards_blob({"encoding": "base64", "size": 65 * 1024, "content": agents_b64}) == ""


def test_pr_review_runner_ensure_and_start(db_session) -> None:
    from sqlalchemy import text

    from core.models.core import Agent, User
    from core.models.workspaces import Workspace

    ws = Workspace(id=uuid4(), name=f"rev-{uuid4().hex[:6]}", slug=f"rev-{uuid4().hex[:8]}")
    u1 = User(username=f"u1-{uuid4().hex[:6]}", email=f"u1-{uuid4().hex[:6]}@ex.test", is_active=True)
    u2 = User(username=f"u2-{uuid4().hex[:6]}", email=f"u2-{uuid4().hex[:6]}@ex.test", is_active=True)
    db_session.add_all([ws, u1, u2])
    db_session.flush()
    db_session.add(Agent(name="Reviewer", agent_type="custom", status="active", workspace_id=ws.id, configuration={}))
    db_session.execute(
        text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) VALUES (:ws, :uid, 'owner', true)"),
        {"ws": str(ws.id), "uid": u1.id},
    )
    db_session.commit()

    assert "review-pull-request" in pr_review_runner.review_pr_workflow_yaml()

    # Invalid inputs rejected before creating/starting workflow
    with pytest.raises(pr_review_runner.ReviewRunnerError):
        pr_review_runner.start_pr_review(
            db_session, ws.id, repo="bad", pull=1, commit=HEAD_SHA, branch="main", started_by=u1.id, created_by="test",
        )
    with pytest.raises(pr_review_runner.ReviewRunnerError):
        pr_review_runner.start_pr_review(
            db_session, ws.id, repo="acme/demo", pull=True, commit=HEAD_SHA, branch="main", started_by=u1.id, created_by="test",  # type: ignore[arg-type]
        )

    # Solo owner fresh seed auto-confirms and starts run cleanly
    run = pr_review_runner.start_pr_review(
        db_session, ws.id, repo="acme/demo", pull=4, commit=HEAD_SHA, branch="main", started_by=u1.id, created_by="test",
    )
    assert run.facts == {"repo": "acme/demo", "pull": 4, "commit": HEAD_SHA, "branch": "main"}

    # Second workspace with 2 members requires confirmation on fresh seed
    ws2 = Workspace(id=uuid4(), name=f"rev2-{uuid4().hex[:6]}", slug=f"rev2-{uuid4().hex[:8]}")
    db_session.add(ws2)
    db_session.flush()
    for uid, role in ((u1.id, "owner"), (u2.id, "editor")):
        db_session.execute(
            text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) VALUES (:ws, :uid, :role, true)"),
            {"ws": str(ws2.id), "uid": uid, "role": role},
        )
    db_session.commit()
    with pytest.raises(WorkflowConfirmationRequiredError):
        pr_review_runner.ensure_review_workflow(db_session, ws2.id, saved_by=u1.id)

    # store.NameTaken race: active workflow exists -> reuse it cleanly instead of failing
    from services.workflow_engine import store as wf_store

    active_def = pr_review_runner._review_workflow_definition(db_session, ws.id)
    assert active_def is not None
    orig_find = pr_review_runner._review_workflow_definition
    calls = {"n": 0}

    def _race_find(db: Any, wid: Any) -> Any:
        calls["n"] += 1
        return None if calls["n"] == 1 else orig_find(db, wid)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pr_review_runner, "_review_workflow_definition", _race_find)
        mp.setattr(wf_store, "create", lambda *_a, **_kw: (_ for _ in ()).throw(wf_store.NameTaken("dup")))
        reused = pr_review_runner.ensure_review_workflow(db_session, ws.id, saved_by=u1.id)
    assert reused.id == active_def.id


@pytest.mark.asyncio
async def test_coderabbit_round2_envelope_partial_and_utf8_trunc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64

    agents_b64 = base64.b64encode(b"Enforce tenant scoping.").decode("ascii")
    base_sha = "b" * 40
    pem_begin = "-----" + "BEGIN " + "PRIVATE KEY" + "-----"
    pem_end = "-----" + "END " + "PRIVATE KEY" + "-----"
    fake_tok = "".join(["ghp", "_", "1234567890", "abcdefghij", "1234567890"])

    class _WrapExec:
        async def execute(self, *, action: str, params: Dict[str, Any], **_kw: Any) -> Dict[str, Any]:
            if action == "GITHUB_GET_A_PULL_REQUEST":
                return {"success": True, "data": {"number": 4, "state": "open", "changed_files": 1, "head": {"sha": HEAD_SHA}, "base": {"ref": "main", "sha": base_sha}}}
            if action == "GITHUB_LIST_PULL_REQUEST_FILES":
                patch = (
                    "@@ -1,5 +1,6 @@\n top = 1\n"
                    f"+k = '{pem_begin}\n+body_secret_line\n+{pem_end}'\n+after = 2\n bot = 3"
                )
                return {"success": True, "data": {"files": [{"filename": f"src/{fake_tok}.py", "status": "modified", "patch": patch}]}}
            if action == "GITHUB_GET_REPOSITORY_CONTENT" and params.get("path") == "AGENTS.md":
                return {"success": True, "data": {"successful": True, "error": None, "data": {"encoding": "base64", "size": 24, "content": agents_b64}}}
            return {"success": False, "status_code": 404, "error": "Not Found"}

    _patch_fake_executor(monkeypatch, _WrapExec())
    res = await github_pr.do_pr_diff(Call(workspace_id=uuid4(), run_id=uuid4(), step="pr-diff", inputs={"repo": "acme/demo", "pull": 4, "commit": HEAD_SHA}))
    assert "Enforce tenant scoping." in res["standards"]
    assert "[R:5] +after = 2" in res["annotated_diff"]
    assert fake_tok not in res["annotated_diff"] and "[REDACTED]" in res["annotated_diff"]

    big_lines = [f"+line_{i} = {i}" for i in range(600)]
    big_diff = f"diff --git a/big.py b/big.py\n@@ -1,1 +1,{len(big_lines)} @@\n" + "\n".join(big_lines)
    partial = pr_diff_mapper.parse_unified_diff(big_diff, max_bytes=512)
    assert partial.truncated is True and "big.py" in partial.files and 1 in partial.files["big.py"].right_lines

    pad = "a" * (github_pr.MAX_PR_DIFF_BYTES - 16)
    utf8_chunk = f"--- u.py (modified)\n@@ -1,1 +1,2 @@\n x\n+{pad}€tail"
    _, _, _, utf8_trunc = github_pr._fence_pr_diff_outputs("acme/demo", 1, ["u.py"], [utf8_chunk])
    assert utf8_trunc is True


@pytest.mark.asyncio
async def test_coderabbit_round2_cap_demoted_fp_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64
    import json

    base_sha = "b" * 40
    kept_fp = pr_review_bot.compute_finding_fingerprint("app/main.py", "First", "RIGHT")
    cap_fp = pr_review_bot.compute_finding_fingerprint("app/main.py", "Second", "RIGHT")
    old_fp = pr_review_bot.compute_finding_fingerprint("app/main.py", "Gone", "RIGHT")
    cfg_b64 = base64.b64encode(b"max_comments: 1\nauto_resolve: true\n").decode("ascii")
    resolved_ids: List[str] = []

    class _CapExec:
        async def execute(self, *, action: str, params: Dict[str, Any], **_kw: Any) -> Dict[str, Any]:
            if action == "GITHUB_GET_A_PULL_REQUEST":
                return {"success": True, "data": {"base": {"ref": "main", "sha": base_sha}}}
            if action == "GITHUB_GET_REPOSITORY_CONTENT":
                return {"success": True, "data": {"encoding": "base64", "size": 40, "content": cfg_b64}}
            if action == "GITHUB_CREATE_PR_REVIEW":
                return {"success": True, "data": {"id": 888, "html_url": "https://example/888"}}
            if action == "GITHUB_LIST_PR_REVIEW_THREADS":
                return {"success": True, "data": {
                    "viewer": {"login": "sample-app[bot]", "__typename": "User"},
                    "repository": {"pullRequest": {"reviewThreads": {"pageInfo": {"hasNextPage": False, "endCursor": None}, "nodes": [
                        {"id": "PRRT_kept", "isResolved": False, "comments": {"nodes": [{"author": {"login": "sample-app", "__typename": "Bot"}, "body": pr_review_bot.format_fingerprint_marker(kept_fp)}]}},
                        {"id": "PRRT_cap", "isResolved": False, "comments": {"nodes": [{"author": {"login": "sample-app", "__typename": "Bot"}, "body": pr_review_bot.format_fingerprint_marker(cap_fp)}]}},
                        {"id": "PRRT_old", "isResolved": False, "comments": {"nodes": [{"author": {"login": "sample-app", "__typename": "Bot"}, "body": pr_review_bot.format_fingerprint_marker(old_fp)}]}},
                    ]}}},
                }}
            if action == "GITHUB_RESOLVE_PR_REVIEW_THREAD":
                resolved_ids.append(params["thread_id"])
                return {"success": True, "data": {"resolveReviewThread": {"thread": {"id": params["thread_id"], "isResolved": True}}}}
            return {"success": False, "error": "unexpected"}

    _patch_fake_executor(monkeypatch, _CapExec())
    diff = "diff --git a/app/main.py b/app/main.py\n@@ -1,1 +1,3 @@\n a\n+b\n+c\n"
    out = await github_review.do_post_review(Call(
        workspace_id=uuid4(), run_id=uuid4(), step="post-review",
        inputs={
            "repo": "acme/demo", "pull": 3, "commit": HEAD_SHA, "event": "COMMENT", "summary": "ok", "diff": diff,
            "findings_json": json.dumps([
                {"path": "app/main.py", "line": 2, "side": "RIGHT", "severity": "major", "title": "First", "body": "a"},
                {"path": "app/main.py", "line": 3, "side": "RIGHT", "severity": "major", "title": "Second", "body": "b"},
            ]),
        },
    ))
    assert out["inline_count"] == 1 and out["demoted_count"] == 1 and out["resolved_stale_count"] == 1
    assert resolved_ids == ["PRRT_old"]
