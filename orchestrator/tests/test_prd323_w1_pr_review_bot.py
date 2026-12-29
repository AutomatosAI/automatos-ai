"""PRD-323 Wave 1: Sovereign PR Review Bot comprehensive test suite.

Covers:
- `services.pdlc.pr_diff_mapper`: unified-diff hunk parsing (git diff + github.pr-diff formats),
  lockfile/binary/generated/custom ignore filtering, 32 KB cap, secret redaction, Rule 10 fencing,
  explicit [R:N]/[L:N] markers, snap distance, and deterministic out-of-hunk demotion.
- `services.native_github`: GITHUB_CREATE_PR_REVIEW, GITHUB_LIST_PR_REVIEW_THREADS,
  GITHUB_RESOLVE_PR_REVIEW_THREAD (happy paths, GraphQL errors, strict input validation).
- `services.pdlc.github_checks`: backward-compatible defaults + parameterized check_name/conclusion.
- `services.pdlc.pr_review_bot`: YAML 1.2 strict `.automatos-review.yaml` loader, fenced
  AGENTS.md/CLAUDE.md standards loader, structured findings parser, fingerprints, ReviewVerdict,
  compose_review_payload, and stale-thread auto-resolution matching.
- `services.workflow_engine.checks.github_review`: `github.post-review` and
  `github.resolve-review-thread` checks + catalogue registration.
- `services.pdlc/review-pull-request.yaml`: parses and passes meaning check cleanly.
- `services.connector_signals`: expanded GitHub PR lifecycle and comment signal allowlist.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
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
from services.pdlc import github_checks, pr_diff_mapper, pr_review_bot
from services.workflow_engine.checks import CATALOGUE, github as gh_checks, github_review
from services.workflow_engine.checks.base import Call, CheckFailed, NoAnswer
from services.workflow_engine.format.parse import parse as parse_workflow

_FAKE_GH_TOKEN = "".join(["ghp", "_", "1234567890", "abcdefghij", "1234567890"])
_FAKE_GH_PREFIX = "".join(["ghp", "_", "1234567890"])
_FAKE_API_KEY = "".join(["sk", "-", "1234567890", "abcdefghijklmnop"])
_FAKE_API_PREFIX = "".join(["sk", "-", "1234567890"])

SAMPLE_GIT_DIFF = f"""diff --git a/app/main.py b/app/main.py
index 1111111..2222222 100644
--- a/app/main.py
+++ b/app/main.py
@@ -10,2 +10,5 @@ def existing():
     return 1
 
+def cancel_order(order_id: str):
+    token = "{_FAKE_GH_TOKEN}"
+    return _ORDERS.pop(order_id, None)
diff --git a/package-lock.json b/package-lock.json
index 3333333..4444444 100644
--- a/package-lock.json
+++ b/package-lock.json
@@ -1,1 +1,2 @@
 {{
+  "lockfileVersion": 3
 }}
diff --git a/assets/logo.png b/assets/logo.png
Binary files a/assets/logo.png and b/assets/logo.png differ
"""

from modules.tools.untrusted_output import BEGIN_MARKER, END_MARKER, fence_external_tool_output

SAMPLE_PR_DIFF_FENCED = fence_external_tool_output(
    """--- app/main.py (modified)
@@ -10,3 +10,5 @@ def existing():
     return 1
+def delete_item(item_id):
+    return _ITEMS.pop(item_id)""",
    source="github:pr-diff:acme/demo#3",
    tool_name="github.pr-diff",
)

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
def _clean_github_cache(monkeypatch: pytest.MonkeyPatch) -> Any:
    github_app.clear_token_cache()
    reset_encryption_service()
    monkeypatch.setattr(
        config, "CREDENTIAL_ENCRYPTION_KEY", Fernet.generate_key().decode("utf-8"), raising=False,
    )
    yield
    github_app.clear_token_cache()
    reset_encryption_service()


def _fake_github_app_db(rsa_pem: str, app_id: str = "101") -> Dict[str, Any]:
    return {
        "app_id": app_id,
        "installation_id": "999",
        "private_key_pem": rsa_pem,
        "api_base_url": "https://api.github.com",
    }


def _patch_fake_executor(monkeypatch: pytest.MonkeyPatch, fake_exec: Any) -> None:
    @asynccontextmanager
    async def _ctx(_workspace_id: Any) -> Any:
        yield fake_exec

    monkeypatch.setattr(gh_checks, "_executor", _ctx)


# ---------------------------------------------------------------------------
# 1. Diff-Hunk Line Mapper
# ---------------------------------------------------------------------------


def test_diff_mapper_parses_hunks_filters_noise_redacts_and_fences() -> None:
    mapped = pr_diff_mapper.parse_unified_diff(SAMPLE_GIT_DIFF, ignore_paths=["docs/**"])
    assert list(mapped.files) == ["app/main.py"]
    assert "package-lock.json" in mapped.ignored_files
    assert "assets/logo.png" in mapped.ignored_files
    assert mapped.is_valid_anchor("app/main.py", 12, "RIGHT") is True
    assert mapped.is_valid_anchor("app/main.py", 99, "RIGHT") is False
    assert mapped.is_valid_anchor("app/main.py", True, "RIGHT") is False  # type: ignore[arg-type]

    rendered = mapped.format_for_llm(source="github:pr-diff:acme/demo#1")
    assert "[R:12] +def cancel_order(order_id: str):" in rendered
    assert _FAKE_GH_PREFIX not in rendered
    assert BEGIN_MARKER in rendered and END_MARKER in rendered


def test_diff_mapper_parses_fenced_github_pr_diff_format_and_caps_bytes() -> None:
    mapped = pr_diff_mapper.parse_unified_diff(SAMPLE_PR_DIFF_FENCED)
    assert list(mapped.files) == ["app/main.py"]
    assert mapped.is_valid_anchor("app/main.py", 12, "RIGHT") is True
    assert mapped.is_valid_anchor("app/main.py", 15, "RIGHT") is False

    tiny_mapped = pr_diff_mapper.parse_unified_diff(SAMPLE_GIT_DIFF, max_bytes=10)
    assert tiny_mapped.truncated is True
    assert tiny_mapped.files == {}


def test_diff_mapper_custom_ignore_globs_and_out_of_hunk_demotion() -> None:
    diff = SAMPLE_GIT_DIFF + (
        "diff --git a/docs/generated.md b/docs/generated.md\n"
        "--- a/docs/generated.md\n+++ b/docs/generated.md\n"
        "@@ -1,1 +1,2 @@\n line\n+more\n"
    )
    mapped = pr_diff_mapper.parse_unified_diff(diff, ignore_paths=["docs/*.md"])
    assert "docs/generated.md" in mapped.ignored_files

    findings = [
        {"path": "app/main.py", "line": 12, "side": "RIGHT", "severity": "major", "title": "Auth missing", "body": "Add auth"},
        {"path": "app/main.py", "line": 1, "side": "RIGHT", "severity": "minor", "title": "Out of hunk", "body": "Demote"},
        {"path": "app/main.py", "line": "abc", "side": "RIGHT", "severity": "minor", "title": "Bad line", "body": "Demote"},
        {"path": "app/main.py", "line": 12, "side": "MIDDLE", "severity": "minor", "title": "Bad side", "body": "Demote"},
    ]
    inline, demoted = pr_diff_mapper.filter_and_anchor_findings(findings, mapped)
    assert len(inline) == 1 and inline[0]["line"] == 12
    assert len(demoted) == 3

    snapped_inline, snapped_demoted = pr_diff_mapper.filter_and_anchor_findings(
        [{"path": "app/main.py", "line": 9, "side": "RIGHT", "severity": "minor", "title": "Near", "body": "Snap"}],
        mapped,
        allow_snap_distance=2,
    )
    assert len(snapped_inline) == 1 and snapped_inline[0]["snapped"] is True and snapped_demoted == []


# ---------------------------------------------------------------------------
# 2. Native GitHub PR Reviews & GraphQL Thread Actions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_native_github_pr_review_and_graphql_threads(rsa_pem: str, monkeypatch: pytest.MonkeyPatch) -> None:
    async def _allow_all(_action: str) -> None:
        return None

    monkeypatch.setattr("core.composio.deny_list.composio_action_denial_async", _allow_all)
    exp = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    seen: List[Dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        body = json.loads(req.content.decode("utf-8")) if req.content else {}
        seen.append({"method": req.method, "url": url, "body": body})
        if url.endswith("/access_tokens"):
            return httpx.Response(201, json={"token": "ghs_tok", "expires_at": exp, "permissions": body.get("permissions", {})})
        if url.endswith("/pulls/7/reviews"):
            assert body["commit_id"] == HEAD_SHA
            assert body["event"] == "COMMENT"
            assert len(body["comments"]) == 1
            return httpx.Response(200, json={"id": 4242, "html_url": "https://github.com/acme/demo/pull/7#pullrequestreview-4242"})
        if url.endswith("/graphql"):
            query = body.get("query", "")
            if "ListPrReviewThreadsByNode" in query:
                return httpx.Response(200, json={
                    "data": {
                        "node": {
                            "reviewThreads": {
                                "pageInfo": {"hasNextPage": False, "endCursor": None},
                                "nodes": [{"id": "PRRT_node1", "isResolved": False, "path": "app/main.py", "line": 12}],
                            }
                        }
                    }
                })
            if "ListPrReviewThreads" in query:
                return httpx.Response(200, json={
                    "data": {
                        "repository": {
                            "pullRequest": {
                                "reviewThreads": {
                                    "pageInfo": {"hasNextPage": False, "endCursor": None},
                                    "nodes": [{"id": "PRRT_abc123", "isResolved": False, "path": "app/main.py", "line": 12}],
                                }
                            }
                        }
                    }
                })
            if "ResolveReviewThread" in query:
                return httpx.Response(200, json={
                    "data": {"resolveReviewThread": {"thread": {"id": "PRRT_abc123", "isResolved": True}}}
                })
        return httpx.Response(404)

    executor = native_github.NativeGitHubExecutor(
        None, None, _fake_github_app_db(rsa_pem), transport=httpx.MockTransport(handler),
    )
    ws_id = uuid4()

    created = await executor.execute(
        action="GITHUB_CREATE_PR_REVIEW",
        params={
            "owner": "acme",
            "repo": "demo",
            "pull_number": 7,
            "commit_id": HEAD_SHA,
            "event": "COMMENT",
            "body": "Summary",
            "comments": [{"path": "app/main.py", "line": 12, "side": "RIGHT", "body": "Fix auth"}],
        },
        workspace_id=ws_id,
    )
    assert created["success"] is True and created["data"]["id"] == 4242

    listed = await executor.execute(
        action="GITHUB_LIST_PR_REVIEW_THREADS",
        params={"owner": "acme", "repo": "demo", "pull_number": 7, "first": 20},
        workspace_id=ws_id,
    )
    assert listed["success"] is True
    nodes = listed["data"]["repository"]["pullRequest"]["reviewThreads"]["nodes"]
    assert nodes[0]["id"] == "PRRT_abc123"

    listed_node = await executor.execute(
        action="GITHUB_LIST_PR_REVIEW_THREADS",
        params={"owner": "acme", "repo": "demo", "pull_request_id": "PR_kwDO1234", "first": 10},
        workspace_id=ws_id,
    )
    assert listed_node["success"] is True
    assert listed_node["data"]["node"]["reviewThreads"]["nodes"][0]["id"] == "PRRT_node1"

    resolved = await executor.execute(
        action="GITHUB_RESOLVE_PR_REVIEW_THREAD",
        params={"owner": "acme", "repo": "demo", "thread_id": "PRRT_abc123"},
        workspace_id=ws_id,
    )
    assert resolved["success"] is True
    assert resolved["data"]["resolveReviewThread"]["thread"]["isResolved"] is True


@pytest.mark.asyncio
async def test_native_github_pr_review_validation_rejects_bad_inputs(rsa_pem: str, monkeypatch: pytest.MonkeyPatch) -> None:
    async def _allow_all(_action: str) -> None:
        return None

    monkeypatch.setattr("core.composio.deny_list.composio_action_denial_async", _allow_all)
    executor = native_github.NativeGitHubExecutor(
        None, None, _fake_github_app_db(rsa_pem), transport=httpx.MockTransport(lambda _r: httpx.Response(500)),
    )
    ws_id = uuid4()

    bad_event = await executor.execute(
        action="GITHUB_CREATE_PR_REVIEW",
        params={"owner": "acme", "repo": "demo", "pull_number": 1, "event": "MERGE"},
        workspace_id=ws_id,
    )
    assert bad_event["success"] is False and "event" in bad_event["error"].lower()

    bad_sha = await executor.execute(
        action="GITHUB_CREATE_PR_REVIEW",
        params={"owner": "acme", "repo": "demo", "pull_number": 1, "commit_id": "not-a-sha"},
        workspace_id=ws_id,
    )
    assert bad_sha["success"] is False and "40-character" in bad_sha["error"]

    too_many = await executor.execute(
        action="GITHUB_CREATE_PR_REVIEW",
        params={
            "owner": "acme",
            "repo": "demo",
            "pull_number": 1,
            "comments": [{"path": "a.py", "line": 1, "side": "RIGHT", "body": "x"}] * 26,
        },
        workspace_id=ws_id,
    )
    assert too_many["success"] is False and "25" in too_many["error"]

    bad_path = await executor.execute(
        action="GITHUB_CREATE_PR_REVIEW",
        params={
            "owner": "acme",
            "repo": "demo",
            "pull_number": 1,
            "comments": [{"path": "../etc/passwd", "line": 1, "side": "RIGHT", "body": "x"}],
        },
        workspace_id=ws_id,
    )
    assert bad_path["success"] is False and "path" in bad_path["error"].lower()

    bad_thread = await executor.execute(
        action="GITHUB_RESOLVE_PR_REVIEW_THREAD",
        params={"owner": "acme", "repo": "demo", "thread_id": "bad id! } mutation {"},
        workspace_id=ws_id,
    )
    assert bad_thread["success"] is False and "thread_id" in bad_thread["error"]


# ---------------------------------------------------------------------------
# 3. Parameterized GitHub Check Runs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_github_checks_backward_compat_and_parameterized_review_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    posted: List[Dict[str, Any]] = []

    async def _fake_mint(_ws: Any, _repo: str, _perms: Any, transport: Any = None) -> Any:
        return "ghs_tok", "https://api.github.com", 101

    async def _fake_req(method: str, url: str, _tok: str, *, json_body: Any = None, transport: Any = None) -> httpx.Response:
        posted.append({"method": method, "url": url, "body": json_body})
        return httpx.Response(201, json={"id": 88, "html_url": "https://github.com/acme/demo/runs/88"})

    monkeypatch.setattr(github_checks, "_mint_token", _fake_mint)
    monkeypatch.setattr(github_checks, "_github_request", _fake_req)

    # Default backward-compatible behavior
    default_res = await github_checks.post_commit_check(
        uuid4(), "acme/demo", HEAD_SHA, "main", "Alice", run_id=uuid4(),
    )
    assert default_res["name"] == "automatos/approved (main)"
    assert default_res["conclusion"] == "success"
    assert posted[0]["body"]["name"] == "automatos/approved (main)"
    assert posted[0]["body"]["conclusion"] == "success"

    # Parameterized PR review check runs
    for conclusion in ("success", "neutral", "failure"):
        res = await github_checks.post_commit_check(
            uuid4(),
            "acme/demo",
            HEAD_SHA,
            "main",
            "Automatos Bot",
            run_id=uuid4(),
            check_name="automatos/pr-review",
            conclusion=conclusion,
            title="PR Review Verdict",
            summary=f"Verdict: {conclusion}",
        )
        assert res["name"] == "automatos/pr-review"
        assert res["conclusion"] == conclusion

    # Invalid conclusion rejected
    with pytest.raises(github_checks.GithubCheckFailedError):
        await github_checks.post_commit_check(
            uuid4(), "acme/demo", HEAD_SHA, "main", "Bot", run_id=uuid4(),
            check_name="automatos/pr-review", conclusion="skipped",
        )

    # Invalid check_name rejected
    with pytest.raises(github_checks.GithubCheckFailedError):
        await github_checks.post_commit_check(
            uuid4(), "acme/demo", HEAD_SHA, "main", "Bot", run_id=uuid4(),
            check_name="bad\nname", conclusion="neutral",
        )

    # Reserved automatos/approved prefix rejected on explicit check_name
    with pytest.raises(github_checks.GithubCheckFailedError):
        await github_checks.post_commit_check(
            uuid4(), "acme/demo", HEAD_SHA, "main", "Bot", run_id=uuid4(),
            check_name="automatos/approved (main)", conclusion="success",
        )

    # Secret redaction applied to title, summary, and approvers
    posted.clear()
    await github_checks.post_commit_check(
        uuid4(),
        "acme/demo",
        HEAD_SHA,
        "main",
        _FAKE_GH_TOKEN,
        run_id=uuid4(),
        check_name="automatos/pr-review",
        conclusion="neutral",
        title=f"Key {_FAKE_API_KEY}",
        summary=f"Token {_FAKE_GH_TOKEN} leaked",
    )
    sent_out = posted[0]["body"]["output"]
    assert _FAKE_API_PREFIX not in sent_out["title"]
    assert _FAKE_GH_PREFIX not in sent_out["summary"]


# ---------------------------------------------------------------------------
# 4. PR Review Bot Config, Standards Fencing, Verdict & Auto-Resolve
# ---------------------------------------------------------------------------


def test_review_config_yaml12_validation_and_standards_fencing() -> None:
    valid_yaml = """
enabled: true
triggers: [webhook, mention]
lenses: [correctness, appsec, sre]
min_severity: major
block_on: blocker
ignore_paths: ["docs/**", "*.md"]
max_comments: 10
auto_resolve: false
check_name: automatos/pr-review
"""
    cfg = pr_review_bot.parse_review_config(valid_yaml)
    assert cfg.enabled is True
    assert cfg.triggers == ("webhook", "mention")
    assert cfg.lenses == ("correctness", "appsec", "sre")
    assert cfg.min_severity == "major"
    assert cfg.block_on == "blocker"
    assert cfg.max_comments == 10
    assert cfg.auto_resolve is False

    # Empty YAML yields defaults
    assert pr_review_bot.parse_review_config("") == pr_review_bot.ReviewBotConfig()

    # YAML 1.1 implicit boolean 'yes' MUST fail under YAML 1.2 loader
    with pytest.raises(pr_review_bot.ReviewConfigError):
        pr_review_bot.parse_review_config("enabled: yes\n")

    with pytest.raises(pr_review_bot.ReviewConfigError):
        pr_review_bot.parse_review_config("unknown_key: true\n")

    with pytest.raises(pr_review_bot.ReviewConfigError):
        pr_review_bot.parse_review_config("max_comments: 30\n")

    with pytest.raises(pr_review_bot.ReviewConfigError):
        pr_review_bot.parse_review_config("ignore_paths: ['../secret']\n")

    with pytest.raises(pr_review_bot.ReviewConfigError):
        pr_review_bot.parse_review_config("check_name: automatos/approved (main)\n")

    # Process-wide yaml.safe_load MUST remain untouched
    import yaml as _yaml

    assert _yaml.safe_load("yes") is True

    # Standards loader redacts secrets, caps at 8 KB, and fences as untrusted data
    standards = pr_review_bot.build_standards_context({
        "AGENTS.md": f"Always validate auth. token={_FAKE_GH_TOKEN} " + ("x" * 10_000),
        "CLAUDE.md": "Keep functions short.",
    })
    assert BEGIN_MARKER in standards and END_MARKER in standards
    assert _FAKE_GH_PREFIX not in standards
    assert len(standards.encode("utf-8")) <= pr_review_bot.MAX_STANDARDS_BYTES + 400


def test_review_findings_verdict_payload_and_auto_resolve() -> None:
    raw = """```json
{
  "summary": "Found one auth issue",
  "findings": [
    {"path": "app/main.py", "line": 12, "side": "RIGHT", "severity": "high", "title": "Missing auth", "body": "Add Depends(auth)"},
    {"path": "app/main.py", "line": 13, "side": "RIGHT", "severity": "low", "title": "Minor style", "body": "Nit"}
  ]
}
```"""
    summary, findings = pr_review_bot.parse_review_findings(raw)
    assert summary == "Found one auth issue"
    assert [f.severity for f in findings] == ["major", "nit"]

    filtered = pr_review_bot.filter_findings_by_severity(findings, "minor")
    assert len(filtered) == 1 and filtered[0].severity == "major"

    # Verdict mapping
    assert pr_review_bot.verdict_for_event("APPROVE") == "success"
    assert pr_review_bot.verdict_for_event("REQUEST_CHANGES") == "failure"
    assert pr_review_bot.verdict_for_event("COMMENT") == "neutral"

    v_block = pr_review_bot.compute_review_verdict(filtered, block_on="major", allow_approve=True)
    assert v_block.event == "REQUEST_CHANGES" and v_block.conclusion == "failure" and v_block.blocking_count == 1

    v_approve = pr_review_bot.compute_review_verdict([], block_on="major", allow_approve=True)
    assert v_approve.event == "APPROVE" and v_approve.conclusion == "success"

    v_comment = pr_review_bot.compute_review_verdict(filtered, block_on="none")
    assert v_comment.event == "COMMENT" and v_comment.conclusion == "neutral"

    # Compose payload embeds fingerprint marker & enforces cap
    mapped = pr_diff_mapper.parse_unified_diff(SAMPLE_GIT_DIFF)
    body, comments, demoted = pr_review_bot.compose_review_payload(
        findings, mapped, summary=summary, max_comments=1,
    )
    assert len(comments) == 1 and len(demoted) == 1
    fp = comments[0]["fingerprint"]
    assert pr_review_bot.extract_fingerprint_marker(comments[0]["body"]) == fp
    assert "Additional findings" in body

    # Auto-resolve matches only unresolved bot threads whose fingerprint disappeared
    stale_fp = pr_review_bot.compute_finding_fingerprint("app/main.py", "Old bug", "RIGHT")
    threads = [
        {"id": "PRRT_stale", "isResolved": False, "author": "automatos-bot[bot]", "body": f"old {pr_review_bot.format_fingerprint_marker(stale_fp)}"},
        {"id": "PRRT_active", "isResolved": False, "author": "automatos-bot[bot]", "body": f"cur {pr_review_bot.format_fingerprint_marker(fp)}"},
        {"id": "PRRT_human", "isResolved": False, "author": "alice", "body": f"spoof {pr_review_bot.format_fingerprint_marker(stale_fp)}"},
        {"id": "PRRT_done", "isResolved": True, "author": "automatos-bot[bot]", "body": f"done {pr_review_bot.format_fingerprint_marker(stale_fp)}"},
    ]
    to_resolve = pr_review_bot.find_threads_to_resolve(threads, [fp], bot_login="automatos-bot[bot]")
    assert to_resolve == [{"thread_id": "PRRT_stale", "fingerprint": stale_fp}]


# ---------------------------------------------------------------------------
# 5. PRD-320 Checks & Built-in Workflow Compilation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prd320_github_review_checks_and_resolve_ownership(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "github.post-review" in CATALOGUE
    assert "github.resolve-review-thread" in CATALOGUE
    assert "github.review-check" in CATALOGUE
    assert CATALOGUE["github.post-review"].spec.changes is True
    assert CATALOGUE["github.resolve-review-thread"].spec.changes is True
    assert CATALOGUE["github.review-check"].spec.changes is True

    fp = pr_review_bot.compute_finding_fingerprint("app/main.py", "Auth missing", "RIGHT")
    calls: List[Dict[str, Any]] = []

    responses: Dict[str, Dict[str, Any]] = {
        "GITHUB_GET_A_PULL_REQUEST": {"success": True, "data": {"base": {"ref": "main", "sha": "b" * 40}}},
        "GITHUB_GET_REPOSITORY_CONTENT": {"success": False, "status_code": 404, "error": "Not Found"},
        "GITHUB_CREATE_PR_REVIEW": {"success": True, "data": {"id": 555, "html_url": "https://github.com/acme/demo/pull/3#r555"}},
        "GITHUB_LIST_PR_REVIEW_THREADS": {
            "success": True,
            "data": {
                "viewer": {"login": "automatos-bot[bot]", "__typename": "Bot"},
                "repository": {
                    "pullRequest": {
                        "reviewThreads": {
                            "pageInfo": {"hasNextPage": False, "endCursor": None},
                            "nodes": [
                                {"id": "PRRT_bot1", "isResolved": False, "comments": {"nodes": [{"author": {"login": "automatos-bot", "__typename": "Bot"}, "body": f"msg {pr_review_bot.format_fingerprint_marker(fp)}"}]}},
                                {"id": "PRRT_human1", "isResolved": False, "comments": {"nodes": [{"author": {"login": "alice", "__typename": "User"}, "body": f"spoof {pr_review_bot.format_fingerprint_marker(fp)}"}]}},
                            ],
                        }
                    }
                },
            },
        },
    }

    class _FakeExec:
        async def execute(self, *, action: str, params: Dict[str, Any], **_kw: Any) -> Dict[str, Any]:
            calls.append({"action": action, "params": params})
            if action == "GITHUB_RESOLVE_PR_REVIEW_THREAD":
                return {"success": True, "data": {"resolveReviewThread": {"thread": {"id": params["thread_id"], "isResolved": True}}}}
            return responses.get(action, {"success": False, "error": f"unexpected {action}"})

    _patch_fake_executor(monkeypatch, _FakeExec())
    ws_id, run_id = uuid4(), uuid4()

    # Post review anchors valid line & demotes invalid line without sending it to GitHub
    post_call = Call(
        workspace_id=ws_id,
        run_id=run_id,
        step="post-review",
        inputs={
            "repo": "acme/demo",
            "pull": 3,
            "commit": HEAD_SHA,
            "event": "COMMENT",
            "summary": "Review summary",
            "findings_json": json.dumps([
                {"path": "app/main.py", "line": 12, "side": "RIGHT", "severity": "major", "title": "Auth missing", "body": "Add auth"},
                {"path": "app/main.py", "line": 999, "side": "RIGHT", "severity": "minor", "title": "Bad line", "body": "Should demote"},
            ]),
            "diff": SAMPLE_PR_DIFF_FENCED,
        },
    )
    post_ans = await github_review.do_post_review(post_call)
    assert post_ans["review_id"] == 555
    assert post_ans["inline_count"] == 1
    assert post_ans["demoted_count"] == 1
    review_call = next(c for c in calls if c["action"] == "GITHUB_CREATE_PR_REVIEW")
    assert review_call["params"]["comments"][0]["line"] == 12

    # Resolve verified bot thread succeeds
    resolve_ans = await github_review.do_resolve_review_thread(
        Call(
            workspace_id=ws_id,
            run_id=run_id,
            step="resolve",
            inputs={"repo": "acme/demo", "pull": 3, "thread_id": "PRRT_bot1", "expected_fingerprint": fp},
        )
    )
    assert resolve_ans == {"thread_id": "PRRT_bot1", "resolved": True, "fingerprint": fp}

    # Resolve human thread (missing fingerprint marker) fails closed
    with pytest.raises(CheckFailed):
        await github_review.do_resolve_review_thread(
            Call(
                workspace_id=ws_id,
                run_id=run_id,
                step="resolve",
                inputs={"repo": "acme/demo", "pull": 3, "thread_id": "PRRT_human1", "expected_fingerprint": fp},
            )
        )

    # Resolve missing thread fails closed
    with pytest.raises(CheckFailed):
        await github_review.do_resolve_review_thread(
            Call(
                workspace_id=ws_id,
                run_id=run_id,
                step="resolve",
                inputs={"repo": "acme/demo", "pull": 3, "thread_id": "PRRT_missing", "expected_fingerprint": fp},
            )
        )

    # Idempotency check: already_post_review detects matching run marker at pinned commit
    marker = f"<!-- automatos-review:run={run_id}:post-review inline=1 demoted=1 -->"

    class _AlreadyExec:
        async def execute(self, *, action: str, **_kw: Any) -> Dict[str, Any]:
            if action == "GITHUB_LIST_PR_REVIEWS":
                return {
                    "success": True,
                    "data": {
                        "items": [
                            {"id": 777, "commit_id": HEAD_SHA, "state": "COMMENTED", "body": f"ok {marker}", "html_url": "https://example/777"},
                        ]
                    },
                }
            if action == "GITHUB_LIST_PR_REVIEW_THREADS":
                return {
                    "success": True,
                    "data": {
                        "viewer": {"login": "automatos-bot[bot]", "__typename": "Bot"},
                        "repository": {
                            "pullRequest": {
                                "reviewThreads": {
                                    "pageInfo": {"hasNextPage": False, "endCursor": None},
                                    "nodes": [
                                        {"id": "PRRT_done", "isResolved": True, "comments": {"nodes": [{"author": {"login": "automatos-bot", "__typename": "Bot"}, "body": f"x {pr_review_bot.format_fingerprint_marker(fp)}"}]}},
                                    ],
                                }
                            }
                        },
                    },
                }
            return {"success": False, "error": "unexpected"}

    _patch_fake_executor(monkeypatch, _AlreadyExec())
    existing_rev = await github_review.already_post_review(post_call)
    assert existing_rev is not None and existing_rev["review_id"] == 777
    assert existing_rev["event"] == "COMMENT"
    assert existing_rev["inline_count"] == 1 and existing_rev["demoted_count"] == 1
    existing_thr = await github_review.already_resolve_review_thread(
        Call(
            workspace_id=ws_id,
            run_id=run_id,
            step="resolve",
            inputs={"repo": "acme/demo", "pull": 3, "thread_id": "PRRT_done", "expected_fingerprint": fp},
        )
    )
    assert existing_thr == {"thread_id": "PRRT_done", "resolved": True, "fingerprint": fp}

    # Upstream failure raises NoAnswer
    class _FailExec:
        async def execute(self, **_kw: Any) -> Dict[str, Any]:
            return {"success": False, "error": "rate limit"}

    _patch_fake_executor(monkeypatch, _FailExec())
    with pytest.raises(NoAnswer):
        await github_review.do_post_review(post_call)


def test_review_pull_request_builtin_workflow_compiles_cleanly() -> None:
    yaml_path = Path(__file__).resolve().parents[1] / "services" / "pdlc" / "review-pull-request.yaml"
    source = yaml_path.read_text(encoding="utf-8")
    spec_catalogue = {name: chk.spec for name, chk in CATALOGUE.items()}
    parsed = parse_workflow(source, spec_catalogue)
    assert parsed.body["name"] == "review-pull-request"
    step_ids = [step["id"] for step in parsed.body["steps"]]
    assert step_ids == ["pr-diff", "load-spec", "review", "post-review", "review-check"]
    assert "github.commit-check" not in source
    assert "github.review-check" in source


# ---------------------------------------------------------------------------
# 6. Expanded GitHub Webhook Signals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "event_type,payload,expected_kind",
    [
        ("pull_request", {"action": "synchronize", "repository": {"full_name": "acme/demo"}, "pull_request": {"number": 4, "title": "Fix"}}, "github.pull_request.synchronize"),
        ("pull_request", {"action": "ready_for_review", "repository": {"full_name": "acme/demo"}, "pull_request": {"number": 4, "title": "Fix"}}, "github.pull_request.ready_for_review"),
        ("pull_request", {"action": "review_requested", "repository": {"full_name": "acme/demo"}, "pull_request": {"number": 4, "title": "Fix"}, "requested_reviewer": {"login": "automatos-bot"}}, "github.pull_request.review_requested"),
        ("issue_comment", {"action": "created", "repository": {"full_name": "acme/demo"}, "issue": {"number": 4, "pull_request": {"url": "https://api.github.com/repos/acme/demo/pulls/4"}}, "comment": {"user": {"login": "alice", "type": "User"}, "body": "@automatos review"}}, "github.issue_comment.created"),
    ],
)
def test_connector_signals_accepts_expanded_pr_review_events(
    event_type: str, payload: Dict[str, Any], expected_kind: str,
) -> None:
    sig = connector_signals.map_to_signal("github", event_type, payload, delivery_id=f"d-{expected_kind}")
    assert sig["kind"] == expected_kind
    assert connector_signals.is_actionable_signal(sig) is True
