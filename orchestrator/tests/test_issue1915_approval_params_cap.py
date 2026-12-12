"""Issue #1915: cap/elide large asked.params, asked.subject, options, answer, and outcome in approval_views
so get_approval and list_approvals never hit session_tools_rpc's 40,000-character truncation ceiling.
"""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from services.mcp_server.approval_views import (
    ELIDED_KEY,
    ELIDED_NESTED,
    ELIDED_VALUE,
    FACT_NOT_GIVEN,
    MAX_ANSWER_JSON_CHARS,
    MAX_ASKED_PARAMS_JSON_CHARS,
    MAX_OPTIONS_JSON_CHARS,
    MAX_PARAM_ITEMS,
    MAX_PARAM_KEY_JSON_CHARS,
    MAX_PARAM_STRING_JSON_CHARS,
    MAX_SUBJECT_JSON_CHARS,
    PERSON_NOT_NAMED,
    fit_list_budget,
    key_view,
)
from services.session_tools_rpc import MAX_RESULT_CHARS, render_result
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, \
    tool_text

TABLES = ("approval_grants", "tool_execution_logs", "sdk_api_keys")
SAID = "A server key, 'ci-bot', asked for this. "


def _make_grant(params, *, grant_id=42, reason="Write workspace file", tool_name="workspace_write_file", outcome=None,
                kind="approval", question_md=None, options=None, answer_text=None, answered_at=None,
                asker_key="sdk:key-1"):
    now = datetime.now(timezone.utc)
    details = {
        "params": params,
        "lane": "api_key",
        "asked_by": {"kind": "api_key", "key": asker_key, "said": SAID},
    }
    if outcome is not None:
        details["executed_result"] = outcome
    return NS(
        id=grant_id,
        tool_name=tool_name,
        kind=kind,
        status="granted" if outcome else "pending",
        requested_at=now,
        expires_at=now + timedelta(hours=1),
        granted_at=now if outcome else None,
        revoked_at=None,
        revoked_by=None,
        reason=f"{SAID}{reason}",
        question_md=question_md,
        options=options,
        answer_text=answer_text,
        answered_at=answered_at,
        details=details,
    )


def _render_get_approval(grant, scopes=("mcp:connect", "approvals:read"), *, in_a_room=False) -> tuple[str, dict]:
    caller = NS(principal="sdk:key-1", scopes=scopes)
    view = key_view(grant, caller, in_a_room=in_a_room, now=datetime.now(timezone.utc))
    rendered = render_result({"success": True, "result": {"approval": view}})
    assert rendered["isError"] is False
    text = rendered["content"][0]["text"]
    assert not text.endswith("…(truncated)")
    assert len(text) < MAX_RESULT_CHARS
    return text, json.loads(text)["approval"]


def test_normal_params_and_4000_char_question_are_unchanged():
    params = {"path": "README.md", "content": "hello world", "overwrite": True, "line_count": 3}
    grant = _make_grant(params)
    _, approval = _render_get_approval(grant)
    assert approval["asked"]["params"] == params
    assert "params_truncated" not in approval["asked"]

    # Valid server-key question up to 3,900 chars stays intact on get_approval.
    long_q = "q" * 3_900
    _, q_approval = _render_get_approval(_make_grant({}, tool_name="platform_ask_human", kind="question", question_md=long_q))
    assert q_approval["asked"]["subject"] == long_q


def test_200k_workspace_write_file_body_is_elided_and_preserves_status_yours_outcome():
    now = datetime.now(timezone.utc)
    huge_body = "line of content\n" * 12_500  # 200,000 chars
    original_params = {"path": "docs/spec.md", "content": huge_body}
    grant = _make_grant(
        original_params,
        outcome={"success": True, "executed_at": now.isoformat(), "ids": {"path": "docs/spec.md"}},
    )
    text, approval = _render_get_approval(grant)
    assert len(text) < MAX_RESULT_CHARS // 4
    assert approval["status"] == "approved"
    assert approval["yours"] is True
    assert approval["outcome"]["success"] is True
    assert approval["outcome"]["result"] == {"path": "docs/spec.md"}
    assert approval["asked"]["params"]["path"] == "docs/spec.md"
    assert "…(elided; 200000 chars)" in approval["asked"]["params"]["content"]
    assert len(json.dumps(approval["asked"]["params"]["content"])) <= MAX_PARAM_STRING_JSON_CHARS
    assert approval["asked"]["params_truncated"] is True
    # Must never mutate grant.details["params"] in place.
    assert len(original_params["content"]) == 200_000


def test_emoji_keys_nesting_wide_dicts_lists_and_question_bounds():
    now = datetime.now(timezone.utc)
    adversarial_cases = [
        {"emoji": "😀" * 10_000},
        {"a" * 500 + "1": "v1", "a" * 500 + "2": "v2"},
        {"items": ["x" * 800] * 100},
        {f"k{i}": "y" * 800 for i in range(80)},
        {"deep": {"l1": {"l2": {"l3": {"l4": {"l5": "hidden"}}}}}},
        {"huge_int": 10**2000, "nan_val": float("nan"), "inf_val": float("inf"), "ninf_val": float("-inf")},
        {"_elided": "real-user-value", **{f"extra_{i}": "z" * 400 for i in range(40)}},
    ]
    for params in adversarial_cases:
        grant = _make_grant(params, reason="R" * 50_000)
        text, approval = _render_get_approval(grant)
        assert len(text) < MAX_RESULT_CHARS // 2
        assert approval["asked"]["params_truncated"] is True
        assert len(json.dumps(approval["asked"]["subject"])) <= MAX_SUBJECT_JSON_CHARS
        assert len(json.dumps(approval["asked"]["params"], indent=2)) <= MAX_ASKED_PARAMS_JSON_CHARS
        for k in approval["asked"]["params"]:
            assert len(json.dumps(k)) <= MAX_PARAM_KEY_JSON_CHARS
        if "_elided" in params:
            assert approval["asked"]["params"]["_elided"] == "real-user-value"
        if "deep" in params:
            assert approval["asked"]["params"]["deep"]["l1"]["l2"]["l3"] == ELIDED_NESTED
        if "items" in params:
            assert approval["asked"]["params"]["items"] == ELIDED_VALUE

    wide_small = {f"k{i}": i for i in range(MAX_PARAM_ITEMS + 15)}
    _, approval_wide = _render_get_approval(_make_grant(wide_small))
    assert approval_wide["asked"]["params"][ELIDED_KEY] == "15 more parameter(s) elided"
    assert approval_wide["asked"]["params_truncated"] is True

    # Question with huge options (50k) and huge answer_text (50k) stays parseable and well under 40k.
    q_grant = _make_grant(
        {"context": "c" * 100_000},
        tool_name="platform_ask_human",
        kind="question",
        question_md="Q" * 50_000,
        options=["A" * 50_000, "B" * 50_000],
        answer_text="Z" * 50_000,
        answered_at=now,
    )
    _, q_approval = _render_get_approval(q_grant)
    assert q_approval["kind"] == "question"
    assert len(json.dumps(q_approval["options"])) <= MAX_OPTIONS_JSON_CHARS
    assert len(json.dumps(q_approval["answer"]["text"])) <= MAX_ANSWER_JSON_CHARS
    assert "…(elided; 50000 chars)" in q_approval["answer"]["text"]


def test_scalar_hazards_toctou_raising_str_bytes_collisions_and_outcome_bounds():
    class _ToctouStr:
        def __init__(self):
            self.calls = 0

        def __str__(self):
            self.calls += 1
            return "ok" if self.calls <= 2 else "Z" * 50_000

    class _BoomStr:
        def __str__(self):
            raise RuntimeError("boom")

    toctou = _ToctouStr()
    params = {"toctou": toctou, "boom": _BoomStr(), "blob": b"x" * 200_000, "1": "a", 1: "b"}
    grant = _make_grant(params)
    _, approval = _render_get_approval(grant)
    assert toctou.calls == 1
    assert approval["asked"]["params"]["toctou"] == "ok"
    assert approval["asked"]["params"]["boom"] == ELIDED_VALUE
    assert approval["asked"]["params"]["blob"] == "…(elided; 200000 bytes)"
    assert approval["asked"]["params"]["1"] == "a" and approval["asked"]["params"]["1#2"] == "b"
    assert approval["asked"]["params_truncated"] is True

    # None / non-mapping params and malformed/huge outcome fields never crash or blow past 40k.
    for bad_params in (None, ["not", "a", "dict"]):
        _, ap = _render_get_approval(_make_grant(bad_params))
        assert ap["asked"]["params"] == {} and "params_truncated" not in ap["asked"]

    bad_ids_grant = _make_grant({}, outcome={"success": True, "executed_at": "T" * 10_000, "ids": "not-a-dict"})
    _, bad_ids_ap = _render_get_approval(bad_ids_grant)
    assert bad_ids_ap["outcome"]["result"] == {}
    assert len(json.dumps(bad_ids_ap["outcome"]["ran_at"])) <= 128

    huge_ids_grant = _make_grant({}, outcome={"success": True, "executed_at": "2026-01-01", "ids": {"a": "x" * 50_000}})
    _, huge_ids_ap = _render_get_approval(huge_ids_grant)
    assert "…(elided; 50000 chars)" in huge_ids_ap["outcome"]["result"]["a"]


def test_exponential_branching_and_multi_ref_cycles_finish_fast():
    # 30x30x30 tree (27,000 leaves) would take >150ms & >50MB without a global node/char budget.
    leaf = "x" * 998
    wide_nested = {f"a{i}": {f"b{j}": [leaf] * 30 for j in range(30)} for i in range(30)}
    t0 = time.monotonic()
    _, approval = _render_get_approval(_make_grant(wide_nested))
    assert time.monotonic() - t0 < 0.5
    assert approval["asked"]["params_truncated"] is True

    cyclic: dict = {}
    for i in range(25):
        cyclic[f"ref_{i}"] = cyclic
    t1 = time.monotonic()
    _, cyc_approval = _render_get_approval(_make_grant(cyclic))
    assert time.monotonic() - t1 < 0.2
    assert cyc_approval["asked"]["params_truncated"] is True


def test_list_approvals_budget_keeps_50_dense_rows_under_40k_and_leaves_small_lists_untouched():
    now = datetime.now(timezone.utc)
    caller = NS(principal="sdk:key-1", scopes=("mcp:connect", "approvals:read"))

    small = [key_view(_make_grant({"document_id": i}, grant_id=i), caller, in_a_room=False, now=now) for i in range(3)]
    assert fit_list_budget(small) == small

    # 50 workspace_write_file approvals with 200k bodies + 4k subjects + 50k options + 50k answers + failure messages.
    dense_views = [
        key_view(
            _make_grant(
                {"path": f"docs/file_{i}.md", "content": "X" * 200_000, "summary": "S" * 1_500},
                grant_id=i + 1,
                reason="R" * 4_000,
                kind="question",
                question_md="Q" * 4_000,
                options=["O" * 50_000],
                answer_text="A" * 50_000,
                answered_at=now,
                outcome={"success": False, "executed_at": now.isoformat(), "error": "E" * 550},
            ),
            caller,
            in_a_room=False,
            now=now,
        )
        for i in range(50)
    ]
    bounded = fit_list_budget(dense_views)
    rendered = render_result({"success": True, "result": {"approvals": bounded, "count": len(bounded), "status": "all"}})
    text = rendered["content"][0]["text"]
    assert not text.endswith("…(truncated)")
    assert len(text) < MAX_RESULT_CHARS
    parsed = json.loads(text)
    assert parsed["count"] == 50
    assert all(row["asked"]["params_truncated"] is True for row in parsed["approvals"])


def test_prd299_privacy_invariants_hold_under_huge_payloads():
    # SUBJECT_NAMES_A_PERSON without read scope still replaces huge question_md cleanly.
    for action, expected in (
        ("platform_delete_end_user_memory", FACT_NOT_GIVEN),
        ("platform_remove_member", PERSON_NOT_NAMED),
    ):
        g = _make_grant({"id": 1}, tool_name=action, question_md="Secret person data " + "x" * 50_000)
        _, ap = _render_get_approval(g, scopes=("mcp:connect", "approvals:read"))
        assert ap["asked"]["subject"] == expected

    # Room card and another caller's card never expose asked/params even when params are 200k.
    other = _make_grant({"content": "SECRET_" + "x" * 200_000}, asker_key="sdk:other-key")
    for in_room in (False, True):
        text, ap = _render_get_approval(other, in_a_room=in_room)
        assert "asked" not in ap and "SECRET_" not in text


@pytest.fixture(scope="module")
def engine():
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def test_mcp_route_get_and_list_approvals_stay_parseable_for_200k_params(new_session, monkeypatch):
    from core.models.approval_grants import ApprovalGrant

    ws = make_workspace(new_session, "issue-1915-get-approval")
    try:
        key = mint_server_key(new_session, ws, ("mcp:connect", "approvals:read"))
        principal = f"sdk:{key['id']}"
        now = datetime.now(timezone.utc)
        grants = [
            ApprovalGrant(
                workspace_id=UUID(ws),
                subject_type="tool_call",
                subject_id=f"workspace_write_file:{uuid.uuid4().hex[:12]}",
                tool_name="workspace_write_file",
                status="pending",
                requested_at=now - timedelta(seconds=i),
                expires_at=now + timedelta(hours=1),
                reason=f"{SAID}Write docs/huge_{i}.md",
                details={
                    "params": {"path": f"docs/huge_{i}.md", "content": "A" * 200_000, "summary": "S" * 1_500},
                    "lane": "api_key",
                    "asked_by": {"kind": "api_key", "key": principal, "said": SAID},
                },
            )
            for i in range(25)
        ]
        s = new_session()
        s.add_all(grants)
        s.commit()
        first_id = grants[0].id
        s.close()

        client = route_client(monkeypatch)
        one_reply = call_tool(client, key["key"], "get_approval", {"approval_id": first_id})
        assert one_reply["isError"] is False, tool_text(one_reply)
        one_raw = tool_text(one_reply)
        assert not one_raw.endswith("…(truncated)") and len(one_raw) < MAX_RESULT_CHARS
        one = tool_json(one_reply)["approval"]
        assert one["id"] == first_id and one["status"] == "pending" and one["yours"] is True
        assert one["asked"]["params"]["path"] == "docs/huge_0.md" and one["asked"]["params_truncated"] is True

        list_reply = call_tool(client, key["key"], "list_approvals", {"status": "pending", "limit": 25, "mine": True})
        assert list_reply["isError"] is False, tool_text(list_reply)
        list_raw = tool_text(list_reply)
        assert not list_raw.endswith("…(truncated)") and len(list_raw) < MAX_RESULT_CHARS
        listed = tool_json(list_reply)
        assert listed["count"] == 25
    finally:
        drop_workspace(new_session, ws, TABLES)
