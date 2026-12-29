"""PRD-324 Wave 3 (US-303, US-304): deterministic Composio checks, EXP-065 mutability, Track D & guide budget."""
from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from typing import Any, Dict

import pytest

from config import config
from core import editions
from core.models.approval_grants import ApprovalGrant, GrantStatus, KIND_APPROVAL, SUBJECT_WORKFLOW_STEP
from core.models.composio import ComposioConnection, ComposioEntity
from core.models.composio_cache import ComposioActionCache, ComposioAppCache
from services.workflow_engine import answers, guide, move, start, store
from services.workflow_engine.checks import CATALOGUE, Call, CannotTell, CheckFailed, checks_here, checks_to_read
from services.workflow_engine.checks.composio_actions import (
    MAX_RESPONSE_BYTES,
    ScopeTierViolation,
    classify_action_mutability,
    resolve_composio_check,
)
from services.workflow_engine.format import BadWorkflow, kinds, parse
from services.workflow_engine.picture import draw

pytest_plugins = ("tests.helpers_prd320",)


def _seed_composio(
    world,
    *,
    app_name: str = "SHOPIFY",
    action_slug: str = "shopify_get_order",
    alias: str = "read_acct",
    scope_tier: str = "read_only",
    metadata: Dict[str, Any] | None = None,
    input_schema: Dict[str, Any] | None = None,
    connection_id: str = "conn-123",
):
    with world.sessions() as db:
        entity = db.query(ComposioEntity).filter(ComposioEntity.workspace_id == world.id).first()
        if entity is None:
            entity = ComposioEntity(workspace_id=world.id, composio_entity_id=f"ent-{world.id.hex[:8]}")
            db.add(entity)
            db.flush()
        app_row = db.query(ComposioAppCache).filter(ComposioAppCache.app_name == app_name).first()
        if app_row is None:
            app_row = ComposioAppCache(app_name=app_name, app_slug=app_name.lower(), display_name=app_name.title())
            db.add(app_row)
            db.flush()
        conn = ComposioConnection(
            entity_id=entity.id,
            app_name=app_name,
            alias=alias,
            scope_tier=scope_tier,
            inheritable=(scope_tier != "write_approved"),
            is_default=(scope_tier != "write_approved"),
            status="active",
            connection_id=connection_id,
        )
        db.add(conn)
        existing_action = db.query(ComposioActionCache).filter(
            ComposioActionCache.app_name == app_name,
            ComposioActionCache.action_name == action_slug.upper(),
        ).first()
        if existing_action is None:
            db.add(ComposioActionCache(
                app_name=app_name,
                action_name=action_slug.upper(),
                action_slug=action_slug.upper(),
                display_name=action_slug,
                parameters=input_schema or {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
                action_metadata=metadata or {},
            ))
        db.commit()


@pytest.mark.parametrize(
    "app,slug,meta,expected_changes",
    [
        # EXP-065 caught 3 mutating actions carrying readOnlyHint=true:
        ("SHOPIFY", "SHOPIFY_BULK_QUERY_OPERATION", {"readOnlyHint": True}, True),
        ("SHOPIFY", "SHOPIFY_RUN_BULK_OPERATION_QUERY", {"annotations": {"readOnlyHint": True}}, True),
        ("GITHUB", "GITHUB_DEPENDENCY_GRAPH_GENERATE_SBOM_REPORT", {"readOnlyHint": True}, True),
        # Untagged mutating / ambiguous actions fail closed:
        ("SHOPIFY", "SHOPIFY_CUSTOM_FULFILL", {}, True),
        ("SHOPIFY", "SHOPIFY_ADJUST_INVENTORY", {}, True),
        ("SHOPIFY", "SHOPIFY_GET_ORDER", {"destructiveHint": True}, True),
        ("SHOPIFY", "SHOPIFY_GET_ORDER", {"readOnlyHint": False}, True),
        ("SHOPIFY", "SHOPIFY_GET_ORDER_AND_DELETE", {}, True),
        # Clean read-only actions:
        ("SHOPIFY", "SHOPIFY_GET_ORDER", {"readOnlyHint": True}, False),
        ("GMAIL", "GMAIL_LIST_MESSAGES", {}, False),
        ("GITHUB", "GITHUB_FETCH_ISSUE", {}, False),
    ],
)
def test_exp065_fail_closed_mutability_classifier(app, slug, meta, expected_changes):
    changes, permission = classify_action_mutability(app, slug, meta)
    assert changes is expected_changes
    assert permission == ("workspace:manage" if expected_changes else None)


def test_lazy_resolution_excludes_composio_from_iter_and_len(world):
    _seed_composio(world, app_name="SHOPIFY", action_slug="SHOPIFY_GET_ORDER")
    with world.sessions() as db:
        here = checks_here(db, world.id)
        assert not any(k.startswith("composio.") for k in here)
        assert len(here) == len(CATALOGUE)
        resolved = here["composio.shopify.shopify_get_order"]
        assert resolved.changes is False
        assert "result" in resolved.gives
        assert resolved.gives["result"] == kinds.JSON

        # Disconnected app resolves to gone() under checks_to_read()
        gone_chk = checks_to_read(db, world.id)["composio.jira.jira_get_issue"]
        assert gone_chk.gone is True


def test_calls_composio_edition_gate(world, monkeypatch):
    _seed_composio(world, app_name="SHOPIFY", action_slug="SHOPIFY_GET_ORDER")
    monkeypatch.setattr(config, "AUTH_EDITION", editions.EDITION_ENTERPRISE)
    monkeypatch.setattr(config, "ENTERPRISE_CALLS_COMPOSIO", "false")
    with world.sessions() as db:
        assert resolve_composio_check(db, world.id, "composio.shopify.shopify_get_order") is None


def test_account_rejected_on_non_composio_check():
    bad = (
        "name: bad-acct\n"
        "title: Bad Account\n"
        "about: ${repo}\n"
        "facts: {repo: text, pull: number}\n"
        "starts: {by: hand}\n"
        "steps:\n"
        "  - id: pr\n"
        "    title: PR\n"
        "    check: github.pull-request\n"
        "    account: my-acct\n"
        "    with: {repo: \"${repo}\", number: \"${pull}\"}\n"
    )
    with pytest.raises(BadWorkflow, match="composio"):
        parse(bad, CATALOGUE)


def test_track_d_read_only_blocks_mutating_and_cross_app_before_call(world):
    _seed_composio(
        world, app_name="SHOPIFY", action_slug="SHOPIFY_BULK_QUERY_OPERATION",
        alias="ro-shop", scope_tier="read_only", metadata={"readOnlyHint": True},
    )
    called = []

    def _invoker(*_args, **_kwargs):
        called.append(True)
        return {"success": True, "data": {"ok": True}}

    with world.sessions() as db:
        chk = resolve_composio_check(
            db, world.id, "composio.shopify.shopify_bulk_query_operation",
            session_factory=world.sessions, client_invoker=_invoker,
        )
        assert chk is not None and chk.changes is True and chk.permission == "workspace:manage"

    # already returns None on first dispatch and raises CannotTell on crash recovery
    assert asyncio.run(chk.already(Call(world.id, uuid.uuid4(), "s1", {"order_id": "1"}, account="ro-shop", is_recovery=False))) is None
    with pytest.raises(CannotTell):
        asyncio.run(chk.already(Call(world.id, uuid.uuid4(), "s1", {"order_id": "1"}, account="ro-shop", is_recovery=True)))

    # read_only raises ScopeTierViolation BEFORE outbound call
    with pytest.raises(ScopeTierViolation):
        asyncio.run(chk.do(Call(world.id, uuid.uuid4(), "s1", {"order_id": "1"}, account="ro-shop")))
    assert called == []

    # cross-app/unknown alias raises ScopeTierViolation BEFORE outbound call
    with pytest.raises(ScopeTierViolation):
        asyncio.run(chk.do(Call(world.id, uuid.uuid4(), "s1", {"order_id": "1"}, account="wrong-app-alias")))
    assert called == []


def test_track_d_write_approved_forbids_without_approval_and_checks_grant(world):
    _seed_composio(
        world, app_name="GMAIL", action_slug="GMAIL_SEND_EMAIL",
        alias="ops-sender", scope_tier="write_approved",
        input_schema={"type": "object", "properties": {"to": {"type": "string"}, "cc": {"type": "string"}}, "required": ["to"]},
    )
    bad_yaml = (
        "name: no-app-mail\n"
        "title: Send Mail\n"
        "about: ${to}\n"
        "facts: {to: text}\n"
        "starts: {by: hand}\n"
        "steps:\n"
        "  - id: send\n"
        "    title: Send\n"
        "    check: composio.gmail.gmail_send_email\n"
        "    account: ops-sender\n"
        "    without_approval: true\n"
        "    with: {to: \"${to}\"}\n"
    )
    with pytest.raises(BadWorkflow, match="without_approval"):
        with world.sessions() as db:
            store.create(db, world.id, bad_yaml, saved_by=world.people["admin"])

    # With approval step and optional parameter ``cc`` omitted -> parses cleanly!
    good_yaml = (
        "name: ok-mail\n"
        "title: Send Mail\n"
        "about: ${to}\n"
        "facts: {to: text}\n"
        "starts: {by: hand}\n"
        "steps:\n"
        "  - id: approve\n"
        "    title: Approve\n"
        "    approval: [{from: [role:admin], requester_may_approve: true}]\n"
        "  - id: send\n"
        "    title: Send\n"
        "    after: [approve]\n"
        "    check: composio.gmail.gmail_send_email\n"
        "    account: ops-sender\n"
        "    with: {to: \"${to}\"}\n"
    )
    with world.sessions() as db:
        parsed = parse(good_yaml, checks_here(db, world.id))
        assert parsed.body["name"] == "ok-mail"

    called = []

    def _invoker(*_args, **_kwargs):
        called.append(True)
        return {"success": True, "data": {"message_id": "m-1", "api_key": "sk-secret-value-123456"}}

    with world.sessions() as db:
        chk = resolve_composio_check(
            db, world.id, "composio.gmail.gmail_send_email",
            session_factory=world.sessions, client_invoker=_invoker,
        )
    # Missing upstream rests_on ApprovalGrant -> ScopeTierViolation (even with a bogus direct grant on run_id:send)
    run_id = uuid.uuid4()
    with world.sessions() as db:
        db.add(ApprovalGrant(
            workspace_id=world.id, kind=KIND_APPROVAL, subject_type=SUBJECT_WORKFLOW_STEP,
            subject_id=f"{run_id}:send", status=GrantStatus.GRANTED.value,
            granted_at=datetime.now(timezone.utc), granted_by=f"user:{world.people['admin']}", reason="direct",
        ))
        db.commit()
    with pytest.raises(ScopeTierViolation):
        asyncio.run(chk.do(Call(world.id, run_id, "send", {"to": "a@example.com"}, account="ops-sender")))
    assert called == []

    # Implicit default fallback (account=None) excludes non-inheritable write_approved connections
    with pytest.raises(ScopeTierViolation):
        asyncio.run(chk.do(Call(world.id, run_id, "send", {"to": "a@example.com"}, account=None)))
    assert called == []

    # End-to-end real PRD-320 run: upstream approval step -> downstream composio.* write_approved check
    with world.sessions() as db:
        def_id = store.create(db, world.id, good_yaml, saved_by=world.people["admin"]).definition_id
        store.let_run(db, world.id, def_id, 1, world.people["admin2"])
        db.commit()
        run = start.start(db, world.id, def_id, {"to": "a@example.com"}, start.Starter(world.people["admin"], "admin"))
        real_run_id = run.id
        db.commit()
    with world.sessions() as db:
        move.advance(db, real_run_id)
        card = db.query(ApprovalGrant).filter(
            ApprovalGrant.workspace_id == world.id,
            ApprovalGrant.subject_id == f"{real_run_id}:approve",
        ).one()
        answers.answer(db, world.id, card.id, world.people["admin"], answers.YES, run_id=real_run_id, reason="Looks good")
        db.commit()
    with world.sessions() as db:
        moved = move.advance(db, real_run_id)
    assert len(moved.claims) == 1
    claim = moved.claims[0]
    assert claim.call.account == "ops-sender"
    ans = asyncio.run(chk.do(claim.call))
    assert len(called) == 1
    assert ans["result"]["message_id"] == "m-1"
    assert ans["result"]["api_key"] != "sk-secret-value-123456"

    # PictureCard emits account and scope_tier on composio.* check cards
    with world.sessions() as db:
        here = checks_here(db, world.id)
        pic = draw(parse(good_yaml, here).body, here)
    send_card = next(c for c in pic["cards"] if c["id"] == "send")
    assert send_card["account"] == "ops-sender"
    assert send_card["scope_tier"] == "write_approved"


def test_composio_gives_fail_closed_and_256k_cap(world):
    _seed_composio(world, app_name="SHOPIFY", action_slug="SHOPIFY_GET_ORDER", alias="ro-get", scope_tier="read_only")

    def _missing_field(*_args, **_kwargs):
        return {"success": True, "data": {"other": 1}}

    with world.sessions() as db:
        chk = resolve_composio_check(
            db, world.id, "composio.shopify.shopify_get_order",
            session_factory=world.sessions, client_invoker=_missing_field,
        )
    with pytest.raises(CheckFailed, match="missing declared gives field"):
        asyncio.run(chk.do(Call(
            world.id, uuid.uuid4(), "s1", {"order_id": "1"},
            account="ro-get", declared_gives={"order_total": kinds.NUMBER},
        )))

    def _oversized(*_args, **_kwargs):
        return {"success": True, "data": {"blob": "x" * (MAX_RESPONSE_BYTES + 1024)}}

    with world.sessions() as db:
        chk2 = resolve_composio_check(
            db, world.id, "composio.shopify.shopify_get_order",
            session_factory=world.sessions, client_invoker=_oversized,
        )
    with pytest.raises(CheckFailed, match="byte cap"):
        asyncio.run(chk2.do(Call(world.id, uuid.uuid4(), "s1", {"order_id": "1"}, account="ro-get")))


def test_guide_under_15000_chars_and_lists_connected_apps(world):
    _seed_composio(world, app_name="SHOPIFY", action_slug="SHOPIFY_GET_ORDER", alias="ro-shop", scope_tier="read_only")
    with world.sessions() as db:
        text_out = guide.guide(db, world.id)
    assert len(text_out) <= 15_000, f"guide too long: {len(text_out)} chars"
    assert "shopify" in text_out.lower()
    assert "wait_for_signal" in text_out


def test_hyphenated_slug_lookup_and_action_name_classification(world):
    with world.sessions() as db:
        entity = ComposioEntity(workspace_id=world.id, composio_entity_id=f"ent-hy-{world.id.hex[:8]}")
        db.add(entity)
        db.flush()
        if db.query(ComposioAppCache).filter(ComposioAppCache.app_name == "SHOPIFY").first() is None:
            db.add(ComposioAppCache(app_name="SHOPIFY", app_slug="shopify", display_name="Shopify"))
            db.flush()
        db.add(ComposioConnection(
            entity_id=entity.id, app_name="SHOPIFY", alias="hy-ro", scope_tier="read_only",
            inheritable=True, is_default=True, status="active", connection_id="c-hy",
        ))
        existing_hy = db.query(ComposioActionCache).filter(
            ComposioActionCache.app_name == "SHOPIFY",
            ComposioActionCache.action_name == "SHOPIFY_GET_CHECKOUT",
        ).first()
        if existing_hy is None:
            db.add(ComposioActionCache(
                app_name="SHOPIFY", action_name="SHOPIFY_GET_CHECKOUT", action_slug="shopify-get-checkout",
                display_name="Get Checkout",
                parameters={"type": "object", "properties": {"checkout_id": {"type": "string"}}, "required": ["checkout_id"]},
                action_metadata={},
            ))
        db.commit()
    with world.sessions() as db:
        chk = resolve_composio_check(db, world.id, "composio.shopify.shopify_get_checkout")
        assert chk is not None
        assert chk.changes is False
