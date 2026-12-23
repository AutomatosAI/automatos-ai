"""PRD-304 Wave 1 — SaaS PLG activation & multi-workspace switching tests.

Covers:
1. ``GET /api/workspaces`` returns all active workspaces the caller owns or belongs to
   (never another person's workspaces), with ``role``, ``is_personal``, and ``current``.
2. Clerk ``ensure_user_row`` backfills ``NULL``/blank ``users.name`` on repeat sign-in
   without overwriting an already-populated display name.
3. ``services.credits.trial`` blocks disposable email domains, throttles burst signups
   from a custom domain while sparing public webmail domains, and logs a 75% pool
   utilization warning.
4. ``consumers.chatbot.turn_parts`` emits deduplicated ``deliverable_card@1`` parts
   from ``platform_generate_document`` / ``generate_document`` tool outcomes so
   Deliverable cards persist in ``Message.parts`` across page reload.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from api.workspaces import router as workspaces_router
from consumers.chatbot.turn_parts import DELIVERABLE_CARD_PART, deliverable_card_part, turn_parts
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.user_link import ensure_user_row
from core.database.database import SessionLocal, get_db
from services.credits import trial


def test_list_my_workspaces_returns_only_callers_active_workspaces():
    """``GET /api/workspaces`` lists owned + member workspaces and excludes others & deleted ones."""
    db = SessionLocal()
    ws_own = uuid4()
    ws_member = uuid4()
    ws_deleted = uuid4()
    ws_other = uuid4()
    uid = None
    other_uid = None
    clerk_uid = f"clerk_{uuid4().hex[:8]}"
    try:
        uid = db.execute(
            text(
                "INSERT INTO users (username, email, clerk_user_id, name, is_active) "
                "VALUES (:u, :e, :c, 'Alice', true) RETURNING id"
            ),
            {"u": f"prd304_{uuid4().hex[:8]}", "e": f"a_{uuid4().hex[:8]}@example.com", "c": clerk_uid},
        ).scalar()
        other_uid = db.execute(
            text(
                "INSERT INTO users (username, email, clerk_user_id, name, is_active) "
                "VALUES (:u, :e, :c, 'Bob', true) RETURNING id"
            ),
            {"u": f"prd304_{uuid4().hex[:8]}", "e": f"b_{uuid4().hex[:8]}@example.com", "c": f"clerk_{uuid4().hex[:8]}"},
        ).scalar()
        db.execute(
            text(
                "INSERT INTO workspaces (id, name, owner_id, is_personal, is_active) VALUES "
                "(CAST(:w1 AS uuid), 'Alice Personal', :uid, true, true), "
                "(CAST(:w2 AS uuid), 'Shared Team', :other, false, true), "
                "(CAST(:w3 AS uuid), 'Deleted WS', :uid, false, true), "
                "(CAST(:w4 AS uuid), 'Bob Secret', :other, true, true)"
            ),
            {"w1": str(ws_own), "w2": str(ws_member), "w3": str(ws_deleted), "w4": str(ws_other), "uid": uid, "other": other_uid},
        )
        db.execute(text("UPDATE workspaces SET deleted_at = NOW() WHERE id = CAST(:w3 AS uuid)"), {"w3": str(ws_deleted)})
        db.execute(
            text(
                "INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                "VALUES (CAST(:w2 AS uuid), :uid, 'editor', true)"
            ),
            {"w2": str(ws_member), "uid": uid},
        )
        db.commit()

        app = FastAPI()
        app.include_router(workspaces_router)
        user = UserContext(id=str(uid), email="alice@example.com", system_role="user", clerk_user_id=clerk_uid)
        ctx = RequestContext(workspace_id=ws_own, user=user, auth_type="clerk")
        app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
        app.dependency_overrides[get_db] = lambda: db

        resp = TestClient(app).get("/api/workspaces")
        assert resp.status_code == 200
        workspaces = resp.json()["workspaces"]
        by_id = {w["id"]: w for w in workspaces}
        assert set(by_id) == {str(ws_own), str(ws_member)}
        assert by_id[str(ws_own)]["role"] == "owner"
        assert by_id[str(ws_own)]["is_personal"] is True
        assert by_id[str(ws_own)]["current"] is True
        assert by_id[str(ws_member)]["role"] == "editor"
        assert by_id[str(ws_member)]["is_personal"] is False
        assert by_id[str(ws_member)]["current"] is False
        assert str(ws_other) not in by_id
        assert str(ws_deleted) not in by_id
        # Paired device tokens are bound to a single workspace and must NOT enumerate other workspaces.
        from api import workspaces as workspaces_api
        from core.auth.device import DEVICE_AUTH_TYPE

        dev_ctx = RequestContext(workspace_id=ws_own, user=user, auth_type=DEVICE_AUTH_TYPE)
        dev_res = workspaces_api.list_my_workspaces(ctx=dev_ctx, db=db)
        assert [row["id"] for row in dev_res["workspaces"]] == [str(ws_own)]
    finally:
        db.rollback()
        for ws in (ws_own, ws_member, ws_deleted, ws_other):
            db.execute(text("DELETE FROM workspace_members WHERE workspace_id = CAST(:w AS uuid)"), {"w": str(ws)})
            db.execute(text("DELETE FROM workspaces WHERE id = CAST(:w AS uuid)"), {"w": str(ws)})
        for u in (uid, other_uid):
            if u is not None:
                db.execute(text("DELETE FROM users WHERE id = :u"), {"u": u})
        db.commit()
        db.close()


def test_ensure_user_row_and_touch_last_seen_backfill_null_name():
    """``ensure_user_row`` and repeat-sign-in ``_touch_last_seen`` fill NULL ``users.name`` safely."""
    from core.auth import hybrid

    db = SessionLocal()
    cid = f"clerk_name_{uuid4().hex[:10]}"
    email = f"name_{uuid4().hex[:8]}@example.com"
    uid = None
    try:
        uid = ensure_user_row(db, cid, email=email, name=None)
        db.commit()
        assert db.execute(text("SELECT name FROM users WHERE id = :id"), {"id": uid}).scalar() is None

        # NULL name touch keeps NULL cleanly (proves CAST(:name AS TEXT) with None)
        hybrid._last_seen_touched.pop(cid, None)
        hybrid._touch_last_seen(db, cid, name=None)
        assert db.execute(text("SELECT name FROM users WHERE id = :id"), {"id": uid}).scalar() is None

        # Backfill NULL name via repeat Clerk sign-in (_touch_last_seen)
        hybrid._last_seen_touched.pop(cid, None)
        hybrid._touch_last_seen(db, cid, name="  Grace Hopper ")
        assert db.execute(text("SELECT name FROM users WHERE id = :id"), {"id": uid}).scalar() == "Grace Hopper"

        # Never overwrite an already-populated name via ensure_user_row or _touch_last_seen
        assert ensure_user_row(db, cid, email=email, name="Different Name") == uid
        db.commit()
        hybrid._last_seen_touched.pop(cid, None)
        hybrid._touch_last_seen(db, cid, name="Other Name")
        assert db.execute(text("SELECT name FROM users WHERE id = :id"), {"id": uid}).scalar() == "Grace Hopper"
    finally:
        db.rollback()
        if uid is not None:
            db.execute(text("DELETE FROM users WHERE id = :id"), {"id": uid})
            db.commit()
        db.close()


def test_trial_disposable_domain_velocity_and_pool_warning(monkeypatch, caplog):
    """Disposable domains (incl. subdomains) are blocked, placeholders ignored, and 75% logs once/day."""
    assert trial.is_disposable_email_domain("attacker@mailinator.com") is True
    assert trial.is_disposable_email_domain("attacker@mailinator.com.") is True
    assert trial.is_disposable_email_domain("attacker@x.mailinator.com") is True
    assert trial.is_disposable_email_domain("founder@acme.io") is False
    # Placeholder email domains minted when Clerk omits an email claim are never treated as custom domains.
    assert trial.email_domain("user_123@pending") is None
    assert trial.email_domain("user_123@clerk.placeholder") is None
    assert trial.decide_trial_grant(
        enabled=True, already_held=False, spent_today=0, daily_cap=2500, disposable_domain=True
    ) == trial.DISPOSABLE_DOMAIN
    assert trial.decide_trial_grant(
        enabled=True, already_held=False, spent_today=0, daily_cap=2500, velocity_limited=True
    ) == trial.VELOCITY_LIMITED

    # Public webmail domains are never domain-burst throttled
    assert trial._check_domain_velocity(None, "gmail.com") is False

    # Custom domain hitting daily burst limit is throttled
    monkeypatch.setattr(trial, "domain_trial_grants_today", lambda db, d: trial.DEFAULT_MAX_GRANTS_PER_DOMAIN_PER_DAY)
    assert trial._check_domain_velocity(None, "spam-farm.example") is True

    # 75% daily pool utilization emits warning once per UTC day per process
    monkeypatch.setattr(trial, "_pool_warned_utc_date", None)
    with caplog.at_level(logging.WARNING, logger=trial.logger.name):
        trial._maybe_warn_pool_utilization(1900, 2500)
        trial._maybe_warn_pool_utilization(2000, 2500)
    warnings = [rec for rec in caplog.records if "utilization high" in rec.message]
    assert len(warnings) == 1


def test_clerk_extract_user_info_combines_first_and_last_name_when_name_missing():
    """Fallback combines ``first_name`` + ``last_name`` when ``name`` is absent or whitespace-only."""
    from core.auth.clerk import ClerkAuth

    auth = ClerkAuth.__new__(ClerkAuth)
    for raw_name in (None, "   "):
        claims = {
            "sub": "user_parts_1",
            "email": "ada@example.com",
            "first_name": "Ada",
            "last_name": "Lovelace",
        }
        if raw_name is not None:
            claims["name"] = raw_name
        assert auth.extract_user_info(claims)["name"] == "Ada Lovelace"


def test_grant_trial_abuse_controls_opt_in_and_real_postgres_domain_velocity(monkeypatch):
    """Real-Postgres test: ``grant_trial`` respects opt-in flag, blocks disposable domains, and runs real velocity SQL."""
    from config import config
    from core.database.database import SessionLocal

    tag = uuid4().hex[:10]
    domain = f"burst-{tag}.example"
    ws_disp_off, ws_disp_on, ws_dom_1, ws_dom_2 = uuid4(), uuid4(), uuid4(), uuid4()
    created_users: list[int] = []
    created_ws = [ws_disp_off, ws_disp_on, ws_dom_1, ws_dom_2]
    db = SessionLocal()
    try:
        for wid in created_ws:
            db.execute(
                text("INSERT INTO workspaces (id, name) VALUES (CAST(:id AS uuid), :n)"),
                {"id": str(wid), "n": f"trial-ws-{tag}"},
            )
        for suffix, email in (
            ("disp-off", f"off-{tag}@x.mailinator.com"),
            ("disp-on", f"on-{tag}@x.mailinator.com"),
            ("dom-1", f"u1-{tag}@{domain}"),
            ("dom-2", f"u2-{tag}@{domain}"),
        ):
            uid = db.execute(
                text(
                    "INSERT INTO users (clerk_user_id, email, username) "
                    "VALUES (:cid, :email, :uname) RETURNING id"
                ),
                {
                    "cid": f"user_trial_{suffix}_{tag}",
                    "email": email,
                    "uname": f"trial_{suffix}_{tag}",
                },
            ).scalar()
            created_users.append(int(uid))
        db.commit()

        monkeypatch.setattr(config, "TRIAL_ENABLED", True)
        monkeypatch.setattr(config, "TRIAL_CREDITS", 100)
        monkeypatch.setattr(config, "TRIAL_GLOBAL_DAILY_CREDITS", 1_000_000)
        monkeypatch.setattr(config, "TRIAL_MAX_GRANTS_PER_DOMAIN_PER_DAY", 1)

        # Opt-in flag OFF (default): disposable domain still receives a trial grant.
        monkeypatch.setattr(config, "TRIAL_ABUSE_CONTROLS_ENABLED", False)
        assert trial.grant_trial(db, ws_disp_off, owner_id=created_users[0]) == 100
        db.commit()

        # Opt-in flag ON: disposable subdomain blocked; first custom-domain signup granted; second velocity-limited.
        monkeypatch.setattr(config, "TRIAL_ABUSE_CONTROLS_ENABLED", True)
        assert trial.grant_trial(db, ws_disp_on, owner_id=created_users[1]) is None
        assert trial.grant_trial(db, ws_dom_1, owner_id=created_users[2]) == 100
        db.commit()
        assert trial.domain_trial_grants_today(db, domain) == 1
        assert trial.grant_trial(db, ws_dom_2, owner_id=created_users[3]) is None
    finally:
        db.rollback()
        for wid in created_ws:
            db.execute(text("DELETE FROM credit_ledger WHERE workspace_id = CAST(:id AS uuid)"), {"id": str(wid)})
            db.execute(text("DELETE FROM workspaces WHERE id = CAST(:id AS uuid)"), {"id": str(wid)})
        for uid in created_users:
            db.execute(text("DELETE FROM users WHERE id = :id"), {"id": uid})
        db.commit()
        db.close()


def test_turn_parts_emits_deduplicated_deliverable_cards():
    """Both flat ``platform_generate_document`` and wrapped ``generate_document`` envelopes persist."""
    doc_result = {
        "success": True,
        "deliverable_id": "deliv_123",
        "title": "Q4 Launch Plan",
        "format": "pdf",
    }
    # Real generate_document_tool.make_document envelope: {"success": True, "results": [{...}]}
    wrapped_img_result = {
        "success": True,
        "results": [{"deliverable_id": "deliv_img_9", "filename": "hero.png", "format": "png"}],
    }
    bad_result = {"success": False, "error": "failed"}

    assert deliverable_card_part("platform_generate_document", doc_result) == {
        "type": DELIVERABLE_CARD_PART,
        "deliverable_id": "deliv_123",
        "title": "Q4 Launch Plan",
        "kind": "document",
    }
    assert deliverable_card_part("generate_document", wrapped_img_result, {"title": "Hero Banner"}) == {
        "type": DELIVERABLE_CARD_PART,
        "deliverable_id": "deliv_img_9",
        "title": "Hero Banner",
        "kind": "image",
    }
    assert deliverable_card_part("platform_generate_document", bad_result) is None
    assert deliverable_card_part(
        "platform_generate_document",
        {"success": True, "deliverable_id": "../escape", "title": "Bad"},
    ) is None

    tracker = SimpleNamespace(
        outcomes=[
            ("platform_generate_document", {}, doc_result),
            ("platform_generate_document", {}, doc_result),  # duplicate id deduplicated
            ("generate_document", {"title": "Hero Banner"}, wrapped_img_result),
        ]
    )
    parts = turn_parts(SimpleNamespace(), tracker)
    assert parts == (
        {"type": DELIVERABLE_CARD_PART, "deliverable_id": "deliv_123", "title": "Q4 Launch Plan", "kind": "document"},
        {"type": DELIVERABLE_CARD_PART, "deliverable_id": "deliv_img_9", "title": "Hero Banner", "kind": "image"},
    )
