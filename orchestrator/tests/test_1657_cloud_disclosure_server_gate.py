"""#1657: server-side enforcement of the Automatos Cloud item disclosure gate.

``GET /api/marketplace/cloud-sync/items/{kind}/{key}/disclosure`` issues a short-lived HMAC-SHA256
``review_token`` bound to the caller, workspace, item identity, and disclosure digest. All four HTTP
install routes (agent, playbook, package, plugin) verify ``X-Automatos-Cloud-Review-Token`` in
``local`` and ``enterprise`` editions and stage a ``marketplace:cloud_item_install`` row in
``audit_logs`` (never storing the token itself).
"""
from __future__ import annotations

import base64
import json
import os
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

import sqlalchemy as sa  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

import api.marketplace as marketplace_api  # noqa: E402
import api.marketplace_cloud_items as items_api  # noqa: E402
import api.workflow_recipes as recipes_api  # noqa: E402
import api.workspace_plugins as plugins_api  # noqa: E402
import core.auth.workspace_permission as permission_mod  # noqa: E402
from config import config  # noqa: E402
from core.auth.dependencies import RequestContext, UserContext  # noqa: E402
from core.auth.hybrid import get_request_context_hybrid  # noqa: E402
from core.auth.principal import LOCAL_OPERATOR_CLAIM_SOURCE  # noqa: E402
from core.database.database import get_db  # noqa: E402
from services.marketplace_bundles import disclosure as disclosure_mod  # noqa: E402
from services.marketplace_bundles import review_tokens as rt  # noqa: E402
from tests import helpers_audit_sqlite as audit  # noqa: E402

WS = uuid.uuid4()
OTHER_WS = uuid.uuid4()
PLUGIN_ID = uuid.uuid4()
OPERATOR_PK = 1
OTHER_PK = 2
SAMPLE_DISCLOSURE = {
    "kind": "agent",
    "name": "Ledger Helper",
    "version": "1.2.0",
    "syncedAt": "2026-12-01T10:00:00+00:00",
    "trust": "reviewed",
    "publisher": "Automatos",
    "unresolved": [],
    "prompt": {"source": "custom", "text": "Keep the books.", "personaName": None},
}


def _ctx(ws=WS, user_pk: int = OPERATOR_PK) -> RequestContext:
    user = UserContext(
        id=f"user-{user_pk}@local",
        email=f"user-{user_pk}@local",
        system_role="user",
        raw_claims={"source": LOCAL_OPERATOR_CLAIM_SOURCE, "user_id": user_pk},
    )
    return RequestContext(workspace_id=ws, user=user, auth_type="anonymous")


def _tamper_payload(token: str, **changes) -> str:
    payload_b64, sig_b64 = token.split(".", 1)
    pad = "=" * (-len(payload_b64) % 4)
    body = json.loads(base64.urlsafe_b64decode(payload_b64 + pad))
    body.update(changes)
    encoded = base64.urlsafe_b64encode(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).rstrip(b"=")
    return f"{encoded.decode()}.{sig_b64}"


@pytest.fixture
def secret(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "CREDENTIAL_ENCRYPTION_KEY", "automatos-ci-hmac-key-9f3c2a7b1d4e8056")
    return config.CREDENTIAL_ENCRYPTION_KEY


def test_digest_excludes_review_token_and_is_canonical():
    base = {**SAMPLE_DISCLOSURE}
    with_token = {**SAMPLE_DISCLOSURE, "review_token": "ignored.value"}
    assert rt.disclosure_digest(base) == rt.disclosure_digest(with_token)
    changed = {**SAMPLE_DISCLOSURE, "version": "1.2.1"}
    assert rt.disclosure_digest(base) != rt.disclosure_digest(changed)


def test_token_round_trip_and_failure_modes(secret):
    now = 1_700_000_000.0
    token = rt.issue_review_token(
        workspace_id=WS,
        actor_id=f"user:{OPERATOR_PK}",
        kind="agent",
        key=7,
        disclosure_payload=SAMPLE_DISCLOSURE,
        now=now,
    )
    expected_digest = rt.disclosure_digest(SAMPLE_DISCLOSURE)
    assert rt.verify_review_token(
        token, workspace_id=WS, actor_id=f"user:{OPERATOR_PK}", kind="agent", key="7",
        disclosure_payload=SAMPLE_DISCLOSURE, now=now + 10,
    ) == expected_digest

    # Tampered signature
    with pytest.raises(rt.CloudReviewRequired):
        rt.verify_review_token(
            token[:-1] + ("A" if token[-1] != "A" else "B"),
            workspace_id=WS, actor_id=f"user:{OPERATOR_PK}", kind="agent", key=7,
            disclosure_payload=SAMPLE_DISCLOSURE, now=now,
        )

    # Tampered payload
    with pytest.raises(rt.CloudReviewRequired):
        rt.verify_review_token(
            _tamper_payload(token, key=8),
            workspace_id=WS, actor_id=f"user:{OPERATOR_PK}", kind="agent", key=8,
            disclosure_payload=SAMPLE_DISCLOSURE, now=now,
        )

    # Wrong workspace / actor / kind / key
    for kwargs in (
        {"workspace_id": OTHER_WS},
        {"actor_id": f"user:{OTHER_PK}"},
        {"kind": "playbook"},
        {"key": 8},
    ):
        params = {"workspace_id": WS, "actor_id": f"user:{OPERATOR_PK}", "kind": "agent", "key": 7,
                  "disclosure_payload": SAMPLE_DISCLOSURE, "now": now, **kwargs}
        with pytest.raises(rt.CloudReviewRequired):
            rt.verify_review_token(token, **params)

    # Stale disclosure digest after Sync change
    with pytest.raises(rt.CloudReviewRequired):
        rt.verify_review_token(
            token, workspace_id=WS, actor_id=f"user:{OPERATOR_PK}", kind="agent", key=7,
            disclosure_payload={**SAMPLE_DISCLOSURE, "version": "2.0.0"}, now=now,
        )

    # Expired token and far-future iat
    with pytest.raises(rt.CloudReviewRequired):
        rt.verify_review_token(
            token, workspace_id=WS, actor_id=f"user:{OPERATOR_PK}", kind="agent", key=7,
            disclosure_payload=SAMPLE_DISCLOSURE, now=now + rt.REVIEW_TOKEN_TTL_SECONDS + 1,
        )
    with pytest.raises(rt.CloudReviewRequired):
        rt.verify_review_token(
            token, workspace_id=WS, actor_id=f"user:{OPERATOR_PK}", kind="agent", key=7,
            disclosure_payload=SAMPLE_DISCLOSURE, now=now - rt.CLOCK_SKEW_SECONDS - 10,
        )


def test_plugin_uuid_is_normalized_to_canonical_lowercase(secret):
    token = rt.issue_review_token(
        workspace_id=WS, actor_id="user:1", kind="plugin", key=str(PLUGIN_ID).upper(),
        disclosure_payload={**SAMPLE_DISCLOSURE, "kind": "plugin"}, now=1000.0,
    )
    digest = rt.verify_review_token(
        token, workspace_id=WS, actor_id="user:1", kind="plugin", key=PLUGIN_ID,
        disclosure_payload={**SAMPLE_DISCLOSURE, "kind": "plugin"}, now=1005.0,
    )
    assert digest == rt.disclosure_digest({**SAMPLE_DISCLOSURE, "kind": "plugin"})


def test_rejects_non_canonical_and_malleable_base64url_tokens(secret):
    now = 1_700_000_000.0
    token = rt.issue_review_token(
        workspace_id=WS, actor_id=f"user:{OPERATOR_PK}", kind="agent", key=7,
        disclosure_payload=SAMPLE_DISCLOSURE, now=now,
    )
    payload_b64, sig_b64 = token.split(".", 1)
    # SHA-256 is 32 bytes -> 43 base64url chars with 2 unused trailing bits; flip an unused bit.
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    idx = alphabet.index(sig_b64[-1])
    flipped_sig = sig_b64[:-1] + alphabet[idx ^ 1]
    bad_tokens = [
        f"{payload_b64}.{sig_b64}==",
        f"{payload_b64}.{sig_b64} !!",
        f"{payload_b64}.{sig_b64} ",
        f"{payload_b64}.{flipped_sig}",
    ]
    for bad in bad_tokens:
        with pytest.raises(rt.CloudReviewRequired):
            rt.verify_review_token(
                bad, workspace_id=WS, actor_id=f"user:{OPERATOR_PK}", kind="agent", key=7,
                disclosure_payload=SAMPLE_DISCLOSURE, now=now,
            )


@pytest.mark.parametrize("weak", ["", "short", "CHANGE_ME", "changeme", "change_me_please_12345",
                                  "secret", "password", "example", "placeholder-token-12345", "dev", "test",
                                  "aaaaaaaaaaaaaaaa"])
def test_fails_closed_on_missing_or_weak_signing_secret(monkeypatch, tmp_path, weak):
    for attr in ("CREDENTIAL_ENCRYPTION_KEY", "ORCHESTRATOR_API_KEY", "OIDC_CLIENT_SECRET", "CLERK_SECRET_KEY"):
        monkeypatch.setattr(config, attr, weak)
    monkeypatch.setattr(config, "CREDENTIAL_KEY_FILE", str(tmp_path / "missing.key"))
    with pytest.raises(rt.ReviewSigningKeyUnavailable):
        rt.issue_review_token(
            workspace_id=WS, actor_id="user:1", kind="agent", key=7, disclosure_payload=SAMPLE_DISCLOSURE,
        )


@pytest.fixture
def api(monkeypatch, secret):
    engine = sa.create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    with engine.begin() as conn:
        conn.execute(sa.text("CREATE TABLE users (id INTEGER PRIMARY KEY, clerk_user_id TEXT, email TEXT)"))
        audit.create_audit_logs(conn)
    session = sessionmaker(bind=engine)()
    disclosures = {
        ("agent", "7"): {**SAMPLE_DISCLOSURE, "kind": "agent"},
        ("playbook", "12"): {**SAMPLE_DISCLOSURE, "kind": "playbook", "steps": [], "agents": [], "apps": []},
        ("package", "shop-starter"): {**SAMPLE_DISCLOSURE, "kind": "package", "members": [], "connects": []},
        ("plugin", str(PLUGIN_ID)): {**SAMPLE_DISCLOSURE, "kind": "plugin", "updatesInPlace": True},
    }
    state = SimpleNamespace(db=session, ctx=_ctx(), disclosures=disclosures, mutated=[])

    def fake_disclosure(_db, kind, key):
        norm = str(rt.normalize_key(kind, key))
        if (kind, norm) not in state.disclosures:
            raise disclosure_mod.NotACloudItem("not cloud")
        return dict(state.disclosures[(kind, norm)])

    monkeypatch.setattr(rt, "disclosure", fake_disclosure)
    monkeypatch.setattr(items_api, "disclosure", fake_disclosure)
    monkeypatch.setattr(permission_mod, "resolve_workspace_role", lambda _db, _ctx: "owner")

    # Stub only post-gate install work so each route runs through its real FastAPI handler and commits.
    monkeypatch.setattr(marketplace_api, "_approved_marketplace_agent",
                        lambda _db, item_id: SimpleNamespace(id=item_id, name="Ledger Helper", install_count=0))
    monkeypatch.setattr(marketplace_api, "_installing_user_id", lambda _db, _ctx: OPERATOR_PK)
    monkeypatch.setattr(recipes_api, "_submit_recipe_user_id", lambda _db, _ctx: OPERATOR_PK)
    monkeypatch.setattr(marketplace_api, "_record_agent_install", lambda *_args: None)
    import modules.tools.discovery.cascade_installer as cascade_mod
    import modules.tools.discovery.handlers_packages as packages_mod
    import services.playbook_marketplace as playbooks_mod

    monkeypatch.setattr(cascade_mod, "clone_agent_to_workspace",
                        lambda _db, _ws, agent, _uid: (state.mutated.append(("agent", agent.id)) or SimpleNamespace(id=99), agent.name))
    monkeypatch.setattr(cascade_mod, "cascade_agent_dependencies",
                        AsyncMock(return_value=SimpleNamespace(installed_dependencies=[], warnings=[])))
    monkeypatch.setattr(cascade_mod, "install_message", lambda name, _res: f"Installed {name}")

    def fake_install_playbook(db, _ws, recipe, user_id, created_by):
        state.mutated.append(("playbook", recipe.id))
        db.commit()
        return {"message": f"Installed {recipe.name}", "warnings": []}

    monkeypatch.setattr(playbooks_mod, "approved_listing",
                        lambda _db, rid: SimpleNamespace(id=rid, name="Weekly Close"))
    monkeypatch.setattr(playbooks_mod, "install_marketplace_playbook", AsyncMock(side_effect=fake_install_playbook))

    async def fake_install_package(db, _ws, args):
        state.mutated.append(("package", args["slug"]))
        db.commit()
        return {"success": True, "slug": args["slug"]}

    monkeypatch.setattr(packages_mod, "install_package_tool", fake_install_package)
    monkeypatch.setattr(plugins_api, "_enable_plugin_find",
                        lambda _db, _ws, body: SimpleNamespace(id=body.plugin_id, name="Invoice Tools"))

    def fake_enable_record(db, _ctx, _ws, body, _plugin):
        state.mutated.append(("plugin", str(body.plugin_id)))
        db.commit()

    monkeypatch.setattr(plugins_api, "_enable_plugin_record", fake_enable_record)

    app = FastAPI()
    for router in (items_api.router, marketplace_api.router, recipes_api.router, plugins_api.router):
        app.include_router(router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: state.ctx
    app.dependency_overrides[get_db] = lambda: session
    state.client = TestClient(app)
    try:
        yield state
    finally:
        session.close()
        engine.dispose()


CLOUD_ROUTES = [
    ("agent", "7", "/api/marketplace/items/7/install", None),
    ("playbook", "12", "/api/workflow-recipes/install/12", None),
    ("package", "shop-starter", "/api/marketplace/packages/shop-starter/install", None),
    ("plugin", str(PLUGIN_ID), f"/api/workspaces/{WS}/plugins", {"plugin_id": str(PLUGIN_ID)}),
]


@pytest.mark.parametrize("kind,key,path,body", CLOUD_ROUTES)
def test_all_four_routes_reject_without_token_and_audit_with_valid_token(api, kind, key, path, body):
    # Direct POST without token -> 403, no mutation, no audit row.
    refused = api.client.post(path, json=body) if body is not None else api.client.post(path)
    assert refused.status_code == 403, refused.text
    assert refused.json()["detail"]["code"] == rt.CLOUD_DISCLOSURE_REQUIRED_CODE
    assert api.mutated == []
    assert audit.rows(api.db, rt.CLOUD_ITEM_INSTALL_ACTION) == []

    # Fetch disclosure -> signed review_token.
    disc = api.client.get(f"/api/marketplace/cloud-sync/items/{kind}/{key}/disclosure")
    assert disc.status_code == 200, disc.text
    token = disc.json()["review_token"]
    assert isinstance(token, str) and "." in token

    # POST with valid review token -> succeeds and records audit_logs row without storing the token.
    headers = {rt.REVIEW_TOKEN_HEADER: token, "User-Agent": "gate-test/1"}
    ok = api.client.post(path, json=body, headers=headers) if body is not None else api.client.post(path, headers=headers)
    assert ok.status_code in (200, 201), ok.text
    assert api.mutated == [(kind, int(key) if kind in ("agent", "playbook") else key)]
    [row] = audit.rows(api.db, rt.CLOUD_ITEM_INSTALL_ACTION)
    assert (row["user_id"], row["workspace_id"], row["resource_id"]) == (OPERATOR_PK, WS, f"{kind}:{key}")
    assert row["details"] == {
        "kind": kind,
        "key": key,
        "disclosure_digest": rt.disclosure_digest(disc.json()),
    }
    assert token not in audit.written(row)


def test_non_cloud_item_and_saas_edition_pass_without_token(api, monkeypatch):
    resp = api.client.post("/api/marketplace/items/8/install")
    assert resp.status_code == 200, resp.text
    assert api.mutated == [("agent", 8)]
    assert audit.rows(api.db, rt.CLOUD_ITEM_INSTALL_ACTION) == []

    api.mutated.clear()
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    resp = api.client.post("/api/marketplace/items/7/install")
    assert resp.status_code == 200, resp.text
    assert api.mutated == [("agent", 7)]
    assert audit.rows(api.db, rt.CLOUD_ITEM_INSTALL_ACTION) == []


def test_enterprise_edition_enforces_token_and_rejects_stale_token(api, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    disc = api.client.get("/api/marketplace/cloud-sync/items/agent/7/disclosure")
    assert disc.status_code == 200
    token = disc.json()["review_token"]

    # Sync changes item before install -> token digest is stale -> 403.
    api.disclosures[("agent", "7")] = {**api.disclosures[("agent", "7")], "version": "2.0.0"}
    refused = api.client.post("/api/marketplace/items/7/install", headers={rt.REVIEW_TOKEN_HEADER: token})
    assert refused.status_code == 403, refused.text
    assert api.mutated == []
    assert audit.rows(api.db, rt.CLOUD_ITEM_INSTALL_ACTION) == []


def test_failed_package_install_writes_no_audit_row_even_after_onboarding_commit(api, monkeypatch):
    import modules.tools.discovery.handlers_packages as packages_mod

    disc = api.client.get("/api/marketplace/cloud-sync/items/package/shop-starter/disclosure")
    assert disc.status_code == 200
    token = disc.json()["review_token"]

    async def failing_install_package(db, _ws, _args):
        # Simulate onboarding record_package_event(..., commit=True) before install fails.
        db.commit()
        return {"success": False, "error": "agent limit reached"}

    monkeypatch.setattr(packages_mod, "install_package_tool", failing_install_package)
    resp = api.client.post(
        "/api/marketplace/packages/shop-starter/install",
        headers={rt.REVIEW_TOKEN_HEADER: token},
    )
    assert resp.status_code == 200
    assert resp.json()["success"] is False
    assert audit.rows(api.db, rt.CLOUD_ITEM_INSTALL_ACTION) == []


def test_missing_signing_key_returns_503_on_disclosure_and_install(api, monkeypatch, tmp_path):
    for attr in ("CREDENTIAL_ENCRYPTION_KEY", "ORCHESTRATOR_API_KEY", "OIDC_CLIENT_SECRET", "CLERK_SECRET_KEY"):
        monkeypatch.setattr(config, attr, "")
    monkeypatch.setattr(config, "CREDENTIAL_KEY_FILE", str(tmp_path / "missing.key"))

    disc = api.client.get("/api/marketplace/cloud-sync/items/agent/7/disclosure")
    assert disc.status_code == 503
    assert disc.json()["detail"] == rt.REVIEW_UNAVAILABLE_DETAIL

    install = api.client.post("/api/marketplace/items/7/install", headers={rt.REVIEW_TOKEN_HEADER: "any.tok"})
    assert install.status_code == 503
    assert install.json()["detail"] == rt.REVIEW_UNAVAILABLE_DETAIL


def test_cors_allows_review_token_header():
    main_path = Path(__file__).resolve().parent.parent / "main.py"
    allowed = main_path.read_text(encoding="utf-8").split("allow_headers=[", 1)[1].split("]", 1)[0]
    assert rt.REVIEW_TOKEN_HEADER in allowed
