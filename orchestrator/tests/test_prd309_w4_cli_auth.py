"""PRD-309 Wave 4 (D9): Backend brokered PKCE CLI auth unit & route contract tests."""
from __future__ import annotations

import json
import secrets
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

import pytest
from fastapi import HTTPException

from api import auth_cli
from core import editions
from core.auth import cli_sign_in
from core.auth.cli_sign_in import (
    CliCodeStoreUnavailable,
    CliSignInError,
    PendingCliCode,
    cli_auth_config,
    compute_s256_challenge,
    consume_cli_code,
    issue_cli_code,
    validate_cli_redirect_uri,
    validate_code_challenge,
    validate_state,
    verify_pkce_s256,
)
from core.auth.principal import AUTH_SESSION_CLAIM_SOURCE
from core.auth.session_lane import SESSION_AUTH_TYPE


def test_strict_loopback_redirect_uri_and_pkce_validation():
    assert validate_cli_redirect_uri("http://127.0.0.1:43210/callback") == "http://127.0.0.1:43210/callback"
    for bad in (
        "http://localhost:43210/callback",
        "http://[::1]:43210/callback",
        "https://127.0.0.1:43210/callback",
        "http://127.0.0.1:80/callback",
        "http://127.0.0.1:43210/other",
        "http://127.0.0.1:43210/callback?x=1",
        "http://user@127.0.0.1:43210/callback",
        "https://evil.example.com/callback",
        "http://127.0.0.1:43210/callback\r\nX-Injected: 1",
        " http://127.0.0.1:43210/callback",
    ):
        with pytest.raises(CliSignInError):
            validate_cli_redirect_uri(bad)

    verifier = secrets.token_urlsafe(64)
    challenge = compute_s256_challenge(verifier)
    assert validate_code_challenge(challenge, "S256") == challenge
    assert verify_pkce_s256(verifier, challenge) is True
    assert verify_pkce_s256(verifier + "x", challenge) is False
    with pytest.raises(CliSignInError):
        validate_code_challenge(challenge, "plain")
    with pytest.raises(CliSignInError):
        validate_state("too-short")


def test_edition_aware_cli_auth_config(monkeypatch):
    monkeypatch.setattr(editions, "current", lambda: SimpleNamespace(issues_sessions=True, anonymous_operator=False))
    monkeypatch.setattr(cli_sign_in.config, "AUTH_EDITION", "enterprise")
    ent = cli_auth_config()
    assert ent["mode"] == "oidc_broker" and ent["supported"] is True

    monkeypatch.setattr(editions, "current", lambda: SimpleNamespace(issues_sessions=False, anonymous_operator=True))
    monkeypatch.setattr(cli_sign_in.config, "AUTH_EDITION", "local")
    monkeypatch.setattr(cli_sign_in.config, "LOCAL_REMOTE_ACCESS", "off")
    assert cli_auth_config()["mode"] == "local_operator"

    monkeypatch.setattr(cli_sign_in.config, "LOCAL_REMOTE_ACCESS", "paired")
    assert cli_auth_config()["mode"] == "local_paired"

    monkeypatch.setattr(editions, "current", lambda: SimpleNamespace(issues_sessions=False, anonymous_operator=False))
    monkeypatch.setattr(cli_sign_in.config, "AUTH_EDITION", "saas")
    saas = cli_auth_config()
    assert saas["mode"] == "unsupported_edition" and saas["supported"] is False


def test_single_use_code_store_and_multi_person_fail_closed(monkeypatch):
    monkeypatch.setattr(cli_sign_in, "_get_redis_conn", lambda: None)
    monkeypatch.setattr(editions, "current", lambda: SimpleNamespace(multi_person=False))
    payload = PendingCliCode(
        user_id=7,
        workspace_id="11111111-1111-1111-1111-111111111111",
        code_challenge=compute_s256_challenge(secrets.token_urlsafe(64)),
        redirect_uri="http://127.0.0.1:51234/callback",
        auth_time_iso=datetime.now(timezone.utc).isoformat(),
        sid="idp-sid-1",
        authorizing_session_id=str(uuid4()),
    )
    code = issue_cli_code(payload, ttl_seconds=60)
    first = consume_cli_code(code)
    assert first == payload
    assert consume_cli_code(code) is None  # single-use

    # Multi-person production fails closed if Redis is unreachable
    monkeypatch.setattr(editions, "current", lambda: SimpleNamespace(multi_person=True))
    with pytest.raises(CliCodeStoreUnavailable):
        issue_cli_code(payload)


def test_authorize_exchange_real_float_auth_time_revocation_and_whoami(monkeypatch):
    monkeypatch.setattr(editions, "current", lambda: SimpleNamespace(issues_sessions=True, multi_person=False))
    monkeypatch.setattr(cli_sign_in, "_get_redis_conn", lambda: None)

    verifier = secrets.token_urlsafe(64)
    challenge = compute_s256_challenge(verifier)
    state = secrets.token_urlsafe(24)
    redirect_uri = "http://127.0.0.1:54321/callback"
    now = datetime.now(timezone.utc).replace(microsecond=0)
    now_ts = now.timestamp()
    auth_sess_id = uuid4()

    fake_req = SimpleNamespace(cookies={}, headers={}, client=SimpleNamespace(host="127.0.0.1"))
    # Real Enterprise session_lane shape: raw_claims carries float auth_time, source="auth_session", user_id int, session_id str
    fake_ctx = SimpleNamespace(
        auth_type=SESSION_AUTH_TYPE,
        workspace_id="11111111-1111-1111-1111-111111111111",
        user=SimpleNamespace(
            id="dave@acme.example",
            email="dave@acme.example",
            workspace_role="owner",
            system_role="admin",
            raw_claims={
                "source": AUTH_SESSION_CLAIM_SOURCE,
                "user_id": 42,
                "session_id": str(auth_sess_id),
                "auth_time": now_ts,
            },
        ),
    )

    session_live = {"live": True}

    class _FakeDb:
        def query(self, *cols):
            col_names = [getattr(c, "key", str(c)) for c in cols]
            if col_names == ["idp_session_id"]:
                return SimpleNamespace(filter=lambda *_f: SimpleNamespace(first=lambda: ("idp-sid-9",)))
            if col_names == ["revoked_at", "idle_expires_at", "absolute_expires_at"]:
                exp = now + timedelta(hours=1)
                val = (None, exp, exp) if session_live["live"] else (now, exp, exp)
                return SimpleNamespace(filter=lambda *_f: SimpleNamespace(first=lambda: val))
            return SimpleNamespace(filter=lambda *_f: SimpleNamespace(first=lambda: ("dave@acme.example",)))

        def rollback(self):
            pass

    # 1. Missing auth_time fails closed (never fabricates datetime.now())
    no_auth_ctx = SimpleNamespace(
        auth_type=SESSION_AUTH_TYPE,
        workspace_id="11111111-1111-1111-1111-111111111111",
        user=SimpleNamespace(
            id="dave@acme.example",
            email="dave@acme.example",
            raw_claims={"source": AUTH_SESSION_CLAIM_SOURCE, "user_id": 42},
        ),
    )
    with pytest.raises(HTTPException) as missing_at:
        auth_cli.authorize_cli_sign_in(
            auth_cli.CliAuthorizeBody(
                code_challenge=challenge, code_challenge_method="S256", redirect_uri=redirect_uri, state=state
            ),
            fake_req,
            ctx=no_auth_ctx,
            db=_FakeDb(),
        )
    assert missing_at.value.status_code == 403
    assert missing_at.value.headers.get("Cache-Control") == "no-store"

    # 2. Real float auth_time succeeds without AttributeError
    auth_resp = auth_cli.authorize_cli_sign_in(
        auth_cli.CliAuthorizeBody(
            code_challenge=challenge, code_challenge_method="S256", redirect_uri=redirect_uri, state=state
        ),
        fake_req,
        ctx=fake_ctx,
        db=_FakeDb(),
    )
    assert auth_resp.status_code == 200
    body = json.loads(auth_resp.body)
    qs = parse_qs(urlparse(body["redirect_url"]).query)
    assert qs["state"][0] == state
    code = qs["code"][0]

    # 3. Wrong verifier refuses with 401 + no-store and spends the code
    code2 = issue_cli_code(
        PendingCliCode(42, "11111111-1111-1111-1111-111111111111", challenge, redirect_uri, now.isoformat(), "idp-sid-9", str(auth_sess_id))
    )
    with pytest.raises(HTTPException) as bad_exc:
        auth_cli.exchange_cli_code(
            auth_cli.CliExchangeBody(code=code2, code_verifier="wrong" * 12, redirect_uri=redirect_uri),
            fake_req,
            db=_FakeDb(),
        )
    assert bad_exc.value.status_code == 401
    assert bad_exc.value.headers.get("Cache-Control") == "no-store"
    assert consume_cli_code(code2) is None

    # 4. Revoked authorizing browser session before exchange refuses with 401
    code_revoked = issue_cli_code(
        PendingCliCode(42, "11111111-1111-1111-1111-111111111111", challenge, redirect_uri, now.isoformat(), "idp-sid-9", str(auth_sess_id))
    )
    session_live["live"] = False
    with pytest.raises(HTTPException) as rev_exc:
        auth_cli.exchange_cli_code(
            auth_cli.CliExchangeBody(code=code_revoked, code_verifier=verifier, redirect_uri=redirect_uri),
            fake_req,
            db=_FakeDb(),
        )
    assert rev_exc.value.status_code == 401
    session_live["live"] = True

    # 4b. Missing authorizing_session_id fails closed (401 on exchange; 403 on authorize)
    code_no_sess = issue_cli_code(
        PendingCliCode(42, "11111111-1111-1111-1111-111111111111", challenge, redirect_uri, now.isoformat(), "idp-sid-9", None)
    )
    with pytest.raises(HTTPException) as no_sess_exc:
        auth_cli.exchange_cli_code(
            auth_cli.CliExchangeBody(code=code_no_sess, code_verifier=verifier, redirect_uri=redirect_uri),
            fake_req,
            db=_FakeDb(),
        )
    assert no_sess_exc.value.status_code == 401

    no_sid_ctx = SimpleNamespace(
        auth_type=SESSION_AUTH_TYPE,
        workspace_id="11111111-1111-1111-1111-111111111111",
        user=SimpleNamespace(
            id="dave@acme.example",
            email="dave@acme.example",
            raw_claims={"source": AUTH_SESSION_CLAIM_SOURCE, "user_id": 42, "auth_time": now_ts},
        ),
    )
    with pytest.raises(HTTPException) as no_sid_auth:
        auth_cli.authorize_cli_sign_in(
            auth_cli.CliAuthorizeBody(
                code_challenge=challenge, code_challenge_method="S256", redirect_uri=redirect_uri, state=state
            ),
            fake_req,
            ctx=no_sid_ctx,
            db=_FakeDb(),
        )
    assert no_sid_auth.value.status_code == 403

    # 5. Valid exchange issues ams_ session preserving real float-derived auth_time
    issued_calls = []

    def _fake_issue_session(_db, **kw):
        issued_calls.append(kw)
        return SimpleNamespace(
            session_id="aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
            token="ams_fake_session_token_value",
            idle_expires_at=now,
            absolute_expires_at=now,
        )

    monkeypatch.setattr(auth_cli.sessions, "issue_session", _fake_issue_session)
    ex_resp = auth_cli.exchange_cli_code(
        auth_cli.CliExchangeBody(code=code, code_verifier=verifier, redirect_uri=redirect_uri),
        fake_req,
        db=_FakeDb(),
    )
    assert ex_resp.status_code == 200
    assert json.loads(ex_resp.body)["session_token"] == "ams_fake_session_token_value"
    assert issued_calls[0]["auth_time"] == now

    # 6. Replay fails with 401
    with pytest.raises(HTTPException) as replay_exc:
        auth_cli.exchange_cli_code(
            auth_cli.CliExchangeBody(code=code, code_verifier=verifier, redirect_uri=redirect_uri),
            fake_req,
            db=_FakeDb(),
        )
    assert replay_exc.value.status_code == 401

    # 7. whoami returns real role + float-derived ISO auth_time, and _require_human_caller blocks api_key/sdk_key
    who_resp = auth_cli.get_cli_whoami(ctx=fake_ctx)
    assert who_resp.status_code == 200
    who_body = json.loads(who_resp.body)
    assert who_body["role"] == "admin"
    assert who_body["auth_time"] == now.isoformat()
    for bad_auth in ("sdk_key", "api_key"):
        with pytest.raises(HTTPException) as key_exc:
            auth_cli._require_human_caller(ctx=SimpleNamespace(auth_type=bad_auth))
        assert key_exc.value.status_code == 403
