"""Issue #1643: expose ``expires_at`` on mobile token issuance, rotation, and device listing."""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from api import mobile_devices as devices_api  # noqa: E402
from config import config  # noqa: E402
from core.auth.dependencies import RequestContext, UserContext  # noqa: E402
from core.auth.device import DEVICE_AUTH_TYPE  # noqa: E402
from core.auth.hybrid import get_request_context_hybrid  # noqa: E402
from core.auth.pairing import hash_secret  # noqa: E402
from core.auth.principal import MOBILE_DEVICE_CLAIM_SOURCE  # noqa: E402
from core.database.database import get_db  # noqa: E402
from services.mobile import devices, edition_change, pairing, sign_in_codes, token_age  # noqa: E402

SETTING = "ENTERPRISE_DEVICE_TOKEN_MAX_AGE_DAYS"
NOW = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
WS_ID = uuid.uuid4()
DEVICE_ID = uuid.uuid4()
USER_PK = 42


def _row(**overrides):
    base = {
        "id": DEVICE_ID,
        "workspace_id": WS_ID,
        "user_id": USER_PK,
        "kind": "paired",
        "status": "active",
        "install_id": "phone-1643",
        "name": "Phone",
        "platform": "ios",
        "app_version": "1.0.0",
        "token_hash": None,
        "prev_token_hash": None,
        "prev_token_valid_until": None,
        "token_rotated_at": None,
        "paired_at": NOW - timedelta(days=10),
        "created_at": NOW - timedelta(days=400),
        "events": [],
    }
    row = SimpleNamespace(**{**base, **overrides})
    row.to_dict = lambda: {"id": str(row.id), "workspace_id": str(row.workspace_id), "user_id": row.user_id,
                           "status": row.status, "kind": row.kind}
    return row


class _FakeDb:
    def add(self, _row):
        return None

    def commit(self):
        return None

    def rollback(self):
        return None

    def flush(self):
        return None

    def delete(self, _obj):
        return None

    def get(self, _model, _pk):
        return SimpleNamespace(user_id=USER_PK)


def _device_ctx() -> RequestContext:
    user = UserContext(
        id="user@example.test",
        email="user@example.test",
        system_role="user",
        raw_claims={"source": MOBILE_DEVICE_CLAIM_SOURCE, "device_id": str(DEVICE_ID), "user_id": USER_PK},
    )
    return RequestContext(workspace_id=WS_ID, user=user, auth_type=DEVICE_AUTH_TYPE)


def _client(monkeypatch, edition: str, *, ctx=None) -> TestClient:
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    monkeypatch.setattr(config, SETTING, 90)
    monkeypatch.setattr(config, "LOCAL_REMOTE_ACCESS", "paired")
    monkeypatch.setattr(config, "ENTERPRISE_DEVICE_PAIRING", "true")
    monkeypatch.setattr(devices_api, "_rate_store", SimpleNamespace(check=lambda *a, **k: (True, 100, 99, 600)))
    monkeypatch.setattr(edition_change, "_status", edition_change.CONFIRMED)
    app = FastAPI()
    app.include_router(devices_api.router)
    app.dependency_overrides[get_db] = _FakeDb
    if ctx is not None:
        app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    return TestClient(app)


# --------------------------------------------------------------------------- token_age helpers


@pytest.mark.parametrize("edition", ["local", "saas"])
def test_expires_at_is_none_where_tokens_never_age_out(monkeypatch, edition):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    row = _row()
    assert token_age.expires_at(row, NOW) is None
    assert token_age.expires_at_iso(row, NOW) is None


def test_expires_at_matches_exact_expiry_boundary_in_enterprise(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, SETTING, 90)
    row = _row(paired_at=NOW - timedelta(days=10))

    exp = token_age.expires_at(row, NOW)
    assert exp == NOW + timedelta(days=80)
    assert token_age.expires_at_iso(row, NOW) == exp.isoformat()
    assert exp.tzinfo == timezone.utc
    assert token_age.is_past_max_age(row, exp - timedelta(seconds=1)) is False
    assert token_age.is_past_max_age(row, exp) is True


def test_expires_at_uses_created_at_when_paired_at_missing_and_treats_naive_as_utc(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, SETTING, 30)
    created = (NOW - timedelta(days=5)).replace(tzinfo=None)
    row = _row(paired_at=None, created_at=created)

    exp = token_age.expires_at(row, NOW)
    assert exp == NOW + timedelta(days=25)
    assert exp.tzinfo == timezone.utc
    assert token_age.is_past_max_age(row, exp - timedelta(seconds=1)) is False
    assert token_age.is_past_max_age(row, exp) is True


def test_expires_at_agrees_with_fail_closed_future_start_without_duplicate_warning(monkeypatch, caplog):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, SETTING, 90)
    token_age._warn_future_start.cache_clear()
    row = _row(id=uuid.uuid4(), paired_at=NOW + token_age.CLOCK_SKEW + timedelta(seconds=1))

    with caplog.at_level("WARNING", logger=token_age.__name__):
        exp = token_age.expires_at(row, NOW)
        assert not [r for r in caplog.records if r.name == token_age.__name__]
        assert token_age.is_past_max_age(row, NOW) is True
    assert exp == NOW
    assert len([r for r in caplog.records if r.name == token_age.__name__]) == 1


def test_expires_at_handles_slightly_skewed_paired_at_within_clock_skew(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, SETTING, 90)
    row = _row(paired_at=NOW + token_age.CLOCK_SKEW)

    exp = token_age.expires_at(row, NOW)
    assert exp == NOW + token_age.CLOCK_SKEW + timedelta(days=90)
    assert token_age.expires_at(row, NOW + timedelta(seconds=30)) == exp
    assert exp > NOW
    assert token_age.is_past_max_age(row, NOW) is False
    assert token_age.is_past_max_age(row, exp - timedelta(seconds=1)) is False
    assert token_age.is_past_max_age(row, exp) is True


def test_expires_at_normalizes_non_utc_aware_paired_at_to_utc(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, SETTING, 30)
    plus_two = timezone(timedelta(hours=2))
    paired = (NOW - timedelta(days=5)).astimezone(plus_two)
    row = _row(paired_at=paired)

    exp = token_age.expires_at(row, NOW)
    assert exp == NOW + timedelta(days=25)
    assert exp.tzinfo == timezone.utc
    assert token_age.expires_at_iso(row, NOW).endswith("+00:00")


# --------------------------------------------------------------------------- service layer


@pytest.mark.parametrize("edition, has_expiry", [("local", False), ("enterprise", True)])
def test_enrol_sets_expires_at_only_when_tokens_age_out(monkeypatch, edition, has_expiry):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    monkeypatch.setattr(config, SETTING, 30)
    monkeypatch.setattr(pairing, "_same_phone", lambda db, pending, install_id: None)
    pending = _row(paired_at=None, status="pending")
    enrolment = pairing.Enrolment(kind="paired", install_id="phone-1643", name="Phone", platform="ios",
                                  app_version="1.0.0")

    paired = pairing.enrol(_FakeDb(), pending, enrolment, NOW)
    if has_expiry:
        assert paired.expires_at == NOW + timedelta(days=30)
    else:
        assert paired.expires_at is None


@pytest.mark.parametrize("edition, has_expiry", [("local", False), ("enterprise", True)])
def test_rotate_token_preserves_original_expires_at(monkeypatch, edition, has_expiry):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    monkeypatch.setattr(config, SETTING, 90)
    original_paired_at = NOW - timedelta(days=40)
    presented = "amd_current_token"
    device = _row(paired_at=original_paired_at, token_hash=hash_secret(presented))
    monkeypatch.setattr(devices, "_owned", lambda db, caller, did: device)
    monkeypatch.setattr(devices, "_now", lambda: NOW)

    caller = devices.DeviceCaller(workspace_id=WS_ID, user_pk=USER_PK, device_id=DEVICE_ID)
    rotated = devices.rotate_token(_FakeDb(), caller, DEVICE_ID, presented)

    if has_expiry:
        assert rotated.expires_at == original_paired_at + timedelta(days=90)
        assert rotated.expires_at != NOW + timedelta(days=90)
    else:
        assert rotated.expires_at is None


@pytest.mark.parametrize("edition", ["local", "saas"])
def test_view_omits_expires_at_on_local_and_saas(monkeypatch, edition):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    shown = devices._view(_row(status="active"), {}, NOW)
    assert "expires_at" not in shown


def test_view_includes_expires_at_for_active_and_omits_for_revoked_in_enterprise(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, SETTING, 90)
    active = _row(status="active", paired_at=NOW - timedelta(days=10))
    expired = _row(status="active", paired_at=NOW - timedelta(days=91))
    revoked = _row(status="revoked", paired_at=NOW - timedelta(days=10))
    clerk = _row(kind="clerk", status="active", paired_at=NOW - timedelta(days=10))

    assert devices._view(active, {}, NOW)["expires_at"] == (NOW + timedelta(days=80)).isoformat()
    expired_view = devices._view(expired, {}, NOW)
    assert expired_view["status"] == token_age.EXPIRED_STATUS
    assert expired_view["expires_at"] == (NOW - timedelta(days=1)).isoformat()
    assert "expires_at" not in devices._view(revoked, {}, NOW)
    assert "expires_at" not in devices._view(clerk, {}, NOW)


# --------------------------------------------------------------------------- API responses


@pytest.mark.parametrize("edition, expected_exp", [("local", None), ("enterprise", NOW + timedelta(days=90))])
def test_pair_route_includes_expires_at_only_when_set(monkeypatch, edition, expected_exp):
    paired = pairing.PairedDevice(
        device_id=DEVICE_ID,
        workspace_id=WS_ID,
        token="amd_new",
        rotate_after=NOW + timedelta(days=30),
        expires_at=expected_exp,
    )
    monkeypatch.setattr(pairing, "pair_device", lambda *a, **k: paired)

    body = _client(monkeypatch, edition).post(
        "/api/v1/mobile/pair",
        json={"code": "ABCD-EFGH", "platform": "ios", "install_id": "phone-1643"},
    ).json()

    if expected_exp is None:
        assert "expires_at" not in body
    else:
        assert body["expires_at"] == expected_exp.isoformat()


def test_sign_in_exchange_route_includes_expires_at_in_enterprise(monkeypatch):
    expected_exp = NOW + timedelta(days=90)
    exchanged = sign_in_codes.Exchanged(
        device=pairing.PairedDevice(
            device_id=DEVICE_ID,
            workspace_id=WS_ID,
            token="amd_oidc",
            rotate_after=NOW + timedelta(days=30),
            expires_at=expected_exp,
        ),
        user_pk=USER_PK,
        platform="ios",
        re_enrolment={},
    )
    monkeypatch.setattr(sign_in_codes, "exchange_code", lambda *a, **k: exchanged)

    body = _client(monkeypatch, "enterprise").post(
        "/api/v1/mobile/sign-in/exchange",
        json={"code": "c" * 43, "code_verifier": "v" * 43},
    ).json()

    assert body["expires_at"] == expected_exp.isoformat()


@pytest.mark.parametrize("edition, expected_exp", [("local", None), ("enterprise", NOW + timedelta(days=50))])
def test_rotate_route_includes_expires_at_only_when_set(monkeypatch, edition, expected_exp):
    rotated = devices.RotatedToken(
        device_id=DEVICE_ID,
        token="amd_rotated",
        rotate_after=NOW + timedelta(days=30),
        previous_valid_until=NOW + timedelta(minutes=10),
        expires_at=expected_exp,
    )
    monkeypatch.setattr(devices, "rotate_token", lambda *a, **k: rotated)

    body = _client(monkeypatch, edition, ctx=_device_ctx()).post(
        f"/api/v1/mobile/devices/{DEVICE_ID}/rotate",
        headers={"authorization": "Bearer amd_old"},
    ).json()

    if expected_exp is None:
        assert "expires_at" not in body
    else:
        assert body["expires_at"] == expected_exp.isoformat()


@pytest.mark.parametrize("edition, has_expiry", [("local", False), ("saas", False), ("enterprise", True)])
def test_list_devices_route_includes_expires_at_only_in_enterprise(monkeypatch, edition, has_expiry):
    monkeypatch.setattr(devices, "_now", lambda: NOW)
    monkeypatch.setattr(devices, "_owner_labels", lambda db, caller, rows: {})
    monkeypatch.setattr(devices_api, "may_see_own_workspace_health", lambda db, ctx: False)
    rows = [_row(status="active", paired_at=NOW - timedelta(days=10)), _row(status="revoked")]

    class _ListDb(_FakeDb):
        def query(self, _model):
            q = SimpleNamespace()
            q.filter = lambda *a, **k: q
            q.order_by = lambda *a, **k: q
            q.all = lambda: rows
            return q

    client = _client(monkeypatch, edition, ctx=_device_ctx())
    client.app.dependency_overrides[get_db] = _ListDb
    body = client.get("/api/v1/mobile/devices").json()

    active_view, revoked_view = body["devices"]
    assert "expires_at" not in revoked_view
    if has_expiry:
        assert active_view["expires_at"] == (NOW + timedelta(days=80)).isoformat()
    else:
        assert "expires_at" not in active_view
