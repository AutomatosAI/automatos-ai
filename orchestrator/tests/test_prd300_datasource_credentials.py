"""PRD-308 / PRD-309: what a telemetry datasource's bound credential tells its reader, and when it may be used.

* A credential that cannot be read answers one fixed sentence; the source's own words go to the server log only,
  for a stored secret and for one in an outside vault alike.
* Changing a datasource's address to another server (scheme, host or port) asks for its credential again, stored
  inline or bound; a new path on the same server, a new credential or clearing it goes through. Sending the bound
  credential's id again is not a new credential, and neither is clearing the secret while sending it.
* A credential bound by id is sent only to the servers written for it (``telemetry_credential_servers``): binding it,
  on create or update, to another server is refused, also once no datasource uses it any more; a run whose server is
  not one of them is refused too, as is one when none is written. A credential with no server written that is in
  use refuses every other server; one nobody uses takes its first. A bind writes only the server it checked, and
  holds the datasource's row, then the credential's, while it checks and writes.
* Only a credential made for telemetry may be bound, or one pinned to a host (``allowed_host``), which is then sent
  to that host alone.

No network or vault: the snapshot is built here and the vault is replaced; the datasources are rows of an in-memory
SQLite database (``test_prd309_w2_tools_datasources``' tables).
"""
from __future__ import annotations

import asyncio
import logging
import uuid

import pytest

from core.credentials.encryption import get_encryption_service
from core.credentials.external_sources import SOURCE_AWS_SM, SOURCE_INTERNAL
from sqlalchemy.orm import Query

from core.models.credentials import Credential, CredentialType
from core.models.dashboards import TelemetryCredentialServer, TelemetryDatasource
from services.dashboards.telemetry import credential_binding, credential_origin, datasources
from services.dashboards.telemetry.datasources import (
    NewDatasource, create_datasource, load_datasource_target, update_datasource,
)
from services.module_host.module_pages import UNFIT, PageProblem
from tests.test_prd309_w2_tools_datasources import WS_A, _caller, _make_sqlite_db, _patch_common

WS = uuid.UUID("33333333-3333-3333-3333-333333333333")
BEARER_SCHEMA = [{"name": "token", "type": "password", "required": True}]
THE_VAULTS_WORDS = "vault said: role arn:aws:iam::123456789012:role/reader is not allowed"


def _snapshot(source_kind: str, encrypted_data=None) -> credential_binding.BoundCredentialSnapshot:
    return credential_binding.BoundCredentialSnapshot(
        credential_id=41, workspace_id=WS, source_kind=source_kind, encrypted_data=encrypted_data,
        external_source_config={"secret_arn": "arn:aws:secretsmanager:eu-north-1:123456789012:secret:x-Ab12Cd"},
        schema_definition=BEARER_SCHEMA, updated_at=None)


@pytest.fixture
def no_audit(monkeypatch):
    from core.credentials.resolver import get_credential_resolver

    resolver = get_credential_resolver()
    resolver._id_cache.clear()
    monkeypatch.setattr(resolver, "_record_external_audit", lambda *_a, **_k: None)
    return resolver


def _vault_refuses(**_kwargs):
    raise RuntimeError(THE_VAULTS_WORDS)


async def _vault_refuses_async(**_kwargs):
    raise RuntimeError(THE_VAULTS_WORDS)


def test_a_vault_that_refuses_gives_the_reader_one_sentence_and_the_log_its_words(monkeypatch, no_audit, caplog):
    monkeypatch.setattr(credential_binding, "resolve_external_sync", _vault_refuses)
    caplog.set_level(logging.WARNING, logger=credential_binding.__name__)

    with pytest.raises(PageProblem) as refused:
        credential_binding.resolve_snapshot_sync(_snapshot(SOURCE_AWS_SM), "bearer")

    assert refused.value.message == credential_binding.NOT_RESOLVED
    assert THE_VAULTS_WORDS not in refused.value.message
    assert any(THE_VAULTS_WORDS in (record.exc_text or "") for record in caplog.records)


def test_the_async_read_says_the_same_sentence(monkeypatch, no_audit):
    monkeypatch.setattr(credential_binding, "resolve_external_async", _vault_refuses_async)

    with pytest.raises(PageProblem) as refused:
        asyncio.run(credential_binding.resolve_snapshot_async(_snapshot(SOURCE_AWS_SM), "bearer"))

    assert refused.value.message == credential_binding.NOT_RESOLVED


def test_a_stored_secret_that_cannot_be_opened_says_the_same_sentence(no_audit):
    broken = _snapshot(SOURCE_INTERNAL, encrypted_data="not-something-this-install-encrypted")

    with pytest.raises(PageProblem) as refused:
        credential_binding.resolve_snapshot_sync(broken, "bearer")
    assert refused.value.message == credential_binding.NOT_RESOLVED

    with pytest.raises(PageProblem) as refused_async:
        asyncio.run(credential_binding.resolve_snapshot_async(broken, "bearer"))
    assert refused_async.value.message == credential_binding.NOT_RESOLVED


def test_a_good_secret_still_reads(no_audit):
    good = _snapshot(SOURCE_INTERNAL, encrypted_data=get_encryption_service().encrypt_dict({"token": "tok-1"}))
    assert credential_binding.resolve_snapshot_sync(good, "bearer") == "tok-1"


# ── a new address, and which credentials may be bound ───────────────────────

PINNED_TYPE = 4
ANOTHER_TYPE = 5
PINNABLE_SCHEMA = [{"name": "token", "type": "password", "required": True},
                   {"name": "allowed_host", "type": "string", "required": False}]


@pytest.fixture
def db(monkeypatch):
    _patch_common(monkeypatch)
    monkeypatch.setattr(datasources.config, "DASHBOARD_TELEMETRY_ENABLED", True)
    session = _make_sqlite_db()
    session.add_all([
        CredentialType(id=PINNED_TYPE, name="pinned_api_token", display_name="Pinned", category="api",
                       schema_definition=PINNABLE_SCHEMA),
        CredentialType(id=ANOTHER_TYPE, name="some_app_api_key", display_name="App key", category="api",
                       schema_definition=[{"name": "api_key", "type": "password", "required": True}]),
    ])
    session.commit()
    yield session
    session.close()


def _credential(db, credential_id: int, type_id: int, fields: dict) -> int:
    db.add(Credential(id=credential_id, name=f"Credential {credential_id}", credential_type_id=type_id,
                      workspace_id=WS_A, source_kind=SOURCE_INTERNAL,
                      encrypted_data=get_encryption_service().encrypt_dict(fields), is_active=True))
    db.commit()
    return credential_id


def _datasource(db, at: str = "https://prom.example.com", **auth) -> dict:
    return create_datasource(db, _caller(WS_A), NewDatasource(
        name=f"Prom {uuid.uuid4().hex[:6]}", engine="prometheus", base_url=at,
        tenant_label="namespace", tenant_values=["prod"], auth_mode="bearer", **auth))


def _row(db, made: dict):
    db.expire_all()
    return datasources.load_datasource_snapshot(db, WS_A, made["id"])


@pytest.mark.parametrize("new_address", [
    "https://elsewhere.example.net", "https://prom.example.com:8443", "https://prom.example.com.elsewhere.net",
])
def test_a_new_server_keeps_no_inline_credential(db, new_address):
    made = _datasource(db, credential="tok-inline")

    with pytest.raises(PageProblem) as refused:
        update_datasource(db, _caller(WS_A), made["id"], {"base_url": new_address})

    assert (refused.value.status, refused.value.message) == (UNFIT, credential_binding.NEW_ADDRESS_NEEDS_CREDENTIAL)
    assert _row(db, made).base_url == "https://prom.example.com"


def test_a_new_server_keeps_no_bound_credential_even_when_only_the_id_is_cleared(db):
    made = _datasource(db, credential_id=_credential(db, 51, 1, {"token": "tok-bound"}))

    for patch in ({"base_url": "https://elsewhere.example.net"},
                  {"base_url": "https://elsewhere.example.net", "credential_id": None, "credential": ""}):
        with pytest.raises(PageProblem) as refused:
            update_datasource(db, _caller(WS_A), made["id"], patch)
        assert refused.value.message == credential_binding.NEW_ADDRESS_NEEDS_CREDENTIAL


def test_a_new_path_on_the_same_server_keeps_the_credential(db):
    made = _datasource(db, credential="tok-inline")

    for same_server in ("https://prom.example.com/prometheus", "https://prom.example.com:443"):
        updated = update_datasource(db, _caller(WS_A), made["id"], {"base_url": same_server})
        assert updated["has_credential"] is True


def test_a_new_server_with_a_new_credential_or_none_goes_through(db):
    made = _datasource(db, credential="tok-inline")

    moved = update_datasource(db, _caller(WS_A), made["id"],
                              {"base_url": "https://elsewhere.example.net", "credential": "tok-new"})
    assert (moved["base_url"], moved["has_credential"]) == ("https://elsewhere.example.net", True)

    bound = update_datasource(db, _caller(WS_A), made["id"],
                              {"base_url": "https://third.example.net", "credential_id": _credential(db, 52, 1, {"token": "t"})})
    assert bound["credential_id"] == 52

    cleared = update_datasource(db, _caller(WS_A), made["id"],
                                {"base_url": "https://fourth.example.net", "credential": None, "auth_mode": "none"})
    assert cleared["has_credential"] is False


def test_a_credential_not_made_for_telemetry_and_not_pinned_is_not_bound(db):
    other = _credential(db, 53, ANOTHER_TYPE, {"api_key": "app-key"})

    with pytest.raises(PageProblem) as refused:
        _datasource(db, credential_id=other)

    assert refused.value.message == credential_binding.NOT_FOR_TELEMETRY.format(type_name="some_app_api_key")


def test_a_pinned_credential_is_sent_only_to_its_own_host(db):
    here = _datasource(db, credential_id=_credential(db, 54, PINNED_TYPE,
                                                     {"token": "tok-pinned", "allowed_host": "PROM.example.com"}))
    assert load_datasource_target(db, WS_A, here["id"]).credential == "tok-pinned"

    elsewhere = _datasource(db, credential_id=_credential(db, 55, PINNED_TYPE,
                                                          {"token": "tok-pinned", "allowed_host": "other.example.com"}))
    unpinned = _datasource(db, credential_id=_credential(db, 56, PINNED_TYPE, {"token": "tok-pinned"}))
    for made in (elsewhere, unpinned):
        with pytest.raises(PageProblem) as refused:
            load_datasource_target(db, WS_A, made["id"])
        assert refused.value.message == credential_binding.NOT_PINNED_HERE


def test_a_telemetry_credential_needs_no_pin(db):
    made = _datasource(db, credential_id=_credential(db, 57, 1, {"token": "tok-telemetry"}))
    assert load_datasource_target(db, WS_A, made["id"]).credential == "tok-telemetry"


# ── the servers a bound credential is sent to ───────────────────────────────

ELSEWHERE = "https://elsewhere.example.net"
PROM = "https://prom.example.com:443"


def _servers(db, credential_id):
    return credential_origin.recorded_servers(db, WS_A, credential_id)


def test_sending_the_bound_credentials_id_again_is_not_a_credential_for_the_new_server(db):
    bound = _credential(db, 61, 1, {"token": "tok-bound"})
    made = _datasource(db, credential_id=bound)

    for patch in ({"base_url": ELSEWHERE, "credential_id": bound},
                  {"base_url": ELSEWHERE, "credential_id": bound, "credential": None}):
        with pytest.raises(PageProblem) as refused:
            update_datasource(db, _caller(WS_A), made["id"], patch)
        assert refused.value.message == credential_binding.NEW_ADDRESS_NEEDS_CREDENTIAL
    assert _row(db, made).base_url == "https://prom.example.com"


def test_a_telemetry_credential_is_not_bound_to_another_server_on_create(db):
    bound = _credential(db, 62, 1, {"token": "tok-bound"})
    _datasource(db, credential_id=bound)
    assert _servers(db, bound) == frozenset({PROM})

    with pytest.raises(PageProblem) as refused:
        _datasource(db, at=ELSEWHERE, credential_id=bound)
    assert refused.value.message == credential_origin.NOT_ITS_SERVER

    assert _datasource(db, at="https://prom.example.com:443/other", credential_id=bound)["credential_id"] == bound
    assert _servers(db, bound) == frozenset({PROM})


def test_a_credential_is_not_bound_to_another_server_on_update(db):
    bound = _credential(db, 63, 1, {"token": "tok-bound"})
    _datasource(db, credential_id=bound)
    other = _datasource(db, at=ELSEWHERE, credential="tok-inline")

    for patch in ({"credential_id": bound}, {"base_url": "https://third.example.net", "credential_id": bound}):
        with pytest.raises(PageProblem) as refused:
            update_datasource(db, _caller(WS_A), other["id"], patch)
        assert refused.value.message == credential_origin.NOT_ITS_SERVER
    assert _servers(db, bound) == frozenset({PROM})


def test_the_written_server_holds_once_no_datasource_uses_the_credential(db):
    bound = _credential(db, 64, 1, {"token": "tok-bound"})
    first = _datasource(db, credential_id=bound)
    update_datasource(db, _caller(WS_A), first["id"], {"credential": "tok-inline"})
    assert db.query(TelemetryDatasource).filter(TelemetryDatasource.credential_id == bound).count() == 0

    with pytest.raises(PageProblem) as refused:
        _datasource(db, at=ELSEWHERE, credential_id=bound)
    assert refused.value.message == credential_origin.NOT_ITS_SERVER


def _forget_servers(db):
    db.query(TelemetryCredentialServer).delete()
    db.commit()


def test_a_credential_in_use_with_no_server_written_refuses_another_server(db):
    bound = _credential(db, 65, 1, {"token": "tok-bound"})
    _datasource(db, credential_id=bound)
    _forget_servers(db)

    with pytest.raises(PageProblem) as refused:
        _datasource(db, at=ELSEWHERE, credential_id=bound)
    assert refused.value.message == credential_origin.NOT_ITS_SERVER and _servers(db, bound) == frozenset()

    _datasource(db, credential_id=bound)
    assert _servers(db, bound) == frozenset({PROM})


def test_a_datasource_whose_server_is_not_written_is_not_bound_again_and_nothing_is_added(db):
    bound = _credential(db, 67, 1, {"token": "tok-bound"})
    _datasource(db, credential_id=bound)
    elsewhere = _datasource(db, at=ELSEWHERE, credential="tok-inline")
    db.query(TelemetryDatasource).filter(TelemetryDatasource.id == uuid.UUID(elsewhere["id"])).update(
        {"credential_id": bound, "credential_encrypted": None})
    db.commit()

    with pytest.raises(PageProblem) as refused:
        update_datasource(db, _caller(WS_A), elsewhere["id"], {"auth_mode": "proxy_token"})
    assert refused.value.message == credential_origin.NOT_ITS_SERVER

    update_datasource(db, _caller(WS_A), elsewhere["id"], {"name": "Renamed"})
    assert _servers(db, bound) == frozenset({PROM})


def test_a_run_at_a_server_the_credential_is_not_sent_to_is_refused(db):
    bound = _credential(db, 66, 1, {"token": "tok-bound"})
    made = _datasource(db, credential_id=bound)
    assert load_datasource_target(db, WS_A, made["id"]).credential == "tok-bound"

    db.query(TelemetryDatasource).filter(TelemetryDatasource.credential_id == bound).update({"base_url": ELSEWHERE})
    db.commit()
    with pytest.raises(PageProblem) as refused:
        load_datasource_target(db, WS_A, made["id"])
    assert refused.value.message == credential_binding.NOT_SENT_HERE

    db.query(TelemetryDatasource).filter(TelemetryDatasource.credential_id == bound).update(
        {"base_url": "https://prom.example.com"})
    _forget_servers(db)
    with pytest.raises(PageProblem) as refused_unwritten:
        load_datasource_target(db, WS_A, made["id"])
    assert refused_unwritten.value.message == credential_binding.NOT_SENT_HERE


def test_a_bind_holds_the_datasources_row_then_the_credentials(db, monkeypatch):
    bound = _credential(db, 68, 1, {"token": "tok-bound"})
    made = _datasource(db, credential="tok-inline")
    locked = []
    real = Query.with_for_update

    def noted(query, *args, **kwargs):
        locked.append(query.column_descriptions[0]["entity"])
        return real(query, *args, **kwargs)

    monkeypatch.setattr(Query, "with_for_update", noted)
    update_datasource(db, _caller(WS_A), made["id"], {"credential_id": bound})

    assert locked[:2] == [TelemetryDatasource, Credential]
