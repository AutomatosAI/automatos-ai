"""PRD-308 / PRD-309: what a telemetry datasource's bound credential tells its reader, and when it may be used.

* A credential that cannot be read answers one fixed sentence; the source's own words go to the server log only,
  for a stored secret and for one in an outside vault alike.

No database, network or vault: the snapshot is built here and the vault is replaced.
"""
from __future__ import annotations

import asyncio
import logging
import uuid

import pytest

from core.credentials.encryption import get_encryption_service
from core.credentials.external_sources import SOURCE_AWS_SM, SOURCE_INTERNAL
from services.dashboards.telemetry import credential_binding
from services.module_host.module_pages import PageProblem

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
