"""prd293_w2_rerank_key_20261205: reranking's switch and key move to where they are read (PRD-293 US-111, D14).

* The revision chains onto ``prd293_w2_limit_keys_20261205``; every statement uses bound parameters; the
  downgrade does nothing.
* On Postgres, inside a transaction rolled back at the end:
  - the switch: an ``embeddings.rerank_enabled`` row not yet settled is put to on and set by nobody,
    whatever it held, so reranking stays on; a ``rag.rerank_enabled`` row's value is carried over (off is
    marked as set here) and the ``rag`` row is deleted; a second run changes nothing.
  - the key: a stored ``backend_api_keys.cohere_api_key`` is moved to the install key store, encrypted as
    the save route encrypts it, with its audit row, and the old row is deleted; the log never holds the
    value. The row stays, and nothing is written, when the credential store has no key (and none is made),
    when the install has no workspace of its own, or when the store already holds a Cohere key. A row with
    no key is deleted. A second run, and a database with no rows, change nothing.
  - Proactive Auto's platform mode: a stored mode with no ``set_at`` is marked as set here, so it still
    applies over ``PROACTIVE_MODE_DEFAULT``; an empty one is left unset.
"""
from __future__ import annotations

import importlib.util
import logging
import uuid
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from cryptography.fernet import Fernet
from sqlalchemy import text

import core.llm.manager as llm_manager
from config import config
from core.credentials import encryption
from core.llm import install_credentials, rerank_manager
from core.settings_register import resolver
from services.proactive import switches
from tests.test_prd293_w1_dead_settings_migration import VERSIONS

REVISION, PARENT = "prd293_w2_rerank_key_20261205", "prd293_w2_limit_keys_20261205"
MIGRATION = VERSIONS / f"{REVISION}.py"
MIGRATION_LOGGER = "alembic.runtime.migration"
SWITCH = ("embeddings", "rerank_enabled")
OLD_SWITCH = ("rag", "rerank_enabled")
KEY_ROW = ("backend_api_keys", "cohere_api_key")
MODE = ("proactive", "mode")
STORED_KEY = "stored-rerank-key-for-the-move-test"
OTHER_KEY = "store-rerank-key-for-the-move-test"
SAVED_NAME = "cohere_api"
MARK = "prd293-us111-migration-test"


def _migration():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- the file


def test_the_revision_chains_onto_the_limit_keys_revision():
    mig = _migration()
    assert (mig.revision, mig.down_revision) == (REVISION, PARENT)
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_every_statement_uses_bound_parameters():
    mig = _migration()
    statements = [value for name, value in vars(mig).items()
                  if name.isupper() and isinstance(value, str) and value.lstrip().startswith(
                      ("SELECT", "INSERT", "UPDATE", "DELETE"))]
    assert len(statements) == 12
    for statement in statements:
        assert "%" not in statement and "{" not in statement


def test_the_downgrade_does_nothing():
    mig = _migration()
    calls: list = []
    mig.op = SimpleNamespace(get_bind=lambda: calls.append("get_bind"), execute=calls.append)
    mig.downgrade()
    assert calls == []


# --------------------------------------------------------------------------- Postgres (CI)


def _put(db, place, value, *, default=None, set_here=False) -> None:
    db.execute(text(
        "INSERT INTO system_settings (category, key, value, default_value, value_type, is_sensitive, is_required, "
        "created_by, set_at) VALUES (:c, :k, :v, :d, 'string', false, false, :m, "
        "CASE WHEN CAST(:here AS boolean) THEN NOW() ELSE NULL END)"),
        {"c": place[0], "k": place[1], "v": value, "d": default, "m": MARK, "here": set_here})


def _rows(db, place) -> list:
    return [tuple(row) for row in db.execute(text(
        "SELECT value, default_value, set_at IS NOT NULL FROM system_settings WHERE category = :c AND key = :k "
        "ORDER BY id"), {"c": place[0], "k": place[1]}).all()]


def _credentials(db) -> list:
    return db.execute(text(
        "SELECT id, CAST(workspace_id AS text), encrypted_data, is_active FROM credentials "
        "WHERE name IN ('development_cohere_api', 'development_cohere', 'cohere_api', 'cohere') ORDER BY id")).all()


def _audits(db, credential_id) -> list:
    return [tuple(row) for row in db.execute(text(
        "SELECT action, success FROM credential_audit_logs WHERE credential_id = :id"), {"id": credential_id}).all()]


@pytest.fixture
def run(db_session, seed_workspace, caplog, monkeypatch, tmp_path):
    """An install with its own workspace, a credential type, a credential store key, none of the rows this
    revision touches and no Cohere credential; a runner that upgrades on db_session's connection and answers
    what it logged."""
    for place in (SWITCH, OLD_SWITCH, KEY_ROW, MODE):
        db_session.execute(text("DELETE FROM system_settings WHERE category = :c AND key = :k"),
                           {"c": place[0], "k": place[1]})
    db_session.execute(text("DELETE FROM credentials WHERE name IN "
                            "('development_cohere_api', 'development_cohere', 'cohere_api', 'cohere')"))
    db_session.execute(text(
        "INSERT INTO credential_types (name, display_name, schema_definition, is_active) "
        "VALUES ('generic_api', 'API key', CAST('[]' AS json), true) ON CONFLICT (name) DO NOTHING"))
    workspace = seed_workspace()
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "PLATFORM_KEY_WORKSPACE_ID", workspace)
    monkeypatch.setattr(config, "CREDENTIAL_ENCRYPTION_KEY", Fernet.generate_key().decode())
    monkeypatch.setattr(config, "CREDENTIAL_KEY_FILE", str(tmp_path / "credential.key"))
    monkeypatch.setattr(encryption, "_encryption_service", None)
    monkeypatch.setattr(llm_manager, "get_system_setting", lambda c, k, d=None: db_session.execute(text(
        "SELECT value FROM system_settings WHERE category = :c AND key = :k"), {"c": c, "k": k}).scalar() or d)
    mig = _migration()
    mig.op = SimpleNamespace(get_bind=db_session.connection)
    caplog.set_level(logging.INFO, logger=MIGRATION_LOGGER)
    resolver.forget()
    install_credentials.forget()

    def _run() -> str:
        caplog.clear()
        mig.upgrade()
        resolver.forget()
        return caplog.text

    yield SimpleNamespace(run=_run, workspace=workspace, key_file=tmp_path / "credential.key")
    resolver.forget()
    install_credentials.forget()


# --------------------------------------------------------------------------- the switch


@pytest.mark.parametrize("value, set_here", [("false", False), ("false", True), ("true", True)])
def test_an_unsettled_switch_is_put_to_on_and_set_by_nobody(db_session, run, value, set_here):
    _put(db_session, SWITCH, value, default="false", set_here=set_here)

    assert "1 switch row(s) put to on" in run.run()
    assert _rows(db_session, SWITCH) == [("true", "true", False)]
    assert rerank_manager.reranking_on() is True
    assert "0 switch row(s) put to on" in run.run()


def test_a_rag_switch_that_is_off_is_carried_over_as_set_here_and_kept_on_a_second_run(db_session, run):
    _put(db_session, OLD_SWITCH, "false")
    _put(db_session, SWITCH, "true", default="false")

    assert "the rag switch carried over (false)" in run.run()
    assert _rows(db_session, OLD_SWITCH) == []
    assert _rows(db_session, SWITCH) == [("false", "true", True)]
    assert rerank_manager.reranking_on() is False

    assert "0 switch row(s) put to on" in run.run()
    assert _rows(db_session, SWITCH) == [("false", "true", True)]


def test_a_rag_switch_that_is_off_makes_the_row_when_there_is_none(db_session, run):
    _put(db_session, OLD_SWITCH, "false")

    run.run()
    assert _rows(db_session, SWITCH) == [("false", "true", True)]


def test_a_rag_switch_that_is_on_leaves_the_default(db_session, run):
    _put(db_session, OLD_SWITCH, "true")
    _put(db_session, SWITCH, "false", default="false")

    assert "the rag switch carried over (true)" in run.run()
    assert _rows(db_session, SWITCH) == [("true", "true", False)]


# --------------------------------------------------------------------------- the key


def test_a_stored_key_is_moved_to_the_install_key_store_and_its_row_removed(db_session, run):
    _put(db_session, KEY_ROW, STORED_KEY, default="", set_here=True)

    logged = run.run()

    assert "the stored key: moved to the install key store" in logged and STORED_KEY not in logged
    assert _rows(db_session, KEY_ROW) == []
    [(credential_id, workspace, encrypted_data, active)] = _credentials(db_session)
    assert (workspace, active) == (run.workspace, True)
    assert STORED_KEY not in encrypted_data
    assert encryption.get_encryption_service().decrypt_dict(encrypted_data) == {"api_key": STORED_KEY}
    assert _audits(db_session, credential_id) == [("created", True)]

    assert "the stored key: no row" in run.run()
    assert len(_credentials(db_session)) == 1


def test_without_a_credential_store_key_the_row_stays_and_no_key_is_made(db_session, run, monkeypatch):
    monkeypatch.setattr(config, "CREDENTIAL_ENCRYPTION_KEY", "")
    _put(db_session, KEY_ROW, STORED_KEY, default="")

    logged = run.run()

    assert "stays: the credential store has no key yet" in logged and STORED_KEY not in logged
    assert _rows(db_session, KEY_ROW) == [(STORED_KEY, "", False)]
    assert _credentials(db_session) == [] and not run.key_file.exists()


def test_without_a_workspace_of_the_installs_own_the_row_stays(db_session, run, monkeypatch):
    monkeypatch.setattr(config, "PLATFORM_KEY_WORKSPACE_ID", "")
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    _put(db_session, KEY_ROW, STORED_KEY, default="")

    assert "stays: the install has no workspace of its own" in run.run()
    assert _rows(db_session, KEY_ROW) == [(STORED_KEY, "", False)] and _credentials(db_session) == []


def test_when_the_store_already_holds_a_cohere_key_the_row_stays_and_the_store_is_unchanged(db_session, run):
    held = encryption.get_encryption_service().encrypt_dict({"api_key": OTHER_KEY})
    db_session.execute(text(
        "INSERT INTO credentials (name, credential_type_id, workspace_id, encrypted_data, environment, is_active) "
        "SELECT :name, id, CAST(:ws AS uuid), :data, 'development', true FROM credential_types "
        "WHERE name = 'generic_api'"), {"name": SAVED_NAME, "ws": run.workspace, "data": held})
    _put(db_session, KEY_ROW, STORED_KEY, default="")

    assert "stays: the install key store already holds a Cohere key" in run.run()
    assert _rows(db_session, KEY_ROW) == [(STORED_KEY, "", False)]
    assert [row[2] for row in _credentials(db_session)] == [held]


def test_a_row_with_no_key_is_removed(db_session, run):
    _put(db_session, KEY_ROW, "", default="")

    assert "the stored key: held no key and was removed" in run.run()
    assert _rows(db_session, KEY_ROW) == [] and _credentials(db_session) == []


def test_a_database_without_the_rows_changes_nothing(db_session, run):
    assert ("reranking: 0 switch row(s) put to on; the stored key: no row; 0 proactive mode(s) kept as set here"
            in run.run())
    assert _credentials(db_session) == []
    assert rerank_manager.reranking_on() is True


# --------------------------------------------------------------------------- Proactive Auto's platform mode


def test_a_stored_mode_nobody_marked_is_kept_as_set_here_and_wins_over_the_environment(db_session, run,
                                                                                        monkeypatch):
    _put(db_session, MODE, "live", default="")
    monkeypatch.setattr(resolver, "_session_scope", lambda: nullcontext(db_session))
    monkeypatch.setenv("PROACTIVE_MODE_DEFAULT", "shadow")
    monkeypatch.setattr(config, "PROACTIVE_MODE_DEFAULT", "shadow")
    monkeypatch.setattr(config, "SETTINGS_ENVIRONMENT_LOCK", False)

    assert "1 proactive mode(s) kept as set here" in run.run()
    assert _rows(db_session, MODE) == [("live", "", True)]
    assert switches.platform_mode() == "live"
    assert "0 proactive mode(s) kept as set here" in run.run()


def test_an_empty_mode_is_left_unset(db_session, run):
    _put(db_session, MODE, "", default="")

    assert "0 proactive mode(s) kept as set here" in run.run()
    assert _rows(db_session, MODE) == [("", "", False)]
