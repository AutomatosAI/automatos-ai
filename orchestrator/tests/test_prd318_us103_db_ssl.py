"""Tests for PRD-318 US-103 (D7): PostgreSQL SSL normalization, parity, and live 6-mode matrix."""
from __future__ import annotations

import asyncio
import os
import ssl
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from core.credentials.destinations import (
    POSTGRES_SSL_MODES,
    explain_postgres_ssl_error,
    normalize_postgres_ssl,
    postgres_psycopg2_ssl_args,
    postgres_tls,
)
from core.credentials.tester import CredentialTester
from modules.nl2sql.connection import DatabaseSSLError, build_guarded_db_connection, wrap_postgres_ssl_error
from modules.nl2sql.schema.introspection import DatabaseIntrospectionService
from modules.nl2sql.service import DatabaseKnowledgeService


@pytest.mark.parametrize("creds,expected", [
    ({}, ("prefer", False)),
    ({"ssl_mode": ""}, ("prefer", False)),
    ({"ssl_mode": "disable"}, ("disable", False)),
    ({"ssl_mode": "allow"}, ("allow", False)),
    ({"ssl_mode": "prefer"}, ("prefer", False)),
    ({"ssl_mode": "require"}, ("require", False)),
    ({"ssl_mode": "verify-ca"}, ("verify-ca", False)),
    ({"ssl_mode": "verify-full"}, ("verify-full", False)),
    ({"ssl": "verify_ca"}, ("verify-ca", False)),
    ({"ssl": "verify_full"}, ("verify-full", False)),
    ({"ssl": False}, ("disable", False)),
    ({"ssl": True}, ("require", False)),
    ({"ssl": "false"}, ("disable", False)),
    ({"ssl": "off"}, ("disable", False)),
    ({"ssl": "none"}, ("disable", False)),
    ({"ssl": "true"}, ("require", False)),
    ({"ssl": "yes"}, ("require", False)),
    ({"ssl_mode": "verify-full", "ssl": "disable"}, ("verify-full", False)),
    ({"ssl_mode": "verify-full", "allowUnauthorizedCerts": True}, ("verify-full", True)),
    ({"ssl_mode": "verify-ca", "allowUnauthorizedCerts": "true"}, ("verify-ca", True)),
])
def test_normalize_postgres_ssl_handles_modes_and_legacy_values(creds, expected):
    assert normalize_postgres_ssl(creds) == expected


def test_psycopg2_and_asyncpg_agree_on_d7_verify_ca_and_allow_unauthorized():
    # D7: verify-ca maps to verify-full on psycopg2 and checks hostname on asyncpg.
    for mode in ("verify-ca", "verify-full"):
        args = postgres_psycopg2_ssl_args({"ssl_mode": mode})
        assert args["sslmode"] == "verify-full"
        assert args["sslrootcert"]
        ctx = postgres_tls(mode, False, "db.example.com")
        assert isinstance(ctx, ssl.SSLContext)
        assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname is True

        # allowUnauthorizedCerts=True downgrades both verify-* modes to require (encrypted, no cert verify).
        relaxed_args = postgres_psycopg2_ssl_args({"ssl_mode": mode, "allowUnauthorizedCerts": True})
        assert relaxed_args == {"sslmode": "require"}
        relaxed_ctx = postgres_tls(mode, True, "db.example.com")
        assert isinstance(relaxed_ctx, ssl.SSLContext)
        assert relaxed_ctx.verify_mode == ssl.CERT_NONE and relaxed_ctx.check_hostname is False

    assert postgres_psycopg2_ssl_args({"ssl_mode": "disable"}) == {"sslmode": "disable"}
    assert postgres_tls("disable", False, "db.example.com") is False
    assert postgres_psycopg2_ssl_args({"ssl_mode": "allow"}) == {"sslmode": "allow"}
    assert postgres_tls("allow", False, "db.example.com") == "allow"
    assert postgres_psycopg2_ssl_args({"ssl_mode": "prefer"}) == {"sslmode": "prefer"}
    assert postgres_tls("prefer", False, "db.example.com") == "prefer"
    assert postgres_psycopg2_ssl_args({"ssl_mode": "require"}) == {"sslmode": "require"}


def test_prefer_is_explicit_under_pgsslmode_env_override(monkeypatch):
    # Even if PGSSLMODE=require is set in the environment, empty saved SSL fields resolve to explicit "prefer"
    # on BOTH asyncpg (Test) and psycopg2 (live queries) so neither driver silently diverges.
    monkeypatch.setenv("PGSSLMODE", "require")
    mode, allow_unauth = normalize_postgres_ssl({})
    assert (mode, allow_unauth) == ("prefer", False)
    assert postgres_tls(mode, allow_unauth, "db.example.com") == "prefer"
    assert postgres_psycopg2_ssl_args({}) == {"sslmode": "prefer"}


def test_unsupported_explicit_ssl_mode_is_rejected_on_save_and_read_but_not_in_error_handlers():
    from core.credentials.service import CredentialStore, CredentialValidationError
    from core.credentials.types import ALL_CREDENTIAL_TYPES

    with pytest.raises(ValueError, match="Unsupported PostgreSQL SSL mode"):
        normalize_postgres_ssl({"ssl_mode": "verifyfull"})
    with pytest.raises(ValueError, match="Unsupported PostgreSQL SSL mode"):
        postgres_tls("verifyfull", False, "db.example.com")
    with pytest.raises(ValueError, match="Unsupported PostgreSQL SSL mode"):
        postgres_psycopg2_ssl_args({"ssl_mode": "verifyfull"})

    pg_schema = next(t["schema_definition"] for t in ALL_CREDENTIAL_TYPES if t["name"] == "postgres_credentials")
    store = CredentialStore.__new__(CredentialStore)
    with pytest.raises(CredentialValidationError, match="Unsupported PostgreSQL SSL mode"):
        store._validate_credential_data(
            {"host": "db.example.com", "port": 5432, "database": "app", "user": "u", "password": "p", "ssl_mode": "verifyfull"},
            pg_schema,
        )

    # Exception-handler helpers must remain non-raising so they never mask the original connection error.
    orig = RuntimeError("server does not support SSL, but SSL was required")
    wrapped = wrap_postgres_ssl_error(orig, {"ssl_mode": "verifyfull"}, "postgresql")
    assert isinstance(wrapped, DatabaseSSLError)
    assert explain_postgres_ssl_error(orig, "verifyfull") is not None


def test_build_guarded_db_connection_passes_ssl_args_for_postgres(monkeypatch):
    from config import config

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    base = {"host": "db.example.com", "port": 5432, "database": "app", "user": "u", "password": "p"}
    spec_req = build_guarded_db_connection({**base, "ssl_mode": "require"}, "postgresql")
    assert spec_req.connect_args["sslmode"] == "require"

    spec_vca = build_guarded_db_connection({**base, "ssl_mode": "verify-ca"}, "postgres")
    assert spec_vca.connect_args["sslmode"] == "verify-full"
    assert "sslrootcert" in spec_vca.connect_args

    spec_unauth = build_guarded_db_connection(
        {**base, "ssl_mode": "verify-full", "allowUnauthorizedCerts": True},
        "postgresql",
    )
    assert spec_unauth.connect_args == {"sslmode": "require"}


@pytest.mark.parametrize("err,mode,expected_phrase", [
    (RuntimeError("server does not support SSL, but SSL was required"), "require", "does not support SSL"),
    (RuntimeError('PostgreSQL server at "pg:5432" rejected SSL upgrade'), "require", "does not support SSL"),
    (RuntimeError('FATAL: no pg_hba.conf entry for host "1.2.3.4", user "u", database "d", no encryption'),
     "disable", "requires SSL, and this sign-in has SSL disabled"),
    (RuntimeError('FATAL: no pg_hba.conf entry for host "1.2.3.4", user "u", database "d", no encryption'),
     "prefer", None),
    (RuntimeError("structure of query does not match function result type"), "verify-full", None),
    (ssl.SSLCertVerificationError(1, "certificate verify failed: self-signed certificate"),
     "verify-full", "certificate is not trusted"),
    (RuntimeError("password authentication failed for user"), "require", None),
])
def test_explain_postgres_ssl_error_gives_clear_sentences(err, mode, expected_phrase):
    explained = explain_postgres_ssl_error(err, mode)
    if expected_phrase is None:
        assert explained is None
    else:
        assert explained is not None and expected_phrase in explained


def test_nl2sql_paths_surface_clear_ssl_refusal_without_retrying(monkeypatch):
    from config import config

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    svc = DatabaseKnowledgeService(MagicMock(), MagicMock(), MagicMock(), MagicMock())
    source = SimpleNamespace(
        id=1, workspace_id="ws-1", dialect="postgresql", credential_id=9,
        query_timeout_seconds=10, max_rows_limit=100, semantic_layer=None,
        schema_metadata={"tables": [{"name": "orders", "columns": [{"name": "id", "type": "int"}]}]},
    )

    # 1. _run_sql_with_guards wraps connect-time SSL errors into DatabaseSSLError.
    fake_engine = MagicMock()
    fake_engine.connect.side_effect = RuntimeError("server does not support SSL, but SSL was required")
    monkeypatch.setattr("modules.nl2sql.service.create_engine", lambda *a, **kw: fake_engine)
    creds = {"host": "db.example.com", "port": 5432, "database": "d", "user": "u", "password": "p", "ssl_mode": "require"}
    with pytest.raises(DatabaseSSLError, match="does not support SSL"):
        svc._run_sql_with_guards(source, creds, "SELECT 1")

    # 2. Post-connect SQL errors mentioning "does not match" are NOT misclassified as DatabaseSSLError!
    post_engine = MagicMock()
    post_conn = MagicMock()
    post_conn.execute.side_effect = RuntimeError("structure of query does not match function result type")
    post_engine.connect.return_value.__enter__.return_value = post_conn
    monkeypatch.setattr("modules.nl2sql.service.create_engine", lambda *a, **kw: post_engine)
    with pytest.raises(RuntimeError, match="does not match") as post_exc:
        svc._run_sql_with_guards(source, {**creds, "ssl_mode": "verify-full"}, "SELECT 1")
    assert not isinstance(post_exc.value, DatabaseSSLError)

    # 3. query_database with auto_correct=True, max_retries=2 stops after 1 attempt on DatabaseSSLError!
    gen_calls = []

    class FakeNL2SQL:
        def __init__(self, **_kw):
            pass

        def generate_sql(self, **_kw):
            gen_calls.append(1)
            return "SELECT id FROM orders", "reads orders", {"success": True}

    fake_session = MagicMock()
    fake_cred_store = MagicMock()
    fake_cred_store.get_credential.return_value = SimpleNamespace(id=9)
    monkeypatch.setattr("modules.nl2sql.service.NaturalLanguageToSQLService", FakeNL2SQL)
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: fake_session)
    monkeypatch.setattr("core.credentials.service.CredentialStore", lambda _db: fake_cred_store)
    monkeypatch.setattr("core.credentials.resolver.resolve_credential_row_sync", lambda *_a, **_kw: creds)
    monkeypatch.setattr(svc, "_get_source", lambda *_a, **_kw: asyncio.sleep(0, result=source))
    monkeypatch.setattr(svc, "_get_example_store", lambda: None)
    monkeypatch.setattr(svc, "_augment_schema_with_samples", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        svc, "_run_sql_with_guards",
        lambda *_a, **_kw: (_ for _ in ()).throw(DatabaseSSLError("The server does not support SSL, and this sign-in requires it.")),
    )
    q_res = asyncio.run(svc.query_database("1", "count orders", "u1", auto_correct=True, max_retries=2))
    assert q_res["success"] is False
    assert q_res["attempts"] == 1
    assert len(gen_calls) == 1
    assert "does not support SSL" in q_res["error"]

    # 4. execute_template surfaces DatabaseSSLError verbatim (not generic "Template execution failed").
    tmpl_row = SimpleNamespace(
        id=5, source_id=1, sql_template="SELECT id FROM orders", visualization_type="table", usage_count=0,
    )
    fake_session.query.return_value.filter.return_value.first.return_value = tmpl_row
    monkeypatch.setattr(svc, "_decrypt_source_credentials", lambda _src: creds)
    t_res = asyncio.run(svc.execute_template("1", 5, parameters={}, workspace_id="ws-1"))
    assert t_res["success"] is False
    assert "does not support SSL" in t_res["error"]

    # 5. wrap_postgres_ssl_error ignores non-postgres dialects.
    assert wrap_postgres_ssl_error(RuntimeError("server does not support SSL"), creds, "mysql") is None

    # 6. DatabaseIntrospectionService wraps SSL errors on connect.
    monkeypatch.setattr("modules.nl2sql.schema.introspection.create_engine", lambda *a, **kw: fake_engine)
    inspector = DatabaseIntrospectionService(creds, dialect="postgres")
    with pytest.raises(DatabaseSSLError, match="does not support SSL"):
        inspector.introspect()


# ── Live 6-mode real-PostgreSQL matrix (runs when TEST_PG_SSL_LIVE=1) ────────


@pytest.mark.skipif(os.environ.get("TEST_PG_SSL_LIVE") != "1", reason="Requires live SSL Postgres test containers")
def test_live_six_modes_across_three_real_postgres_servers():
    """US-103 Acceptance #1 & #2: Test (asyncpg) and live queries (psycopg2 + introspection) agree on all 6 modes."""
    servers = {
        "nossl": os.environ["TEST_PG_NOSSL_HOST"],
        "trusted_ssl_required": os.environ["TEST_PG_TRUSTED_HOST"],
        "untrusted_ssl": os.environ["TEST_PG_UNTRUSTED_HOST"],
    }
    expected = {
        # (server_key, mode, allow_unauthorized): should_succeed
        ("nossl", "disable", False): True,
        ("nossl", "allow", False): True,
        ("nossl", "prefer", False): True,
        ("nossl", "require", False): False,
        ("nossl", "verify-ca", False): False,
        ("nossl", "verify-full", False): False,
        ("nossl", "verify-full", True): False,
        # Server with trusted CA cert AND hostssl-only pg_hba.conf (insists on SSL)
        ("trusted_ssl_required", "disable", False): False,
        ("trusted_ssl_required", "allow", False): True,
        ("trusted_ssl_required", "prefer", False): True,
        ("trusted_ssl_required", "require", False): True,
        ("trusted_ssl_required", "verify-ca", False): True,
        ("trusted_ssl_required", "verify-full", False): True,
        ("trusted_ssl_required", "verify-full", True): True,
        # Server with untrusted self-signed cert (optional SSL)
        ("untrusted_ssl", "disable", False): True,
        ("untrusted_ssl", "allow", False): True,
        ("untrusted_ssl", "prefer", False): True,
        ("untrusted_ssl", "require", False): True,
        ("untrusted_ssl", "verify-ca", False): False,
        ("untrusted_ssl", "verify-full", False): False,
        ("untrusted_ssl", "verify-ca", True): True,
        ("untrusted_ssl", "verify-full", True): True,
    }

    svc = DatabaseKnowledgeService(MagicMock(), MagicMock(), MagicMock(), MagicMock())

    async def _run_tester(creds):
        async with CredentialTester() as tester:
            return await tester.test_credential("postgres_credentials", creds)

    for (server_key, mode, allow_unauth), should_pass in expected.items():
        assert mode in POSTGRES_SSL_MODES
        creds = {
            "host": servers[server_key],
            "port": 5432,
            "database": "testdb",
            "user": "testuser",
            "password": "testpassword",
            "ssl_mode": mode,
            "allowUnauthorizedCerts": allow_unauth,
        }
        test_res = asyncio.run(_run_tester(creds))
        assert test_res["success"] is should_pass, (
            f"Tester mismatch on {(server_key, mode, allow_unauth)}: {test_res}"
        )

        source = SimpleNamespace(id=1, workspace_id="ws-1", dialect="postgresql", query_timeout_seconds=10)
        if should_pass:
            cols, rows = svc._run_sql_with_guards(source, creds, "SELECT 1 AS ok")
            assert cols == ["ok"] and rows == [{"ok": 1}]
            meta = DatabaseIntrospectionService(creds, dialect="postgres").introspect(include_samples=False)
            assert "tables" in meta
        else:
            with pytest.raises(DatabaseSSLError) as exc_info:
                svc._run_sql_with_guards(source, creds, "SELECT 1 AS ok")
            with pytest.raises(DatabaseSSLError):
                DatabaseIntrospectionService(creds, dialect="postgres").introspect(include_samples=False)
            # Test and live query give the exact same clear reason!
            assert test_res["message"] == str(exc_info.value), (
                f"Reason mismatch on {(server_key, mode, allow_unauth)}: "
                f"tester={test_res['message']!r} vs live={str(exc_info.value)!r}"
            )
