"""A MySQL database source: the driver, the connection, and the SQL that reaches it.

No MySQL here: these run in every lane. ``test_nl2sql_mysql_live.py`` runs the same code
against a real server in the ``nl2sql-mysql`` CI job.
"""
from __future__ import annotations

import asyncio
import json
import ssl
from datetime import time, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pymysql.constants import FIELD_TYPE
from sqlalchemy import create_engine

from config import config
from core.security import web_access
from modules.nl2sql.connection import build_guarded_db_connection, mysql_connection_test
from modules.nl2sql.query.validator import SQLValidationError, SQLValidator, parser_dialect
from modules.nl2sql.schema.introspection import make_json_serializable

SERVICE = "modules.nl2sql.service"
CREDENTIALS = {"host": "127.0.0.1", "port": 3306, "database": "shop", "user": "reader", "password": "p"}
SCHEMA = {"tables": [{"name": "orders", "schema": "shop", "columns": [{"name": "id"}, {"name": "order"}, {"name": "sleep"}]}]}
#: MySQL quotes a reserved word in backticks; sqlglot's generic dialect cannot read them.
BACKTICKED = "SELECT `order` FROM `orders`"
BACKTICKED_SAFE = "SELECT `order` FROM `orders` LIMIT 1000"


@pytest.fixture
def local_edition(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")


def _source(**extra):
    fields = dict(
        id=1, dialect="mysql", workspace_id="ws-1", credential_id=1, schema_metadata=SCHEMA,
        semantic_layer=None, query_timeout_seconds=7, max_rows_limit=1000,
    )
    return SimpleNamespace(**{**fields, **extra})


def _service(source):
    from modules.nl2sql.service import DatabaseKnowledgeService

    service = DatabaseKnowledgeService.__new__(DatabaseKnowledgeService)
    service.llm_provider = MagicMock()
    service._get_source = AsyncMock(return_value=source)
    service._decrypt_source_credentials = MagicMock(return_value=CREDENTIALS)
    service._run_sql_with_guards = MagicMock(return_value=(["order"], [{"order": 1}]))
    return service


def _mysql(sql: str) -> str:
    return SQLValidator(dialect="mysql").validate_and_rewrite(sql, schema_metadata=SCHEMA)[0]


# --------------------------------------------------------------------------- the connection


def test_the_driver_a_mysql_source_names_is_installed(local_edition):
    spec = build_guarded_db_connection(CREDENTIALS, "mysql")
    engine = create_engine(spec.url, connect_args=spec.connect_args)  # imports the driver, opens nothing
    assert engine.dialect.driver == "pymysql"


@pytest.mark.parametrize("name", ["local", "saas"])
@pytest.mark.parametrize("field", ["ssl", "ssl_enabled"])
def test_the_ssl_box_verifies_the_server_on_every_edition(monkeypatch, name, field):
    """The MySQL credential form saves ``ssl_enabled``; the imported type saves ``ssl``."""
    monkeypatch.setattr(config, "AUTH_EDITION", name)
    target = web_access.OutboundTarget(True, "OK", "db.example.com", "203.0.113.7", 3306)
    monkeypatch.setattr(web_access, "resolve_host", lambda *_args, **_kwargs: target)
    spec = build_guarded_db_connection({**CREDENTIALS, "host": "db.example.com", field: True}, "mysql")
    context = spec.connect_args["ssl"]
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
    assert context.server_name == "db.example.com"


@pytest.mark.parametrize("setting", [{}, {"ssl_enabled": False}, {"ssl": "disable"}])
def test_no_certificate_is_asked_for_when_ssl_is_off(local_edition, setting):
    assert "ssl" not in build_guarded_db_connection({**CREDENTIALS, **setting}, "mysql").connect_args


def test_a_mysql_session_is_read_only_and_a_postgres_one_is_as_before(local_edition):
    mysql = build_guarded_db_connection(CREDENTIALS, "mysql")
    assert mysql.connect_args["init_command"] == "SET SESSION TRANSACTION READ ONLY"
    pg_args = build_guarded_db_connection(CREDENTIALS, "postgresql").connect_args
    assert pg_args == {"sslmode": "prefer"}


def test_binary_values_arrive_as_text_and_a_bit_as_a_number(local_edition):
    convert = build_guarded_db_connection(CREDENTIALS, "mysql").connect_args["conv"]
    assert convert[FIELD_TYPE.STRING](b"\xff\x00") == "ff00"
    assert convert[FIELD_TYPE.VAR_STRING]("active") == "active"
    assert (convert[FIELD_TYPE.BIT](b"\x01"), convert[FIELD_TYPE.BIT](b"\x00")) == (1, 0)


def test_the_connection_test_answers_a_failure_it_can_show():
    result = mysql_connection_test({**CREDENTIALS, "host": ""})
    assert result["success"] is False and result["message"] == "MySQL connection failed: Database host is required"


def test_the_credential_test_is_the_connection_test(monkeypatch):
    """The Add Database window creates a source only after this test passes."""
    from core.credentials.tester import CredentialTester

    seen = []
    answer = {"success": True, "message": "MySQL connection successful", "details": {}}
    monkeypatch.setattr("modules.nl2sql.connection.mysql_connection_test", lambda data: seen.append(data) or answer)
    for credential_type in ("mysql_credentials", "mySql"):
        assert asyncio.run(CredentialTester().test_credential(credential_type, CREDENTIALS)) == answer
    assert seen == [CREDENTIALS, CREDENTIALS]


# --------------------------------------------------------------------------- the SQL


def test_each_source_is_read_in_its_own_dialect():
    assert parser_dialect("mysql") == parser_dialect("MySQL") == "mysql"
    assert parser_dialect("postgresql") is None and parser_dialect(None) is None


def test_mysql_functions_and_quoting_survive_validation():
    assert _mysql(BACKTICKED) == BACKTICKED_SAFE
    assert "GROUP_CONCAT(id ORDER BY id SEPARATOR ',')" in _mysql("SELECT GROUP_CONCAT(id ORDER BY id SEPARATOR ',') FROM orders")
    assert "DATE_FORMAT(id, '%Y-%m')" in _mysql("SELECT DATE_FORMAT(id, '%Y-%m') FROM orders")
    assert "LIMIT 1000 OFFSET 5" in _mysql("SELECT id FROM orders LIMIT 5, 5000")


@pytest.mark.parametrize("sql", [
    "SELECT SLEEP(5) FROM orders",
    "SELECT id FROM orders WHERE BENCHMARK(1000000, MD5('a')) = 0",
    "SELECT GET_LOCK('a', 1) FROM orders",
    "SELECT LOAD_FILE('/etc/hostname') FROM orders",
    "SELECT id FROM orders INTO OUTFILE '/tmp/out'",
    "SELECT id INTO @a FROM orders",
    "SELECT user FROM mysql.user",
    "SELECT id FROM main.orders",
    "SELECT id FROM public.orders",
    "SELECT id FROM orders FOR UPDATE",
    "SELECT id FROM (SELECT id FROM orders LOCK IN SHARE MODE) AS t",
    "REPLACE INTO orders VALUES (1)",
    "SET GLOBAL max_connections = 1",
    "CALL ship()",
])
def test_what_a_read_only_mysql_query_may_not_do_is_refused(sql):
    with pytest.raises(SQLValidationError):
        _mysql(sql)


def test_a_mysql_table_may_be_qualified_by_its_own_database_only():
    assert _mysql("SELECT id FROM shop.orders") == "SELECT id FROM shop.orders LIMIT 1000"
    generic, _ = SQLValidator().validate_and_rewrite("SELECT id FROM public.orders", schema_metadata=SCHEMA)
    assert generic == "SELECT id FROM public.orders LIMIT 1000"


def test_a_column_named_like_a_refused_function_is_not_refused():
    assert "CAST(sleep AS SIGNED)" in _mysql("SELECT CAST(sleep AS SIGNED) FROM orders")
    generic, _ = SQLValidator().validate_and_rewrite("SELECT CAST(sleep AS INT) FROM orders", schema_metadata=SCHEMA)
    assert "sleep" in generic


def test_a_hint_cannot_lift_the_query_timeout():
    safe, reasons = SQLValidator(dialect="mysql").validate_and_rewrite(
        "SELECT /*+ MAX_EXECUTION_TIME(0) */ id FROM (SELECT /*+ SET_VAR(max_execution_time=0) */ id FROM orders) AS t",
        schema_metadata=SCHEMA,
    )
    assert "/*+" not in safe and "optimizer hints removed" in reasons


def test_an_executable_comment_does_not_reach_mysql_as_one():
    """MySQL runs what is inside ``/*! ... */``; a plain comment it ignores."""
    assert "/*!" not in _mysql("SELECT id FROM orders /*! UNION SELECT 1 */")


# --------------------------------------------------------------------------- every way in


def test_a_benchmark_or_dashboard_query_reads_mysql_sql():
    source = _source()
    service = _service(source)
    asyncio.run(service.run_validated_readonly_sql(source, BACKTICKED))
    assert service._run_sql_with_guards.call_args.args[2] == BACKTICKED_SAFE


def test_a_query_template_reads_mysql_sql():
    service = _service(_source())
    template = SimpleNamespace(sql_template=BACKTICKED, visualization_type=None, usage_count=0)
    session = MagicMock()
    session.query.return_value.filter.return_value.first.return_value = template
    with patch("core.database.database.SessionLocal", return_value=session):
        result = asyncio.run(service.execute_template(1, 2, workspace_id="ws-1"))
    assert result["success"] is True and result["sql"] == BACKTICKED_SAFE


def test_a_question_reads_mysql_sql_at_the_first_attempt():
    service = _service(_source())
    service._augment_schema_with_samples = MagicMock()
    service._get_example_store = MagicMock(return_value=None)
    service._calculate_confidence = MagicMock(return_value={"score": 1.0})
    writer = MagicMock()
    writer.generate_sql.return_value = (BACKTICKED, "the orders", {"success": True})
    with patch(f"{SERVICE}.NaturalLanguageToSQLService", return_value=writer), \
         patch(f"{SERVICE}._emit_nl2sql_primitive", MagicMock()), \
         patch("core.database.database.SessionLocal", MagicMock()), \
         patch("core.credentials.service.CredentialStore", MagicMock()), \
         patch("core.credentials.resolver.resolve_credential_row_sync", return_value=CREDENTIALS), \
         patch("modules.context.ContextService", MagicMock()):
        result = asyncio.run(service.query_database("1", "which orders?", "u-1", workspace_id="ws-1"))
    assert result["success"] is True and result["attempts"] == 1 and result["sql"] == BACKTICKED_SAFE


def test_the_sql_route_reads_mysql_sql_and_bounds_it_by_the_sources_timeout():
    from api import database_knowledge as routes

    source, db = _source(), MagicMock()
    safe, _ = routes._execute_validated_sql_validate(db, source, 1, BACKTICKED, {})
    assert safe == BACKTICKED_SAFE

    engine = MagicMock()
    conn = engine.connect.return_value.__enter__.return_value
    conn.execute.return_value.keys.return_value = ["order"]
    conn.execute.return_value.fetchall.return_value = [(1,)]
    spec = SimpleNamespace(url="mysql+pymysql://", connect_args={})
    with patch("sqlalchemy.create_engine", return_value=engine):
        routes._execute_validated_sql_run(db, source, 1, BACKTICKED, safe, spec, "mysql")
    timeout, query = conn.execute.call_args_list[:2]
    assert str(timeout.args[0]) == "SET max_execution_time = 7000"
    assert str(query.args[0]) == BACKTICKED_SAFE


def test_a_time_column_is_kept_in_the_schema():
    """PyMySQL returns a TIME column as a timedelta, psycopg2 as a time; JSON has neither."""
    kept = make_json_serializable({"mysql": timedelta(hours=9, minutes=30), "postgres": time(9, 30)})
    assert json.loads(json.dumps(kept)) == {"mysql": "9:30:00", "postgres": "09:30:00"}
