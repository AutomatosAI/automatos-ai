"""A MySQL database source against a real MySQL server.

Runs only in the ``nl2sql-mysql`` CI job (``.github/workflows/nl2sql-mysql.yml``), which starts
the server and hands this file its address in ``NL2SQL_MYSQL_*``. Anywhere else every test here
is skipped. Each test opens the connection the product opens: the credential test, introspection,
value sampling, column facts, and a validated query under its timeout.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pymysql
import pytest
from fastapi.encoders import jsonable_encoder
from sqlalchemy import create_engine, text
from sqlalchemy.exc import DBAPIError

from config import config
from modules.nl2sql.connection import build_guarded_db_connection, mysql_connection_test
from modules.nl2sql.schema import grounding
from modules.nl2sql.schema.introspection import DatabaseIntrospectionService

SERVER = {name.lower(): os.environ.get(f"NL2SQL_MYSQL_{name}", "") for name in ("HOST", "PORT", "USER", "PASSWORD")}
pytestmark = pytest.mark.skipif(not all(SERVER.values()), reason="only in the nl2sql-mysql CI job, which starts MySQL")

CUSTOMER = uuid.UUID("0190a1b2-c3d4-7e5f-8a9b-ffeeddccbbaa")
READ_ONLY_TRANSACTION = "1792"
QUERY_TIMED_OUT = "3024"
SETUP = (
    "CREATE TABLE customers (id BINARY(16) PRIMARY KEY, name VARCHAR(80) NOT NULL, active BIT(1) NOT NULL,"
    " tier ENUM('free', 'pro') NOT NULL)",
    "CREATE TABLE orders (id INT AUTO_INCREMENT PRIMARY KEY, customer_id BINARY(16) NOT NULL, status VARCHAR(20),"
    " total DECIMAL(10, 2), placed_at DATETIME, cut_off TIME, `order` INT, notes JSON,"
    " FOREIGN KEY (customer_id) REFERENCES customers (id))",
    "CREATE TABLE `order-lines` (id INT PRIMARY KEY)",
    "CREATE TABLE numbers (n INT PRIMARY KEY)",
    f"INSERT INTO customers VALUES (X'{CUSTOMER.hex}', 'Ana', b'1', 'pro')",
    f"INSERT INTO orders (customer_id, status, total, placed_at, cut_off, `order`, notes) VALUES"
    f" (X'{CUSTOMER.hex}', 'paid', 10.50, '2026-11-03 09:00:00', '09:30:00', 1, '{{\"gift\": true}}'),"
    f" (X'{CUSTOMER.hex}', 'paid', 4.50, '2026-11-20 09:00:00', '17:00:00', 2, NULL),"
    f" (X'{CUSTOMER.hex}', 'open', 7.00, '2026-12-01 09:00:00', NULL, 3, NULL)",
    "INSERT INTO numbers SELECT a.n * 100 + b.n * 10 + c.n FROM"
    " (VALUES ROW(0), ROW(1), ROW(2), ROW(3), ROW(4), ROW(5), ROW(6), ROW(7), ROW(8), ROW(9)) AS a (n),"
    " (VALUES ROW(0), ROW(1), ROW(2), ROW(3), ROW(4), ROW(5), ROW(6), ROW(7), ROW(8), ROW(9)) AS b (n),"
    " (VALUES ROW(0), ROW(1), ROW(2), ROW(3), ROW(4), ROW(5), ROW(6), ROW(7), ROW(8), ROW(9)) AS c (n)",
    "CREATE FUNCTION ship_everything() RETURNS INT DETERMINISTIC MODIFIES SQL DATA"
    " BEGIN UPDATE orders SET status = 'shipped'; RETURN 1; END",
)


@pytest.fixture(scope="module")
def credentials():
    """The shop's database, made for this module and dropped after it."""
    address = {"host": SERVER["host"], "port": int(SERVER["port"]), "user": SERVER["user"], "password": SERVER["password"]}
    database = f"shop_{uuid.uuid4().hex[:8]}"
    server = pymysql.connect(**address, autocommit=True)
    try:
        with server.cursor() as cursor:
            cursor.execute(f"CREATE DATABASE {database}")
            cursor.execute(f"USE {database}")
            for statement in SETUP:
                cursor.execute(statement)
        yield {**address, "database": database}
        with server.cursor() as cursor:
            cursor.execute(f"DROP DATABASE {database}")
    finally:
        server.close()


@pytest.fixture(autouse=True)
def local_edition(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")  # the server is on the loopback address


@pytest.fixture
def schema(credentials):
    return DatabaseIntrospectionService(credential=credentials, dialect="mysql").introspect()


@pytest.fixture
def source(schema):
    return SimpleNamespace(
        id=f"mysql-{uuid.uuid4().hex}", dialect="mysql", workspace_id=None, credential_id=1,
        schema_metadata=schema, query_timeout_seconds=30, max_rows_limit=1000,
    )


@pytest.fixture
def service(credentials):
    from modules.nl2sql.service import DatabaseKnowledgeService

    service = DatabaseKnowledgeService.__new__(DatabaseKnowledgeService)
    service._decrypt_source_credentials = MagicMock(return_value=credentials)
    return service


def _columns(schema, table):
    return {column["name"]: column for column in next(t for t in schema["tables"] if t["name"] == table)["columns"]}


def _query_one(credentials, sql):
    spec = build_guarded_db_connection(credentials, "mysql")
    engine = create_engine(spec.url, connect_args=spec.connect_args)
    try:
        with engine.connect() as conn:
            return conn.execute(text(sql)).first()
    finally:
        engine.dispose()


def test_the_credential_test_signs_in_and_reports_a_wrong_password(credentials):
    good = mysql_connection_test(credentials)
    assert good["success"] is True, good
    assert good["details"]["version"][0].isdigit() and good["details"]["database"] == credentials["database"]

    bad = mysql_connection_test({**credentials, "password": "not-the-password"})
    assert bad["success"] is False and "Access denied" in bad["message"]


def test_ssl_encrypts_and_the_ssl_box_refuses_a_certificate_it_cannot_verify(credentials):
    """The server's own certificate is self-signed, as MySQL makes it at its first start."""
    status = _query_one({**credentials, "ssl": "require"}, "SHOW SESSION STATUS LIKE 'Ssl_cipher'")
    assert status[1], "the session is not encrypted"

    refused = mysql_connection_test({**credentials, "ssl_enabled": True})
    assert refused["success"] is False and "certificate" in refused["message"].lower()


def test_introspection_reads_the_tables_the_keys_and_the_samples(schema):
    json.dumps(schema)  # stored in a JSON column
    assert {t["name"]: t["row_count"] for t in schema["tables"]} == {
        "customers": 1, "numbers": 1000, "order-lines": 0, "orders": 3}
    assert {"from_table": "orders", "from_column": "customer_id", "to_table": "customers", "to_column": "id",
            "type": "many_to_one"} in schema["relationships"]
    orders, customers = _columns(schema, "orders"), _columns(schema, "customers")
    assert orders["status"]["type"] == "varchar" and orders["status"]["nullable"] is True
    assert sorted(orders["status"]["samples"]) == ["open", "paid"]
    assert sorted(orders["cut_off"]["samples"]) == ["17:00:00", "9:30:00"]
    assert customers["id"]["samples"] == [CUSTOMER.hex] and customers["active"]["samples"] == [1]


def test_the_sql_writer_sees_real_values_and_date_ranges(service, source, credentials):
    unsampled = {"tables": [{"name": "orders", "columns": [{"name": "status", "type": "varchar"}]}]}
    service._augment_schema_with_samples(source, credentials, unsampled)
    assert sorted(unsampled["tables"][0]["columns"][0]["samples"]) == ["open", "paid"]

    facts = grounding.read_facts(service, source, credentials)
    orders = next(t for t in source.schema_metadata["tables"] if t["name"] == "orders")
    assert facts[grounding.fact_key(orders, "status")] == {"values": ["open", "paid"]}
    assert facts[grounding.fact_key(orders, "placed_at")] == {"range": ["2026-11-03 09:00:00", "2026-12-01 09:00:00"]}


@pytest.mark.asyncio
async def test_a_validated_query_with_mysqls_own_syntax_answers(service, source):
    rows = await service.run_validated_readonly_sql(source, (
        "SELECT DATE_FORMAT(o.`placed_at`, '%Y-%m') AS month, SUM(o.total) AS total,"
        " GROUP_CONCAT(o.`order` ORDER BY o.`order` SEPARATOR '|') AS placed"
        " FROM `orders` o JOIN customers c ON c.id = o.customer_id"
        " WHERE c.name LIKE '%na%' AND o.placed_at >= DATE_SUB('2026-12-22', INTERVAL 90 DAY)"
        " GROUP BY month ORDER BY month"))
    assert jsonable_encoder(rows) == [
        {"month": "2026-11", "total": 15.0, "placed": "1|2"}, {"month": "2026-12", "total": 7.0, "placed": "3"}]


@pytest.mark.asyncio
async def test_every_column_type_reaches_the_answer_as_json(service, source):
    customers = await service.run_validated_readonly_sql(source, "SELECT * FROM customers")
    assert jsonable_encoder(customers) == [{"id": CUSTOMER.hex, "name": "Ana", "active": 1, "tier": "pro"}]
    orders = await service.run_validated_readonly_sql(source, "SELECT * FROM orders ORDER BY id")
    json.dumps(jsonable_encoder(orders))
    assert json.loads(orders[0]["notes"]) == {"gift": True}


def test_a_template_runs_with_its_values_bound(service, source, credentials):
    _columns_read, rows = service._run_sql_with_guards(
        source, credentials, "SELECT COUNT(*) AS n FROM orders WHERE status = :status", params={"status": "paid"})
    assert rows == [{"n": 2}]


@pytest.mark.parametrize("sql", [
    "INSERT INTO numbers VALUES (5000)", "UPDATE orders SET status = 'x'", "SELECT ship_everything() AS done"])
def test_the_session_refuses_a_write_even_for_a_user_who_may_write(service, source, credentials, sql):
    """Below the validator: a stored function that writes looks like any other call in a SELECT."""
    with pytest.raises(DBAPIError, match=READ_ONLY_TRANSACTION):
        service._run_sql_with_guards(source, credentials, sql)
    assert _query_one(credentials, "SELECT COUNT(*) FROM orders WHERE status = 'paid'")[0] == 2


def test_a_runaway_query_is_stopped_at_the_sources_timeout(service, source, credentials):
    source.query_timeout_seconds = 1
    started = time.monotonic()
    with pytest.raises(DBAPIError, match=QUERY_TIMED_OUT):
        service._run_sql_with_guards(source, credentials, (
            "SELECT COUNT(*) FROM numbers a, numbers b, numbers c, numbers d WHERE (a.n + b.n + c.n + d.n) % 7 = 0"))
    assert time.monotonic() - started < 20
