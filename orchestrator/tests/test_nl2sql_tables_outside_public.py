"""A Postgres source's tables outside ``public`` can be asked about.

Introspection lists every schema the role can see, but the writer was shown bare table names
and the validator refused any schema it wrote, so a question on ``sales.orders`` always failed.
A schema is now accepted for a table the source itself lists there, and for no other.
"""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine, text

from modules.nl2sql.query.nl2sql_service import NaturalLanguageToSQLService
from modules.nl2sql.query.validator import SQLValidationError, SQLValidator


def _table(schema, name, *columns):
    return {"schema": schema, "name": name, "columns": [{"name": c, "type": "text"} for c in columns]}


WAREHOUSE = {
    "tables": [
        _table("archive", "returns", "id", "closed_by"),
        _table("Finance", "Ledger", "id", "Total"),
        _table("pg_catalog", "pg_class", "relname"),
        _table("public", "customers", "id", "name"),
        _table("sales", "orders", "id", "region", "customer_id"),
        _table("sales", "returns", "id", "reason"),
    ],
    "relationships": [
        {"from_table": "orders", "from_column": "customer_id", "to_table": "customers", "to_column": "id"},
        {"from_table": "returns", "from_column": "id", "to_table": "orders", "to_column": "id"},
    ],
}


def _check(sql):
    return SQLValidator().validate_and_rewrite(sql, schema_metadata=WAREHOUSE)[0]


@pytest.mark.parametrize("sql", [
    "SELECT o.region FROM sales.orders AS o JOIN customers AS c ON c.id = o.customer_id",
    "SELECT sales.orders.region FROM sales.orders",
    "SELECT orders.region FROM SALES.Orders",
    'SELECT l."Total" FROM "Finance"."Ledger" AS l',
    "SELECT r.closed_by FROM archive.returns AS r",
    "SELECT r.reason FROM sales.returns AS r",
    "SELECT name FROM public.customers",
])
def test_a_table_is_read_from_the_schema_the_source_lists_it_in(sql):
    assert _check(sql).endswith("LIMIT 1000")


@pytest.mark.parametrize("sql", [
    "SELECT * FROM hr.orders",                     # the name is listed, the schema is not
    "SELECT * FROM sales.customers",               # both are listed, not together
    "SELECT * FROM elsewhere.sales.orders",        # another database
    'SELECT * FROM "SALES".orders',                # a quoted name is that name exactly
    "SELECT * FROM finance.ledger",
    "SELECT * FROM pg_catalog.pg_class",           # a system schema, whatever the metadata says
    "SELECT * FROM (SELECT * FROM hr.orders) AS t",
])
def test_any_other_schema_is_still_refused(sql):
    with pytest.raises(SQLValidationError, match="Cross-schema"):
        _check(sql)


def test_a_table_the_source_does_not_list_is_refused_and_the_real_names_are_given():
    with pytest.raises(SQLValidationError, match="unknown table: 'salaries'.*sales.orders"):
        _check("SELECT * FROM sales.salaries")


@pytest.mark.parametrize("sql", [
    "SELECT r.reason FROM archive.returns AS r",
    "SELECT archive.returns.reason FROM archive.returns JOIN sales.returns ON archive.returns.id = sales.returns.id",
])
def test_two_tables_of_one_name_keep_their_own_columns(sql):
    with pytest.raises(SQLValidationError, match="unknown column"):
        _check(sql)


def _prompt(schema, dialect):
    return NaturalLanguageToSQLService(llm_provider=None)._build_prompt(
        question="orders, returns, customers and the ledger", schema_metadata=schema, semantic_layer=None,
        dialect=dialect, examples=None)


def test_the_writer_is_shown_the_name_it_has_to_write():
    prompt = _prompt(WAREHOUSE, "postgresql")

    for name in ("sales.orders", "archive.returns", "sales.returns", '"Finance"."Ledger"', "customers"):
        assert f"\nTable: {name}\n" in prompt
    assert "  - sales.orders.customer_id -> customers.id (foreign_key; label: customers.name)" in prompt
    assert "  - returns.id -> sales.orders.id (foreign_key)" in prompt  # which returns is not recorded


def test_a_mysql_table_is_shown_without_its_database():
    shop = {"tables": [_table("shop", "orders", "id")]}
    assert "\nTable: orders\n" in _prompt(shop, "mysql")


def test_the_values_are_read_from_the_tables_own_schema():
    from modules.nl2sql.schema.grounding import probe_facts
    from modules.nl2sql.service import DatabaseKnowledgeService

    schema = {"tables": [_table("sales", "orders", "region"), _table("sales", "returns", "reason"),
                         _table("archive", "returns", "reason")]}
    with create_engine("sqlite://").connect() as conn:
        for attached in ("sales", "archive"):  # SQLite's nearest thing to a schema
            conn.exec_driver_sql(f"ATTACH DATABASE ':memory:' AS {attached}")
        for table, column, value in (("sales.orders", "region", "north"), ("sales.returns", "reason", "late"),
                                     ("archive.returns", "reason", "broken")):
            conn.execute(text(f"CREATE TABLE {table} ({column} TEXT)"))
            conn.execute(text(f"INSERT INTO {table} VALUES ('{value}')"))
        facts = probe_facts(conn, "sqlite", schema, DatabaseKnowledgeService._quote_ident)

    # Two tables are called returns: each keeps its own values.
    assert facts == {"sales.orders.region": {"values": ["north"]}, "sales.returns.reason": {"values": ["late"]},
                     "archive.returns.reason": {"values": ["broken"]}}


def _dated(schema):
    return {"schema": schema, "name": "orders", "columns": [{"name": "shipped_on", "type": "date"},
                                                            {"name": "status", "type": "text"}]}


TWO_ORDERS = {"tables": [_dated("archive"), _dated("public")]}
TWO_ORDERS_FACTS = {
    "archive.orders.shipped_on": {"range": ["2020-01-02", "2022-12-30"]},
    "archive.orders.status": {"values": ["filed"]},
    "orders.shipped_on": {"range": ["2023-01-02", "2026-09-11"]},
    "orders.status": {"values": ["cancelled", "open"]},
}


def test_the_writer_and_the_agent_see_each_tables_own_values():
    from modules.nl2sql.agent_answer import schema_digest
    from modules.nl2sql.schema.grounding import annotate

    schema = {"tables": [dict(t, columns=[dict(c) for c in t["columns"]]) for t in TWO_ORDERS["tables"]]}
    annotate(schema, TWO_ORDERS_FACTS)
    assert [t["columns"][1]["description"] for t in schema["tables"]] == [
        "one of: filed (every value it holds)", "one of: cancelled, open (every value it holds)"]

    archive, public = schema_digest(TWO_ORDERS, TWO_ORDERS_FACTS)
    assert "2020-01-02 to 2022-12-30" in archive and "live rows" not in archive
    assert "2023-01-02 to 2026-09-11" in public and "live rows: status = 'open'" in public


@pytest.mark.parametrize("read, last", [
    ("orders", "2026-09-11"),
    ("public.orders", "2026-09-11"),
    ("archive.orders", "2022-12-30"),
    ('"archive"."orders"', "2022-12-30"),
])
def test_a_date_is_checked_against_the_table_the_query_reads(monkeypatch, read, last):
    from modules.nl2sql import agent_answer

    monkeypatch.setattr(agent_answer, "today", lambda zone: "2026-10-04")
    sql = f"SELECT COUNT(*) FROM {read} WHERE orders.shipped_on = '2026-10-05'"

    assert [p.last for p in agent_answer.dates_past_the_data(sql, TWO_ORDERS, TWO_ORDERS_FACTS)] == [last]
