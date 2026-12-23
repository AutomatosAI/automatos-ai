"""Which names in a query are its own CTEs, and which are tables the source must list.

``WITH totals AS (…)`` gives a name to a subquery, and the table check leaves that name alone. It does
so only where the name can mean the CTE: unqualified, inside the query that defines it, after the
definition, and spelled the way the server compares names. Anywhere else it is a table.
"""
from __future__ import annotations

import pytest

from modules.nl2sql.query.validator import SQLValidationError, SQLValidator

SCHEMA = {"tables": [
    {"name": "orders", "schema": "shop", "columns": [{"name": "id"}]},
    {"name": "items", "schema": "shop", "columns": [{"name": "id"}]},
]}
DIALECTS = (None, "mysql")

A_CTE = (
    "WITH t AS (SELECT id FROM orders) SELECT * FROM t",
    "WITH orders AS (SELECT id FROM orders) SELECT * FROM orders",
    "WITH a AS (SELECT id FROM orders), b AS (SELECT * FROM a) SELECT * FROM b JOIN a ON a.id = b.id",
    "WITH RECURSIVE n AS (SELECT 1 AS id UNION ALL SELECT id + 1 FROM n WHERE id < 5) SELECT * FROM n",
    "WITH t AS (SELECT id FROM orders) SELECT id FROM t UNION ALL SELECT id FROM t",
    "WITH t AS (SELECT id FROM orders) (SELECT * FROM t)",
    "WITH t AS (SELECT id FROM orders) SELECT * FROM (SELECT * FROM t) x WHERE id IN (SELECT id FROM t)",
    "WITH t AS (WITH u AS (SELECT id FROM orders) SELECT * FROM u) SELECT * FROM t",
    "WITH a AS (SELECT id FROM orders), b AS (WITH c AS (SELECT * FROM a) SELECT * FROM c) SELECT * FROM b",
    "WITH t AS (SELECT id FROM orders) SELECT * FROM items i LEFT JOIN t ON t.id = i.id",
    "WITH t AS (SELECT id FROM orders) SELECT (SELECT max(id) FROM t) AS m FROM items",
)
A_TABLE = (
    "WITH staff AS (SELECT 1) SELECT * FROM hr.staff",
    "WITH staff AS (SELECT * FROM staff) SELECT * FROM staff",
    "WITH a AS (SELECT * FROM staff), staff AS (SELECT 1) SELECT * FROM a",
    "SELECT * FROM staff WHERE 1 IN (WITH staff AS (SELECT 1) SELECT * FROM staff)",
    "SELECT * FROM (WITH staff AS (SELECT 1) SELECT * FROM staff) x, staff",
    "WITH a AS (WITH staff AS (SELECT 1) SELECT * FROM staff) SELECT * FROM staff",
)


def _check(sql: str, dialect):
    return SQLValidator(dialect=dialect).validate_and_rewrite(sql, SCHEMA)


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("sql", A_CTE)
def test_a_cte_is_read_where_its_query_defines_it(sql, dialect):
    _check(sql, dialect)


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("sql", A_TABLE)
def test_the_same_name_elsewhere_is_a_table_the_source_must_list(sql, dialect):
    with pytest.raises(SQLValidationError):
        _check(sql, dialect)


@pytest.mark.parametrize("sql", (
    "WITH Totals AS (SELECT id FROM orders) SELECT * FROM totals",
    'WITH "T" AS (SELECT id FROM orders) SELECT * FROM "T"',
))
def test_an_unquoted_name_ignores_case_and_a_quoted_one_does_not(sql):
    _check(sql, None)
    with pytest.raises(SQLValidationError, match="unknown table: 'staff'"):
        _check('WITH "Staff" AS (SELECT 1) SELECT * FROM staff', None)


def test_mysql_compares_a_ctes_name_as_it_is_written():
    with pytest.raises(SQLValidationError, match="unknown table: 'staff'"):
        _check("WITH Staff AS (SELECT 1) SELECT * FROM staff", "mysql")
