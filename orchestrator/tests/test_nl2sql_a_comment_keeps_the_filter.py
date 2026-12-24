"""A ``--`` comment in the written SQL ends at the end of its line.

The writer's lines used to be joined into one, which put everything after a comment inside
it: a WHERE vanished, and the count of every order came back as the count of shipped ones.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text

from modules.nl2sql.query.nl2sql_service import NaturalLanguageToSQLService
from modules.nl2sql.query.validator import SQLValidator

SCHEMA = {"tables": [{"name": "orders", "columns": [{"name": "id", "type": "integer"},
                                                    {"name": "status", "type": "text"}]}]}
IN_SECTIONS = """SQL:
SELECT COUNT(*) AS n FROM orders
-- shipped only
WHERE status = 'shipped'
EXPLANATION:
Counts the shipped orders."""
FENCED_IN_SECTIONS = """SQL:
```sql
SELECT COUNT(*) AS n
FROM orders -- one row per order

WHERE status = 'shipped';
```
EXPLANATION:
Counts the shipped orders."""
FENCED_ALONE = """```sql
SELECT COUNT(*) AS n FROM orders
-- shipped only
WHERE status = 'shipped'
```"""


def _written(response: str) -> str:
    """The SQL taken from what the model answered."""
    model = SimpleNamespace(generate_response_sync=lambda messages: SimpleNamespace(content=response))
    sql, _, metadata = NaturalLanguageToSQLService(llm_provider=model).generate_sql(
        question="How many orders have shipped?", schema_metadata=SCHEMA)
    assert metadata.get("success") is not False, metadata
    return sql


@pytest.mark.parametrize("response", [IN_SECTIONS, FENCED_IN_SECTIONS, FENCED_ALONE])
def test_the_filter_after_a_comment_still_filters(response):
    safe, _ = SQLValidator().validate_and_rewrite(_written(response), schema_metadata=SCHEMA)

    with create_engine("sqlite://").connect() as conn:
        conn.execute(text("CREATE TABLE orders (id INTEGER, status TEXT)"))
        conn.execute(text("INSERT INTO orders VALUES (1, 'open'), (2, 'shipped'), (3, 'open')"))
        assert conn.execute(text(safe)).scalar() == 1


def test_a_closing_comment_does_not_swallow_the_limit():
    assert _written("SQL:\nSELECT id FROM orders -- every order\nEXPLANATION:\nAll of them.") == (
        "SELECT id FROM orders -- every order\nLIMIT 1000")


def test_the_spaces_inside_a_value_are_kept():
    assert "status = 'on  hold'" in _written("SQL:\nSELECT id FROM orders WHERE status = 'on  hold' LIMIT 5")
