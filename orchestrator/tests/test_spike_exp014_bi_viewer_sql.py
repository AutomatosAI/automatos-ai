"""EXP-014 spike tests: viewer-permissioned BI SQL tile execution & RLS isolation."""
from __future__ import annotations

import os
import psycopg2
import pytest

from services.dashboards.bi_viewer_sql import BiQueryRejected, run_viewer_bi_query, validate_readonly_sql, validate_viewer_role


def test_role_and_sql_validators_fail_closed():
    assert validate_viewer_role("bi_viewer_payments", ["bi_viewer_payments", "bi_viewer_ledger"]) == "bi_viewer_payments"
    with pytest.raises(BiQueryRejected):
        validate_viewer_role("postgres", ["bi_viewer_payments"])
    with pytest.raises(BiQueryRejected):
        validate_viewer_role("bi_viewer; DROP TABLE x", ["bi_viewer_payments"])

    assert validate_readonly_sql("SELECT region, total FROM orders ORDER BY id").startswith("SELECT")
    for bad in (
        "SELECT 1; RESET ROLE; SELECT * FROM orders",
        "DELETE FROM orders",
        "SET ROLE postgres",
        "SELECT * FROM orders -- comment",
        "UPDATE orders SET total = 0",
    ):
        with pytest.raises(BiQueryRejected):
            validate_readonly_sql(bad)


def test_live_postgres_rls_enforces_zero_cross_viewer_leakage():
    dsn = os.environ.get("EXP014_BI_TEST_DSN")
    if not dsn:
        pytest.skip("Set EXP014_BI_TEST_DSN to run live Postgres RLS integration check.")

    conn = psycopg2.connect(dsn)
    conn.autocommit = True
    try:
        sql = "SELECT id, department, amount FROM bi_revenue ORDER BY id"
        allowed = ("bi_viewer_payments", "bi_viewer_ledger")

        payments = run_viewer_bi_query(conn, sql=sql, viewer_role="bi_viewer_payments", allowed_roles=allowed)
        ledger = run_viewer_bi_query(conn, sql=sql, viewer_role="bi_viewer_ledger", allowed_roles=allowed)

        assert [r["department"] for r in payments.rows] == ["payments", "payments"]
        assert [r["department"] for r in ledger.rows] == ["ledger"]
        assert all(r["department"] != "ledger" for r in payments.rows)
        assert all(r["department"] != "payments" for r in ledger.rows)
    finally:
        conn.close()
