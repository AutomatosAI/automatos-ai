"""Tests for non-superuser-safe PostgreSQL extension checks.

Azure Database for PostgreSQL Flexible Server checks role membership in
``azure_pg_admin`` for untrusted extensions (such as ``vector``) before
evaluating ``IF NOT EXISTS``. Checking ``pg_extension`` first allows a
least-privilege application role to run migrations when the admin has already
installed the extension.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost:5432/test")
os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "localhost")
os.environ.setdefault("POSTGRES_PORT", "5432")
os.environ.setdefault("POSTGRES_DB", "test")

from scripts.generate_schema_baseline import _ensure_extension

REPO_ROOT = Path(__file__).resolve().parents[1]


def _scalar_result(value):
    res = MagicMock()
    res.scalar.return_value = value
    return res


def _load_agents_public_id_migration():
    mod_path = REPO_ROOT / "alembic" / "versions" / "agents_public_id_default.py"
    spec = importlib.util.spec_from_file_location("agents_public_id_default", mod_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_ensure_extension_skips_create_when_already_installed():
    conn = MagicMock()
    conn.execute.return_value = _scalar_result(1)

    _ensure_extension(conn, "vector", "vector")

    assert conn.execute.call_count == 1
    sql = str(conn.execute.call_args_list[0].args[0])
    assert "pg_extension" in sql


def test_ensure_extension_creates_when_missing():
    conn = MagicMock()
    conn.execute.side_effect = [_scalar_result(None), MagicMock()]

    _ensure_extension(conn, "uuid-ossp", '"uuid-ossp"')

    assert conn.execute.call_count == 2
    assert 'CREATE EXTENSION IF NOT EXISTS "uuid-ossp"' in str(
        conn.execute.call_args_list[1].args[0]
    )


def test_ensure_extension_raises_actionable_message_on_insufficient_privilege():
    class FakeInsufficientPrivilege(Exception):
        pgcode = "42501"

    class FakeProgrammingError(Exception):
        def __init__(self, orig):
            self.orig = orig

    conn = MagicMock()
    conn.execute.side_effect = [
        _scalar_result(None),
        FakeProgrammingError(FakeInsufficientPrivilege("permission denied")),
    ]

    with pytest.raises(RuntimeError) as exc_info:
        _ensure_extension(conn, "vector", "vector")

    msg = str(exc_info.value)
    assert "vector" in msg
    assert "CREATE EXTENSION IF NOT EXISTS vector;" in msg


def test_agents_public_id_migration_skips_pgcrypto_when_installed():
    mod = _load_agents_public_id_migration()
    bind = MagicMock()
    bind.execute.return_value = _scalar_result(1)

    with (
        patch.object(mod.context, "is_offline_mode", return_value=False),
        patch.object(mod.op, "get_bind", return_value=bind),
        patch.object(mod.op, "execute") as mock_execute,
    ):
        mod.upgrade()

    executed_sql = [str(call.args[0]) for call in mock_execute.call_args_list]
    assert not any("CREATE EXTENSION" in s for s in executed_sql)
    assert any("UPDATE agents SET public_id" in s for s in executed_sql)


def test_agents_public_id_migration_creates_pgcrypto_when_missing():
    mod = _load_agents_public_id_migration()
    bind = MagicMock()
    bind.execute.return_value = _scalar_result(None)

    with (
        patch.object(mod.context, "is_offline_mode", return_value=False),
        patch.object(mod.op, "get_bind", return_value=bind),
        patch.object(mod.op, "execute") as mock_execute,
    ):
        mod.upgrade()

    executed_sql = [str(call.args[0]) for call in mock_execute.call_args_list]
    assert any("CREATE EXTENSION IF NOT EXISTS pgcrypto" in s for s in executed_sql)


def test_agents_public_id_migration_preserves_offline_sql_generation():
    mod = _load_agents_public_id_migration()

    with (
        patch.object(mod.context, "is_offline_mode", return_value=True),
        patch.object(mod.op, "get_bind", side_effect=AssertionError("must not query bind offline")),
        patch.object(mod.op, "execute") as mock_execute,
    ):
        mod.upgrade()

    executed_sql = [str(call.args[0]) for call in mock_execute.call_args_list]
    assert any("DO $$" in s and "pg_extension" in s and "pgcrypto" in s for s in executed_sql)
    assert any("UPDATE agents SET public_id" in s for s in executed_sql)
