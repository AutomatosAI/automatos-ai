"""PRD-300 §5.4 (23 Dec 2026): prd300_key_minted_by_20261223, who made each server key.

* The revision chains onto ``prd300_credential_servers_20261223`` and is the one head; both head pins name it.
* Its upgrade adds ``sdk_api_keys.minted_by_user_id`` only when missing (create_all-first safe), pointing at
  ``users`` and emptied when that person goes; its downgrade drops it. The model declares the same column.

No database: the migration runs against a recording ``op``.
"""
from __future__ import annotations

import ast
import importlib.util
import uuid
from pathlib import Path
from types import SimpleNamespace

from core.models.sdk_api_keys import SdkApiKey

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd300_key_minted_by_20261223", "prd300_credential_servers_20261223"
MIGRATION = VERSIONS / f"{REVISION}.py"


def _module():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(step: str) -> list:
    module, statements = _module(), []
    module.op = SimpleNamespace(execute=statements.append)
    getattr(module, step)()
    return statements


def _revisions() -> dict:
    revisions = {}
    for path in VERSIONS.glob("*.py"):
        values = {}
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in ("revision", "down_revision"):
                    values[node.targets[0].id] = ast.literal_eval(node.value)
        if isinstance(values.get("revision"), str):
            revisions[values["revision"]] = values.get("down_revision")
    return revisions


def _parents(down) -> list:
    return list(down) if isinstance(down, (list, tuple)) else [down] if down else []


def test_the_revision_chains_onto_the_servers_and_is_the_one_head_the_pins_name():
    module = _module()
    assert (module.revision, module.down_revision) == (REVISION, PARENT)
    revisions = _revisions()
    assert [rev for rev, down in revisions.items() if PARENT in _parents(down)] == [REVISION]
    heads = set(revisions) - {parent for down in revisions.values() for parent in _parents(down)}
    assert len(heads) == 1
    single_head = (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    assert REVISION in single_head and 'EXPECTED_HEAD = "prd324_w3_stage2_drop_legacy_alerts_unique_20261229"' in single_head
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_the_upgrade_adds_the_column_only_when_missing_and_the_downgrade_drops_it():
    (added,) = _run("upgrade")
    assert added.startswith("ALTER TABLE sdk_api_keys ADD COLUMN IF NOT EXISTS minted_by_user_id INTEGER ")
    assert "REFERENCES users(id) ON DELETE SET NULL" in added
    assert _run("downgrade") == ["ALTER TABLE sdk_api_keys DROP COLUMN IF EXISTS minted_by_user_id;"]


def test_the_model_declares_the_same_column():
    column = SdkApiKey.__table__.columns["minted_by_user_id"]
    (foreign,) = column.foreign_keys
    assert column.nullable is True and str(column.type) == "INTEGER"
    assert (foreign.target_fullname, foreign.ondelete) == ("users.id", "SET NULL")
