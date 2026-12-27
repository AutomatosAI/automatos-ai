"""PRD-322 Wave 1 (US-101, US-102) — ConnectionTypeSpec contract, lazy import, and PK-safe seed tests."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import psycopg2

from core.credentials import connection_specs, type_uses
from core.database import load_seed_data

ORCH_ROOT = Path(__file__).resolve().parents[1]
SEED_PATH = ORCH_ROOT / "core" / "database" / "credential_types_seed.json"


def _load_seed() -> list[dict]:
    return json.loads(SEED_PATH.read_text(encoding="utf-8"))


def _evaluate_contract(
    consumer_types: set[str],
    specs_by_name: dict[str, connection_specs.ConnectionTypeSpec],
    seed_names: set[str],
) -> list[str]:
    violations: list[str] = []
    for name in sorted(consumer_types):
        if name not in specs_by_name:
            violations.append(f"UNREGISTERED_CREDENTIAL_TYPE:{name}")
        if name not in seed_names:
            violations.append(f"UNSEEDED_CREDENTIAL_TYPE:{name}")
    return violations


def test_connection_specs_and_setup_card_import_without_db_or_sqlalchemy():
    """US-101: importing connection_specs & setup_card stays stdlib-only (no SQLAlchemy/Postgres)."""
    code = (
        "import sys; "
        "import core.credentials.connection_specs; "
        "import modules.tools.execution.setup_card; "
        "bad = [m for m in ('sqlalchemy', 'psycopg2', 'asyncpg', 'aiohttp', 'paramiko') if m in sys.modules]; "
        "assert not bad, f'Heavy modules eagerly loaded: {bad}'; "
        "print('CLEAN')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ORCH_ROOT),
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ORCH_ROOT)},
    )
    assert res.returncode == 0, res.stderr
    assert "CLEAN" in res.stdout


def test_connection_specs_cover_all_explicit_consumers_and_preserve_prd318_pruning():
    """US-102: 100% explicit consumer coverage + PRD-318 unused-type pruning preserved."""
    from modules.tools.execution.setup_card import SETUP_MANIFESTS
    from modules.tools.partner.store import SUPPORTED_V2_CREDENTIAL_TYPES
    from services.dashboards.telemetry.credential_binding import TELEMETRY_TYPES
    from services.sandbox.byo_credentials import BYO_DRIVER_CREDENTIAL_TYPES

    seed = _load_seed()
    seed_names = {row["name"] for row in seed}
    specs = dict(connection_specs.spec_by_type_name())

    consumers = (
        set(SUPPORTED_V2_CREDENTIAL_TYPES)
        | set(TELEMETRY_TYPES)
        | set(SETUP_MANIFESTS)
        | set(BYO_DRIVER_CREDENTIAL_TYPES.values())
    )
    assert _evaluate_contract(consumers, specs, seed_names) == []

    # Newly seeded guided/BYO types are now offered in Settings -> Credentials Add.
    by_name = {row["name"]: row for row in seed}
    assert type_uses.use_group_for_type("docker_sandboxes", by_name["docker_sandboxes"]["schema_definition"]) == (
        "sandboxes",
        "Coding sandboxes",
    )
    assert type_uses.use_group_for_type("cloudflare_sandbox", by_name["cloudflare_sandbox"]["schema_definition"]) == (
        "sandboxes",
        "Coding sandboxes",
    )
    assert type_uses.use_group_for_type("jira_api_token", by_name["jira_api_token"]["schema_definition"]) == (
        "issue_tracking",
        "Issue tracking",
    )

    # PRD-318 pruning invariant still hides >= 365 unused types on both workspace kinds.
    assert type_uses.USE_GROUPS == connection_specs.USE_GROUPS
    offered_install = [
        row["name"]
        for row in seed
        if type_uses.use_group_for_type(row["name"], row["schema_definition"], include_model_keys=True) is not None
    ]
    assert len(seed) - len(offered_install) >= 365


def test_contract_gate_fails_deterministically_on_injected_drift():
    """US-102 negative mutation test: injecting an unregistered consumer type triggers failure."""
    seed_names = {row["name"] for row in _load_seed()}
    specs = dict(connection_specs.spec_by_type_name())
    violations = _evaluate_contract({"docker_sandboxes", "vercel_deploy_token"}, specs, seed_names)
    assert "UNREGISTERED_CREDENTIAL_TYPE:vercel_deploy_token" in violations
    assert "UNSEEDED_CREDENTIAL_TYPE:vercel_deploy_token" in violations


def test_load_seed_data_handles_existing_pk_collision_and_syncs_sequence():
    """US-101: existing DB where id=426 was allocated to jira_api_token seeds cleanly with 0 failures."""
    from core.database.database import get_database_url

    conn = psycopg2.connect(get_database_url())
    try:
        with conn.cursor() as cur:
            cur.execute("SAVEPOINT test_pk_collision")
            cur.execute("DELETE FROM credential_types WHERE name IN ('docker_sandboxes', 'cloudflare_sandbox', 'jira_api_token') OR id >= 426")
            cur.execute(
                """
                INSERT INTO credential_types
                    (id, name, display_name, category, schema_definition, is_system, is_active, created_at, updated_at)
                VALUES (426, 'jira_api_token', 'Jira API Token', 'issue_tracking', '[]', true, true, NOW(), NOW())
                """
            )
            # Simulate a pre-PRD-322 DB whose sequence was never advanced past explicit-ID seeds.
            cur.execute("SELECT setval(pg_get_serial_sequence('credential_types', 'id'), 1, false)")
            seed_tail = [row for row in _load_seed() if row["name"] in ("docker_sandboxes", "cloudflare_sandbox", "jira_api_token")]
            outcomes = [load_seed_data._upsert_credential_type(cur, row) for row in seed_tail]
            assert load_seed_data.FAILED not in outcomes, f"Unexpected failure on PK collision: {outcomes}"
            cur.execute(load_seed_data._SYNC_CREDENTIAL_TYPES_SEQ)
            cur.execute(
                "SELECT name, id FROM credential_types WHERE name IN ('docker_sandboxes', 'cloudflare_sandbox', 'jira_api_token')"
            )
            found = dict(cur.fetchall())
            assert set(found) == {"docker_sandboxes", "cloudflare_sandbox", "jira_api_token"}
            assert found["jira_api_token"] == 426
            assert found["docker_sandboxes"] != 426
            cur.execute("ROLLBACK TO SAVEPOINT test_pk_collision")
    finally:
        conn.rollback()
        conn.close()
