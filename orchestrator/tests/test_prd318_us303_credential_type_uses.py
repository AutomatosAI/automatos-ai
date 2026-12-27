"""PRD-318 US-303 (D3) — Server credential type use map, parity, SSH fields, and API tests.

Acceptance:
1. Parity test compares ``core.credentials.type_uses`` against BOTH runtime constants
   (connectors, telemetry, models, integration bridges, LinkedIn workaround) AND a full
   source scan of quoted credential type names across ``orchestrator/`` — fails when either
   side gains a type the other lacks.
2. SSH field test verifies every type under ``SSH_TYPES`` has the fields ``exec_shell`` reads
   (``host``, ``username``, and ``password`` / ``private_key`` / ``privateKey``) and tests
   ``_resolve_stored_ssh_credential`` with ``sftp``'s ``privateKey``.
3. Model keys are offered ONLY in the install's own workspace (``install_workspace_id()``).
4. Hidden types (~365 unused + ``oauth2_app_connection`` + ``mtls_client_cert`` +
   ``aws_iam_workload_identity``) stay active in the seed and returned by ``GET /api/credentials/types``
   with ``offer_in_add=False`` so saved credentials of all 425 types still open, edit, and delete.
"""
from __future__ import annotations

import asyncio
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from core.credentials import type_uses

ORCH_ROOT = Path(__file__).resolve().parents[1]
SEED_PATH = ORCH_ROOT / "core" / "database" / "credential_types_seed.json"

# Files that enumerate/test/seed/override credential types rather than consuming them at runtime.
_SCAN_SKIP_PARTS = frozenset({"tests", "alembic", "scripts", "evals", "__pycache__"})
_SCAN_SKIP_FILES = frozenset({
    "types.py",
    "tester.py",
    "type_uses.py",
    "connection_specs.py",
    "credential_type_overrides.py",
    "seed.py",
    "usage.py",
    "credentials.py",
    "partner_packs.py",
    "service.py",
})
# PRD-318 §1 ordinary words & non-runtime references that happen to match a seed type name.
_ORDINARY_WORDS = frozenset({
    "aws", "kafka", "ldap", "redis", "s3", "snowflake",
    "shopifyApi", "github_api", "mtls_client_cert", "aws_iam_workload_identity",
    "oauth2_app_connection", "httpHeaderAuth", "httpBasicAuth", "httpCustomAuth",
    "oAuth2Api", "github", "slack", "gmail", "notion", "stripe", "jira",
    "mysql", "postgres", "ssh", "sftp", "smtp", "imap", "ftp", "http",
})
_QUOTED_NAME_RE = re.compile(r"""['"]([A-Za-z][A-Za-z0-9_]{1,63})['"]""")


def _load_seed() -> list[dict]:
    return json.loads(SEED_PATH.read_text(encoding="utf-8"))


def _scan_backend_referenced_type_names(seed_names: set[str]) -> set[str]:
    """Scan runtime Python files for quoted seed credential type names."""
    found: set[str] = set()
    for py_file in ORCH_ROOT.rglob("*.py"):
        rel = py_file.relative_to(ORCH_ROOT)
        if set(rel.parts) & _SCAN_SKIP_PARTS or py_file.name in _SCAN_SKIP_FILES:
            continue
        text = py_file.read_text(encoding="utf-8", errors="ignore")
        for match in _QUOTED_NAME_RE.findall(text):
            if match in seed_names and match not in _ORDINARY_WORDS:
                found.add(match)
    return found


def test_type_uses_parity_with_backend_feature_sets():
    """Fails if type_uses.py and the backend modules that read credential types diverge."""
    import core.credentials.integration_bridges.shopify  # noqa: F401 — registers bridges
    from core.composio import linkedin_image_workaround
    from core.credentials.integration_bridges import _BRIDGES
    from core.llm.manager import _CREDENTIAL_TYPE_BY_PROVIDER
    from modules.tools.execution.setup_card import SETUP_MANIFESTS
    from modules.tools.partner.store import SUPPORTED_V2_CREDENTIAL_TYPES
    from services.dashboards.telemetry.credential_binding import TELEMETRY_TYPES as TELEMETRY_READ
    from services.sandbox.byo_credentials import BYO_DRIVER_CREDENTIAL_TYPES

    seed_names = {t["name"] for t in _load_seed()}

    # 1. Connectors (oauth2_app_connection intentionally excluded until a screen signs it in, PRD-318 §7).
    assert type_uses.CONNECTOR_TYPES == (SUPPORTED_V2_CREDENTIAL_TYPES - {"oauth2_app_connection"})
    assert "oauth2_app_connection" in type_uses.UNOFFERED_EXPLICIT

    # 1b. Guided setup manifests and BYO sandbox drivers (PRD-322 US-102 — no seed_names blind spot).
    guided_and_byo = set(SETUP_MANIFESTS) | set(BYO_DRIVER_CREDENTIAL_TYPES.values())
    assert guided_and_byo <= set(type_uses.EXPLICIT_TYPE_TO_GROUP), (
        f"Guided/BYO types missing from type_uses: {sorted(guided_and_byo - set(type_uses.EXPLICIT_TYPE_TO_GROUP))}"
    )
    assert guided_and_byo <= seed_names, (
        f"Guided/BYO types missing from credential_types_seed.json: {sorted(guided_and_byo - seed_names)}"
    )

    # 2. Telemetry datasources.
    assert type_uses.TELEMETRY_TYPES == TELEMETRY_READ

    # 3. Model keys: exact intersection of manager.py's provider->type map and seeded types.
    expected_model_types = set(_CREDENTIAL_TYPE_BY_PROVIDER.values()) & seed_names
    assert type_uses.MODEL_TYPES == expected_model_types

    # 4. Shops and social: ALL active registered bridges (excluding deprecated shopifyApi) + LinkedIn workaround.
    active_bridges = {name for name in _BRIDGES if name != "shopifyApi"}
    linkedin_type = linkedin_image_workaround.CREDENTIAL_TYPE_NAME
    assert type_uses.SHOPS_AND_SOCIAL_TYPES == (active_bridges | {linkedin_type})

    # 5. Every explicitly named type in type_uses exists in the seed.
    missing = (set(type_uses.EXPLICIT_TYPE_TO_GROUP) | type_uses.UNOFFERED_EXPLICIT) - seed_names
    assert missing == set(), f"type_uses names types absent from seed: {sorted(missing)}"

    # 6. Full runtime source scan: any seed type referenced in runtime code must be mapped in type_uses.
    referenced = _scan_backend_referenced_type_names(seed_names)
    mapped = set(type_uses.EXPLICIT_TYPE_TO_GROUP) | type_uses.UNOFFERED_EXPLICIT
    unmapped = referenced - mapped
    assert unmapped == set(), f"Runtime code references credential type(s) not in type_uses.py: {sorted(unmapped)}"


def test_every_ssh_type_has_fields_the_ssh_tool_reads():
    """Every type under SSH carries host, username, and password or private key."""
    by_name = {t["name"]: t for t in _load_seed()}
    for ssh_name in sorted(type_uses.SSH_TYPES):
        assert ssh_name in by_name, f"SSH type {ssh_name!r} missing from seed"
        fields = type_uses.schema_field_names(by_name[ssh_name]["schema_definition"])
        assert type_uses.SSH_REQUIRED_HOST_FIELDS <= fields, f"{ssh_name} missing host/username: {fields}"
        assert fields & type_uses.SSH_AUTH_FIELDS, f"{ssh_name} missing password/private_key: {fields}"


def test_exec_shell_reads_sftp_private_key_field(monkeypatch):
    """exec_shell._resolve_stored_ssh_credential accepts sftp's camelCase privateKey."""
    from core.credentials import service as cred_service
    from modules.tools.execution.exec_shell import _resolve_stored_ssh_credential

    ws_id = uuid.uuid4()

    class _FakeStore:
        def __init__(self, _db):
            pass

        def get_credential(self, cid):
            return SimpleNamespace(id=cid, workspace_id=ws_id)

        def get_decrypted_credential(self, _cid, service_name=None):
            return {
                "host": "bastion.example.com",
                "port": 22,
                "username": "ops",
                "privateKey": "-----BEGIN OPENSSH PRIVATE KEY-----\nTEST\n-----END OPENSSH PRIVATE KEY-----",
            }

    monkeypatch.setattr(cred_service, "CredentialStore", _FakeStore)
    fields, err = _resolve_stored_ssh_credential(SimpleNamespace(db=None), ws_id, 99, "ssh_execute")
    assert err is None
    assert fields is not None
    assert fields["host"] == "bastion.example.com"
    assert fields["username"] == "ops"
    assert "BEGIN OPENSSH PRIVATE KEY" in fields["private_key"]


def _offered_map(seed: list[dict], *, include_model_keys: bool) -> dict[str, str]:
    out: dict[str, str] = {}
    for row in seed:
        group = type_uses.use_group_for_type(
            row["name"], row["schema_definition"], include_model_keys=include_model_keys,
        )
        if group is not None:
            out[row["name"]] = group[0]
    return out


def test_seed_split_hides_unused_types_and_gates_models_by_workspace():
    seed = _load_seed()
    assert len(seed) >= 425
    offered_install = _offered_map(seed, include_model_keys=True)
    offered_member = _offered_map(seed, include_model_keys=False)

    assert all(offered_install.get(m) == "models" and m not in offered_member for m in type_uses.MODEL_TYPES)
    hidden = ("oauth2_app_connection", "mtls_client_cert", "aws_iam_workload_identity", "slack_api", "slackApi", "stripeApi", "gmailOAuth2")
    assert all(h not in offered_install and h not in offered_member for h in hidden)
    assert len(seed) - len(offered_install) >= 360
    assert all(row.get("is_active", True) for row in seed)


def test_seed_explicit_groups_match_expected_labels():
    offered_member = _offered_map(_load_seed(), include_model_keys=False)
    expected_groups = (
        (type_uses.SSH_TYPES, "ssh"),
        (type_uses.DATABASE_TYPES, "databases"),
        (type_uses.TELEMETRY_TYPES, "telemetry"),
        (type_uses.CONNECTOR_TYPES, "connectors"),
        (type_uses.SHOPS_AND_SOCIAL_TYPES, "shops_and_social"),
    )
    for names, group_key in expected_groups:
        assert all(offered_member[n] == group_key for n in names)


def test_api_list_credential_types_annotates_use_groups_and_keeps_all_types_readable(monkeypatch):
    from api.credentials import list_credential_types

    install_ws = uuid.uuid4()
    other_ws = uuid.uuid4()
    now = datetime.now(timezone.utc)
    fake_rows = [
        SimpleNamespace(
            id=1, name="postgres_credentials", display_name="PostgreSQL", category="database",
            icon=None, logo=None, description=None, schema_definition=[{"name": "host", "type": "string"}],
            test_endpoint=None, documentation_url=None, is_system=True, is_active=True, created_at=now, updated_at=now,
        ),
        SimpleNamespace(
            id=2, name="openai_api", display_name="OpenAI", category="ai",
            icon=None, logo=None, description=None, schema_definition=[{"name": "api_key", "type": "password"}],
            test_endpoint=None, documentation_url=None, is_system=True, is_active=True, created_at=now, updated_at=now,
        ),
        SimpleNamespace(
            id=3, name="stripeApi", display_name="Stripe", category="payment",
            icon=None, logo=None, description=None, schema_definition=[{"name": "secretKey", "type": "password"}],
            test_endpoint=None, documentation_url=None, is_system=False, is_active=True, created_at=now, updated_at=now,
        ),
    ]
    fake_store = SimpleNamespace(list_credential_types=lambda category=None, active_only=True: fake_rows)
    monkeypatch.setattr(type_uses, "install_workspace_id", lambda: install_ws)

    member_resp = asyncio.run(
        list_credential_types(category=None, active_only=True, addable_only=False, ctx=SimpleNamespace(workspace_id=other_ws), store=fake_store)
    )
    by_name = {r.name: r for r in member_resp}
    assert set(by_name) == {"postgres_credentials", "openai_api", "stripeApi"}
    assert by_name["postgres_credentials"].offer_in_add is True
    assert by_name["postgres_credentials"].use_group == "databases"
    assert by_name["openai_api"].offer_in_add is False
    assert by_name["stripeApi"].offer_in_add is False

    install_resp = asyncio.run(
        list_credential_types(category=None, active_only=True, addable_only=True, ctx=SimpleNamespace(workspace_id=install_ws), store=fake_store)
    )
    install_by_name = {r.name: r for r in install_resp}
    assert set(install_by_name) == {"postgres_credentials", "openai_api"}
    assert install_by_name["openai_api"].use_group == "models"
    assert install_by_name["openai_api"].offer_in_add is True
