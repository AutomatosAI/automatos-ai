"""PRD-318 US-204 backend verification:
- 204.3: GET /api/v1/auth/me exposes step_up_max_age_minutes and step_up_expires_at on session.
- 204.6: shopifyAccessTokenApi makes appSecretKey optional in schema override (so shpat_ tokens save without it),
         while non-shpat_ tokens still require it in the bridge.
- 204.7: aws_bedrock_api auth_method and aws_region use typeOptions.options, and EVERY type=='options' field
         across the entire credential_types_seed.json (and after with_overrides) has non-empty typeOptions.options.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from api.auth_web import _who
from config import config
from core.seeds.credential_type_overrides import (
    SHOPIFY_ACCESS_TOKEN_API,
    with_overrides,
)

SEED_PATH = Path(__file__).resolve().parent.parent / "core" / "database" / "credential_types_seed.json"


def test_auth_me_exposes_step_up_max_age_and_expiry():
    """204.3: GET /api/v1/auth/me returns step_up_max_age_minutes and step_up_expires_at."""
    person = SimpleNamespace(id=42, email="admin@example.com", name="Admin")
    auth_time = datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc)

    with patch("api.auth_web.person_resolver.by_user_pk", return_value=42), \
         patch("api.auth_web.person_resolver.workspaces_of", return_value=[]), \
         patch("api.auth_web.stored_system_role", return_value="admin"), \
         patch.object(config, "STEP_UP_MAX_AGE_MINUTES", 15):
        body = _who(db=None, person=person, auth_time=auth_time)

    sess = body["session"]
    assert sess["auth_time"] == "2026-12-23T12:00:00+00:00"
    assert sess["step_up_max_age_minutes"] == 15
    expected_expiry = (auth_time + timedelta(minutes=15)).isoformat()
    assert sess["step_up_expires_at"] == expected_expiry


def test_auth_me_handles_missing_auth_time_gracefully():
    """204.3: When auth_time is None, step_up_max_age_minutes is still returned and expiry is None."""
    person = SimpleNamespace(id=7, email="u@example.com", name="User")

    with patch("api.auth_web.person_resolver.by_user_pk", return_value=7), \
         patch("api.auth_web.person_resolver.workspaces_of", return_value=[]), \
         patch("api.auth_web.stored_system_role", return_value="user"), \
         patch.object(config, "STEP_UP_MAX_AGE_MINUTES", 10):
        body = _who(db=None, person=person, auth_time=None)

    sess = body["session"]
    assert sess["auth_time"] is None
    assert sess["step_up_max_age_minutes"] == 10
    assert sess["step_up_expires_at"] is None


def test_shopify_access_token_override_makes_app_secret_optional():
    """204.6: shopifyAccessTokenApi schema override requires shopSubdomain + accessToken, not appSecretKey."""
    seed = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    raw = next(entry for entry in seed if entry["name"] == SHOPIFY_ACCESS_TOKEN_API)
    overridden = with_overrides(raw)
    schema = overridden["schema_definition"]
    assert isinstance(schema, dict)
    assert "shopSubdomain" in schema["required"]
    assert "accessToken" in schema["required"]
    assert "appSecretKey" not in schema["required"]
    assert "appSecretKey" in schema["properties"]


def test_all_options_fields_in_credential_seed_have_non_empty_type_options():
    """204.7: Every type == 'options' field in the seed (and after overrides) has non-empty typeOptions.options."""
    seed = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    bedrock_fields = {}
    bad_fields = []

    for entry in seed:
        for variant in (entry, with_overrides(entry)):
            sd = variant.get("schema_definition")
            if not isinstance(sd, list):
                continue
            for field in sd:
                if not isinstance(field, dict) or field.get("type") != "options":
                    continue
                opts = (field.get("typeOptions") or {}).get("options")
                if not isinstance(opts, list) or len(opts) == 0:
                    bad_fields.append((variant["name"], field.get("name")))
                if variant["name"] == "aws_bedrock_api":
                    bedrock_fields[field["name"]] = opts

    assert bad_fields == [], f"Options fields missing non-empty typeOptions.options: {bad_fields}"
    assert set(bedrock_fields.keys()) == {"auth_method", "aws_region"}
    assert [o["value"] for o in bedrock_fields["auth_method"]] == ["api_key", "iam"]
    assert any(o["value"] == "us-east-1" for o in bedrock_fields["aws_region"])
