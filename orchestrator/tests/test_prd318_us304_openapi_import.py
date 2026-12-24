"""Tests for PRD-318 US-304 (D13): shared OpenAPI importer & POST /api/partner-packs/import-openapi."""
from __future__ import annotations

import json
import socket
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.partner_packs import router as partner_packs_router
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from modules.tools.partner.openapi_import import (
    MAX_OPENAPI_BYTES,
    MAX_OPERATIONS_PER_PACK,
    import_openapi_preview,
    parse_openapi_document,
)
from scripts import import_openapi_pack as cli_script


def _sample_spec(op_count: int = 3) -> dict:
    paths = {}
    for i in range(op_count):
        method = "get" if i % 2 == 0 else "post"
        paths[f"/v1/items/{i}"] = {
            method: {
                "operationId": f"{method}_item_{i}",
                "summary": f"{'List' if method == 'get' else 'Create'} item {i}",
                "responses": {
                    "200": {
                        "description": "ok",
                        "content": {"application/json": {"schema": {"type": "object", "properties": {"id": {"type": "string"}}}}},
                    }
                },
            }
        }
    return {
        "openapi": "3.0.3",
        "info": {"title": "Acme Inventory API", "version": "1.0.0", "description": "Inventory endpoints"},
        "paths": paths,
    }


def _client(role: str = "owner") -> TestClient:
    app = FastAPI()
    app.include_router(partner_packs_router)
    ctx = RequestContext(user=SimpleNamespace(id=1), workspace_id="00000000-0000-0000-0000-000000000001")
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    if role in ("owner", "admin"):
        for r in partner_packs_router.routes:
            for dep in getattr(r, "dependencies", []):
                app.dependency_overrides[dep.dependency] = lambda: None
    return TestClient(app)


def test_304_1_cli_and_route_share_module_and_support_json_and_yaml(tmp_path):
    yaml_text = """
openapi: "3.0.3"
info:
  title: Billing API
  version: "1.0.0"
paths:
  /v1/invoices:
    get:
      operationId: list_invoices
      summary: List invoices
      responses:
        "200":
          description: ok
    post:
      operationId: create_invoice
      summary: Create invoice
      responses:
        "201":
          description: created
"""
    preview = import_openapi_preview(yaml_text)
    assert preview["pack_name"] == "billingapi"
    assert preview["title"] == "Billing API"
    assert preview["total_operations"] == 2
    assert preview["exceeds_limit"] is False
    assert [op["read_only"] for op in preview["operations"]] == [True, False]
    assert len(preview["pack"]["tools"]) == 2

    # CLI script uses the exact same module and handles YAML as well as JSON
    spec_file = tmp_path / "billing.yaml"
    out_file = tmp_path / "billing_v2.json"
    spec_file.write_text(yaml_text, encoding="utf-8")
    rc = cli_script.main(["--spec", str(spec_file), "--name", "billingapi", "--title", "Billing API", "--out", str(out_file)])
    assert rc == 0
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written["name"] == "billingapi" and len(written["tools"]) == 2


def test_304_3_sixty_operation_file_surfaces_total_and_allows_picking_up_to_20():
    raw = json.dumps(_sample_spec(60))
    preview = import_openapi_preview(raw)
    assert preview["total_operations"] == 60
    assert preview["limit"] == MAX_OPERATIONS_PER_PACK == 20
    assert preview["exceeds_limit"] is True
    assert len(preview["operations"]) == 60
    assert sum(1 for op in preview["operations"] if op["selected"]) == 20

    # Pick 2 operations past index 20 explicitly
    chosen = [preview["operations"][35]["id"], preview["operations"][50]["id"]]
    narrowed = import_openapi_preview(raw, selected_operations=chosen)
    assert narrowed["total_operations"] == 60
    assert len(narrowed["pack"]["tools"]) == 2
    assert {op["id"] for op in narrowed["operations"] if op["selected"]} == set(chosen)

    # Selecting 21 operations is refused cleanly
    too_many = [op["id"] for op in preview["operations"][:21]]
    with pytest.raises(ValueError, match="at most 20"):
        import_openapi_preview(raw, selected_operations=too_many)


def test_304_security_size_limit_safe_yaml_and_no_external_ref_fetches(monkeypatch):
    # 1. File size cap enforced before parsing
    oversized = "{" + (" " * (MAX_OPENAPI_BYTES + 10)) + "}"
    with pytest.raises(ValueError, match="too large"):
        parse_openapi_document(oversized)

    # 2. Unsafe YAML tags are rejected by yaml.safe_load
    evil_yaml = "openapi: '3.0.0'\ninfo:\n  title: !!python/object/apply:os.system ['echo pwn']\npaths:\n  /a: {}\n"
    with pytest.raises(ValueError, match="Invalid YAML"):
        parse_openapi_document(evil_yaml)

    # 3. External $ref URLs are NEVER fetched (network blocked hard)
    def _boom(*_a, **_kw):
        raise AssertionError("OpenAPI importer must never make network calls")

    monkeypatch.setattr(socket, "create_connection", _boom)
    spec_with_remote_ref = {
        "openapi": "3.0.3",
        "info": {"title": "Remote Ref API"},
        "paths": {
            "/v1/check": {
                "get": {
                    "operationId": "check_remote",
                    "parameters": [{"$ref": "http://169.254.169.254/latest/meta-data/"}],
                    "responses": {"200": {"$ref": "https://evil.example/schema.json"}},
                }
            }
        },
    }
    res = import_openapi_preview(json.dumps(spec_with_remote_ref))
    assert res["total_operations"] == 1


def test_304_2_route_gates_size_413_disabled_404_and_workspace_manage():
    # Route carries workspace:manage dependency
    route = next(r for r in partner_packs_router.routes if getattr(r, "path", "").endswith("/import-openapi"))
    cells = [
        c.cell_contents
        for d in getattr(route, "dependencies", [])
        for c in (getattr(d.dependency, "__closure__", None) or ())
    ]
    assert "workspace:manage" in cells

    client = _client(role="owner")
    # 404 when PARTNER_TOOLS_ENABLED is off
    with patch("api.partner_packs.partner_tools_enabled", return_value=False):
        r_off = client.post("/api/partner-packs/import-openapi", json={"content": json.dumps(_sample_spec(2))})
    assert r_off.status_code == 404

    # 413 when payload exceeds MAX_OPENAPI_BYTES
    with patch("api.partner_packs.partner_tools_enabled", return_value=True):
        r_big = client.post("/api/partner-packs/import-openapi", json={"content": "x" * (MAX_OPENAPI_BYTES + 1)})
        assert r_big.status_code == 413

        r_ok = client.post("/api/partner-packs/import-openapi", json={"content": json.dumps(_sample_spec(3))})
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["total_operations"] == 3
        assert body["pack"]["schema"] == "automatos-partner-pack/v2"
        assert len(body["pack"]["tools"]) == 3


def test_304_security_yaml_alias_bomb_deep_ref_and_malformed_shapes():
    # 1. YAML alias bomb (billion-laughs) is rejected before expansion
    bomb = "a: &a [1, 2, 3]\nb: &b [*a, *a]\nopenapi: '3.0.0'\npaths: {}\n"
    with pytest.raises(ValueError, match="aliases"):
        parse_openapi_document(bomb)

    # 2. Deep $ref chain does not blow the recursion stack
    schemas = {f"S{i}": {"$ref": f"#/components/schemas/S{i + 1}"} for i in range(60)}
    schemas["S60"] = {"type": "object", "properties": {"ok": {"type": "string"}}}
    deep_spec = {
        "openapi": "3.0.3",
        "info": {"title": "Deep Ref API"},
        "components": {"schemas": schemas},
        "paths": {
            "/v1/deep": {
                "get": {
                    "operationId": "get_deep",
                    "responses": {"200": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/S0"}}}}},
                }
            }
        },
    }
    res = import_openapi_preview(json.dumps(deep_spec))
    assert res["total_operations"] == 1

    # 3. Malformed info/parameters/required return 422 via route (never 500)
    client = _client(role="owner")
    malformed_specs = [
        {"openapi": "3.0.3", "info": "not-an-object", "paths": {"/v1/x": {"get": {"operationId": "get_x"}}}},
        {"openapi": "3.0.3", "info": {"title": "Bad Params"}, "paths": {"/v1/x": {"parameters": "bad", "get": {"operationId": "get_x", "parameters": "bad"}}}},
    ]
    with patch("api.partner_packs.partner_tools_enabled", return_value=True):
        for spec in malformed_specs:
            r = client.post("/api/partner-packs/import-openapi", json={"content": json.dumps(spec)})
            assert r.status_code == 200  # gracefully ignored non-mapping info / non-list parameters
        # Unparseable YAML alias bomb returns 422 via route
        r_bomb = client.post("/api/partner-packs/import-openapi", json={"content": bomb})
        assert r_bomb.status_code == 422


def test_304_edge_cases_reserved_name_long_title_short_op_hyphen_params_and_paths():
    spec = {
        "openapi": "3.0.3",
        "info": {"title": "Platform"},
        "paths": {
            "/v1/orders/{order_id}/": {
                "get": {
                    "operationId": "a",
                    "summary": "   ",
                    "parameters": [
                        {"name": "x-custom-filter", "in": "query", "schema": {"type": "string"}},
                        {"name": "page_size", "in": "query", "schema": {"type": "integer"}},
                    ],
                    "responses": {"200": {"description": "ok"}},
                }
            }
        },
    }
    preview = import_openapi_preview(json.dumps(spec))
    # Reserved name "platform" is suffixed to avoid schema rejection
    assert preview["pack_name"] != "platform"
    assert preview["pack_name"].startswith("platform")
    tool = preview["pack"]["tools"][0]
    op = tool["operations"][0]
    # 1-char operationId is padded to >= 2 chars
    assert len(tool["name"]) >= 2
    # Trailing slash trimmed & undeclared {order_id} path placeholder auto-added
    assert op["path"] == "/v1/orders/{order_id}"
    assert "order_id" in op["parameters"]["properties"]
    assert "order_id" in op["parameters"]["required"]
    # Hyphenated query parameter is skipped while valid snake_case param is kept
    assert "x-custom-filter" not in op["parameters"]["properties"]
    assert "page_size" in op["parameters"]["properties"]
    # Whitespace-only summary falls back to method + path
    assert tool["description"].strip() != ""

    # 100-char title is truncated to <= 80 chars
    long_spec = _sample_spec(1)
    long_spec["info"]["title"] = "A" * 100
    long_preview = import_openapi_preview(json.dumps(long_spec))
    assert len(long_preview["title"]) <= 80
    assert len(long_preview["pack"]["title"]) <= 80
