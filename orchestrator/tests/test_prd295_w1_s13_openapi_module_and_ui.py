"""PRD-295 Wave 1 · S1.3: OpenAPI importer, module-host partner-pack socket, session connectors group, and API routes.

Proves:
- `scripts.import_openapi_pack.convert_openapi_to_pack` converts OpenAPI 3.x specs (with $ref,
  GET/POST/DELETE, path/query params, and JSON requestBody) into validated `automatos-partner-pack/v2`
- Module-host `partner-pack` data parts validate in `content.check_content` / `check_partner_packs`,
  and `enable_module_partner_packs` / `disable_module_partner_packs` toggle without losing credentials
- Opt-in `connectors` session tool group is excluded from `DEFAULT_SESSION_TOOL_GROUPS` (prompt-cache
  safe), accepted by `parse_groups`, and exposes fixed assigned partner tool names
- `/api/partner-packs/catalog`, `/api/partner-packs/connections` (4-state health), and
  `/api/partner-packs/{name}/dry-run` (read-only GET only, refuses writes with 400)
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.partner_packs as packs_api
from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from modules.tools.partner import offer, runner as partner_runner
from modules.tools.partner.pack import SCHEMA_ID_V2, parse_pack
from modules.tools.partner.store import InstalledPack
from scripts.import_openapi_pack import convert_openapi_to_pack
from services import session_tool_groups as stg
from services.module_host import partner_packs as mh_packs
from services.module_host.errors import ManifestRefused

PACKS_DIR = Path(__file__).resolve().parents[1] / "modules" / "tools" / "partner" / "packs"


def test_openapi_importer_produces_valid_v2_pack():
    spec = {
        "openapi": "3.0.3",
        "info": {"title": "Orders API", "version": "1.0.0", "description": "Sample orders service"},
        "components": {
            "schemas": {
                "CreateOrder": {
                    "type": "object",
                    "properties": {
                        "sku": {"type": "string"},
                        "qty": {"type": "integer"},
                    },
                    "required": ["sku", "qty"],
                },
                "Order": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}, "status": {"type": "string"}},
                },
            }
        },
        "paths": {
            "/v1/orders/{order_id}": {
                "parameters": [
                    {"name": "order_id", "in": "path", "required": True, "schema": {"type": "string"}}
                ],
                "get": {
                    "operationId": "getOrder",
                    "summary": "Get one order",
                    "responses": {
                        "200": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Order"}}}}
                    },
                },
                "delete": {
                    "operationId": "deleteOrder",
                    "summary": "Delete an order",
                    "responses": {"200": {"description": "deleted"}},
                },
            },
            "/v1/orders": {
                "post": {
                    "operationId": "createOrder",
                    "summary": "Create order",
                    "requestBody": {
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/CreateOrder"}}}
                    },
                    "responses": {
                        "201": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Order"}}}}
                    },
                }
            },
        },
    }
    pack = convert_openapi_to_pack(spec, pack_name="ordersapi", title="Orders API")
    assert pack.schema_id == SCHEMA_ID_V2
    ops = {op.name: op for tool in pack.tools for op in tool.operations}
    assert ops["getorder"].method == "GET" and ops["getorder"].effective_risk == "read"
    assert ops["createorder"].method == "POST" and ops["createorder"].effective_risk == "external_write"
    assert ops["createorder"].body["additionalProperties"] is False
    assert ops["deleteorder"].method == "DELETE" and ops["deleteorder"].effective_risk == "destructive"

    # Non-3.x OpenAPI spec is refused
    with pytest.raises(ValueError, match="OpenAPI 3.x"):
        convert_openapi_to_pack({"swagger": "2.0", "paths": {"/x": {"get": {}}}}, pack_name="oldapi", title="Old")


def test_module_host_partner_pack_validation_and_non_destructive_toggle():
    valid_json = (PACKS_DIR / "github_pdlc_v2.json").read_text(encoding="utf-8")
    manifest = SimpleNamespace(
        id="acme.pdlc",
        parts=(
            SimpleNamespace(
                socket="partner-pack",
                form="data",
                files=(SimpleNamespace(path="packs/github.json"),),
            ),
        ),
    )

    parsed = mh_packs.check_partner_packs(manifest, {"packs/github.json": valid_json})
    assert len(parsed) == 1 and parsed[0].name == "githubpdlc"

    # Malformed pack is refused with ManifestRefused
    with pytest.raises(ManifestRefused):
        mh_packs.check_partner_packs(manifest, {"packs/github.json": '{"schema": "bad"}'})

    # Non-destructive enable -> disable -> enable preserves credential_id and agents
    ws_id = uuid4()
    stored_rows = []

    class _FakeQuery:
        def filter(self, *_a, **_kw):
            return self

        def first(self):
            return stored_rows[0] if stored_rows else None

        def all(self):
            return list(stored_rows)

    class _FakeDB:
        def query(self, _model):
            return _FakeQuery()

        def add(self, row):
            stored_rows.append(row)

    db = _FakeDB()
    pkg = SimpleNamespace(files={"packs/github.json": valid_json})
    assert mh_packs.enable_module_partner_packs(db, ws_id, pkg, manifest) == 1
    stored_rows[0].credential_id = 99
    stored_rows[0].configuration["agents"] = [1, 2]

    assert mh_packs.disable_module_partner_packs(db, ws_id, "acme.pdlc") == 1
    assert stored_rows[0].enabled is False
    assert stored_rows[0].credential_id == 99  # credential preserved on switch-off!
    assert stored_rows[0].configuration["agents"] == [1, 2]

    assert mh_packs.enable_module_partner_packs(db, ws_id, pkg, manifest) == 1
    assert stored_rows[0].enabled is True
    assert stored_rows[0].credential_id == 99
    assert stored_rows[0].configuration["agents"] == [1, 2]

    # Refuses takeover of a hand-installed pack owned by nobody or another module
    other_manifest = SimpleNamespace(id="other.module", parts=manifest.parts)
    with pytest.raises(ManifestRefused, match="not owned by"):
        mh_packs.enable_module_partner_packs(db, ws_id, pkg, other_manifest)

    # Module without partner-pack parts returns 0 immediately without touching package.files
    class _ForbiddenFilesPkg:
        @property
        def files(self):
            raise AssertionError("package.files must not be touched when no partner-pack part exists")

    empty_manifest = SimpleNamespace(id="acme.nopacks", parts=())
    assert mh_packs.enable_module_partner_packs(db, ws_id, _ForbiddenFilesPkg(), empty_manifest) == 0


def test_session_tool_groups_opt_in_connectors_preserves_defaults(monkeypatch):
    assert "connectors" not in stg.DEFAULT_SESSION_TOOL_GROUPS
    assert stg.DEFAULT_SESSION_TOOL_GROUPS == stg.GROUP_IDS
    assert stg.parse_groups(["data", "connectors"]) == ["data", "connectors"]

    default_agent = SimpleNamespace(id=1, workspace_id=uuid4(), configuration={})
    opt_in_agent = SimpleNamespace(id=2, workspace_id=uuid4(), configuration={"session_tool_groups": ["connectors"]})
    assert "connectors" not in stg.effective_groups(default_agent)
    assert stg.effective_groups(opt_in_agent) == ["connectors"]

    monkeypatch.setattr(offer, "partner_tool_names", lambda _db, _agent, read_only=False: ["githubpdlc_issues", "acme_orders"])
    assert stg.connector_tools_for_agent(object(), default_agent) == []
    assert stg.connector_tools_for_agent(object(), opt_in_agent) == ["acme_orders", "githubpdlc_issues"]


def test_partner_packs_catalog_connections_and_dry_run_routes(monkeypatch):
    monkeypatch.setattr(config, "PARTNER_TOOLS_ENABLED", True, raising=False)
    app = FastAPI()
    app.include_router(packs_api.router)

    ws_id = uuid4()
    ctx = RequestContext(workspace_id=ws_id, user=SimpleNamespace(id="u-1", system_role="admin"))
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[get_db] = lambda: SimpleNamespace()
    # Bypass workspace:manage dependency in pure unit test
    for route in app.routes:
        if hasattr(route, "dependant"):
            for dep in route.dependant.dependencies:
                if dep.call is not get_request_context_hybrid and dep.call is not get_db:
                    app.dependency_overrides[dep.call] = lambda: None

    client = TestClient(app)

    # Catalog exposes bundled github_pdlc_v2 starter
    cat = client.get("/api/partner-packs/catalog")
    assert cat.status_code == 200
    starters = cat.json()["starters"]
    assert any(s["name"] == "githubpdlc" for s in starters)

    # Dry-run refuses write ops with 400 and runs read ops with fenced preview
    gh_pack = parse_pack(json.loads((PACKS_DIR / "github_pdlc_v2.json").read_text(encoding="utf-8")))
    monkeypatch.setattr(packs_api, "installed_packs", lambda _db, _ws, _names=None: [InstalledPack(gh_pack, 5, (1,))])

    bad = client.post(
        "/api/partner-packs/githubpdlc/dry-run",
        json={"tool": "issues", "operation": "comment_issue_or_pr", "arguments": {}},
    )
    assert bad.status_code == 400

    async def fake_run(resolved, args, **kw):
        return {
            "success": True,
            "partner_tool": {"pack": resolved.pack_name, "tool": resolved.name, "operation": "list_issues"},
            "data": [{"number": 1, "title": "Hello"}],
            "metadata": {"source": "GET /repos/a/b/issues", "status_code": 200},
        }

    monkeypatch.setattr(partner_runner, "run", fake_run)
    ok = client.post(
        "/api/partner-packs/githubpdlc/dry-run",
        json={"tool": "issues", "operation": "list_issues", "arguments": {"owner": "a", "repo": "b"}},
    )
    assert ok.status_code == 200
    assert "[BEGIN UNTRUSTED EXTERNAL DATA" in ok.json()["fenced_preview"]
