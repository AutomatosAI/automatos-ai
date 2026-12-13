"""EXP-018 (IDEA-044): PDLC Module Factory deterministic compiler & live Core acceptance harness tests."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from api import module_packages as packages_api
from api import module_pages as pages_api
from api import module_records as records_api
from api import modules as modules_api
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_database_url, get_db
from services.module_host import entitlement
from services.module_host.entitlement import ProviderRegistry
from services.module_host.factory_compiler import (
    compile_and_validate_module,
    pack_module_package,
    stamp_manifest,
    upgrade_pages_to_a2ui,
)
from tests import helpers_prd288_w1_modules as h


@pytest.fixture(scope="module")
def engine():
    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _sample_vendor_review_v1_module() -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Minimal 4-socket room module modeled on ``automatos-module new --room`` for ``acme.vendor-review``."""
    records = {
        "format": "automatos-records/v1",
        "types": [
            {
                "name": "case",
                "label": "Vendor Review",
                "title": "title",
                "keys": {"read": "read", "change": "write"},
                "keep_days": 365,
                "fields": [
                    {"name": "title", "label": "Title", "type": "text", "required": True},
                    {"name": "status", "label": "Status", "type": "choice", "choices": ["open", "reviewing", "closed"], "required": True},
                    {"name": "summary", "label": "Summary", "type": "long_text"},
                ],
            },
        ],
        "actions": [
            {"name": "close", "type": "case", "label": "Close review", "confirm": "Close this vendor risk review?",
             "set": {"status": "closed"}},
        ],
    }
    cases_page_v1 = {
        "format": "automatos-page/v1",
        "components": [
            {"id": "root", "component": "Stack", "children": ["title", "list"]},
            {"id": "title", "component": "Heading", "text": "Vendor Reviews"},
            {"id": "list", "component": "RecordList", "type": "case", "columns": ["title", "status"],
             "sort": {"by": "created_at", "order": "desc"}, "open": "case"},
        ],
    }
    case_page_v1 = {
        "format": "automatos-page/v1",
        "components": [
            {"id": "root", "component": "Stack", "children": ["rec", "close_btn"]},
            {"id": "rec", "component": "Record", "type": "case", "fields": ["title", "status", "summary"]},
            {"id": "close_btn", "component": "Button", "label": "Close review", "action": "close"},
        ],
    }
    lead_skill = (
        "---\nname: vendor-review-lead\ndescription: Coordinates vendor risk reviews.\nagents:\n  - auto\n---\n\n"
        "# Vendor Review Lead\nGuide structured vendor security and privacy reviews.\n"
    )
    rooms = {
        "format": "automatos-room-kinds/v1",
        "kinds": [
            {"name": "vendor-review", "label": "Vendor Review Room", "auto": True, "agents": []},
        ],
    }
    files = {
        "parts/records.json": json.dumps(records, indent=2) + "\n",
        "parts/pages/cases.json": json.dumps(cases_page_v1, indent=2) + "\n",
        "parts/pages/case.json": json.dumps(case_page_v1, indent=2) + "\n",
        "parts/crew/lead/SKILL.md": lead_skill,
        "parts/rooms.json": json.dumps(rooms, indent=2) + "\n",
    }
    manifest = {
        "bundle": 1,
        "type": "module",
        "externalId": "a1b2c3d4e5f60718293a4b5c6d7e8f90",
        "version": "0.1.0",
        "name": "Vendor Review",
        "description": "Structured third-party vendor security and DPIA review workspace.",
        "category": "governance",
        "icon": "shield",
        "tags": ["vendor", "risk"],
        "publisher": {"name": "Acme Risk Ops"},
        "module": {
            "schema": "automatos-module/v1",
            "id": "acme.vendor-review",
            "needs": {"core": ">=0.16.0", "modules": [], "optional": []},
            "parts": [
                {"socket": "records", "form": "data", "files": [{"path": "parts/records.json", "sha256": ""}]},
                {
                    "socket": "screens",
                    "form": "data",
                    "files": [
                        {"path": "parts/pages/cases.json", "sha256": ""},
                        {"path": "parts/pages/case.json", "sha256": ""},
                    ],
                    "pages": [
                        {"id": "cases", "path": "", "label": "Vendor Reviews", "menu": True, "document": "parts/pages/cases.json"},
                        {"id": "case", "path": "case", "label": "Vendor Review", "menu": False, "document": "parts/pages/case.json"},
                    ],
                },
                {"socket": "marketplace-item", "form": "data", "files": [{"path": "parts/crew/lead/SKILL.md", "sha256": ""}]},
                {"socket": "rooms", "form": "data", "files": [{"path": "parts/rooms.json", "sha256": ""}]},
            ],
            "permissions": [
                "acme.vendor-review:read",
                "acme.vendor-review:write",
                "acme.vendor-review:manage",
            ],
            "scopes": [],
        },
    }
    return stamp_manifest(manifest, files), files


def test_compiler_blocks_placeholders_and_legacy_v1_then_passes_native_a2ui():
    manifest, files = _sample_vendor_review_v1_module()

    # 1. Placeholder refusal
    dirty_manifest = {**manifest, "description": "FILL IN: describe this module"}
    dirty = compile_and_validate_module(dirty_manifest, files, check_a2ui_library=False)
    assert not dirty.ok and any("FILL IN:" in err for err in dirty.errors)

    # 2. Legacy automatos-page/v1 refusal before A2UI upgrade
    legacy = compile_and_validate_module(manifest, files, check_a2ui_library=False)
    assert not legacy.ok and any("not native A2UI 1.0" in err for err in legacy.errors)

    # 3. Upgrade to native A2UI 1.0, restamp, and compile cleanly with a2ui-core library check
    a2ui_manifest, a2ui_files = upgrade_pages_to_a2ui(manifest, files)
    use_lib = bool(os.environ.get("EXP018_CHECK_A2UI_LIB"))
    report = compile_and_validate_module(a2ui_manifest, a2ui_files, check_a2ui_library=use_lib)
    assert report.ok, report.errors
    assert report.module_id == "acme.vendor-review"
    assert report.page_count == 2 and report.native_a2ui_pages == 2
    assert report.record_types == ["case"]
    assert report.skill_files == ["parts/crew/lead/SKILL.md"]
    assert report.room_kind_files == ["parts/rooms.json"]

    pkg = pack_module_package(a2ui_manifest, a2ui_files, check_a2ui_library=use_lib)
    assert pkg["manifest"]["module"]["id"] == "acme.vendor-review"


def test_packed_module_from_module_kit_passes_live_core_acceptance(new_session, monkeypatch):
    pkg_path = os.environ.get("EXP018_PACKED_MODULE_JSON")
    if not pkg_path:
        pytest.skip("Set EXP018_PACKED_MODULE_JSON to run live module-kit -> Core acceptance test.")

    pkg = json.loads(Path(pkg_path).read_text(encoding="utf-8"))
    report = compile_and_validate_module(pkg["manifest"], pkg["files"], check_a2ui_library=True)
    assert report.ok, report.errors

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    s = new_session()
    ws = h.workspace(s)
    owner_ctx, owner_uid = h.member(s, ws, "owner")
    operator_ctx = h.operator(s, ws)
    op_uid = operator_ctx.user.raw_claims["user_id"]
    s.close()

    def client_for(ctx) -> TestClient:
        app = FastAPI()
        for router in (modules_api.router, packages_api.router, pages_api.router, records_api.router):
            app.include_router(router)

        def committed():
            db = new_session()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = committed
        app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
        app.dependency_overrides[records_api.READ_CALLER] = lambda: ctx
        app.dependency_overrides[records_api.WRITE_CALLER] = lambda: ctx
        return TestClient(app)

    mod_id = pkg["manifest"]["module"]["id"]
    try:
        op_client = client_for(operator_ctx)
        owner_client = client_for(owner_ctx)

        r_add = op_client.put(f"/api/modules/{mod_id}/package", json=pkg)
        assert r_add.status_code in (200, 201), r_add.text

        r_on = owner_client.post(f"/api/modules/{mod_id}/on", json={"scopes": []})
        assert r_on.status_code == 200, r_on.text

        r_page = owner_client.get(f"/api/modules/{mod_id}/pages/cases")
        assert r_page.status_code == 200, r_page.text
        page_doc = r_page.json()["document"]
        assert page_doc["version"] == "1.0" and "createSurface" in page_doc

        r_create = owner_client.post(
            f"/api/modules/{mod_id}/records/case",
            json={"data": {"title": "Stripe DPIA Review", "status": "open", "summary": "Annual sub-processor check"}},
        )
        assert r_create.status_code in (200, 201), r_create.text
        rec_id = r_create.json()["id"]

        r_list = owner_client.get(f"/api/modules/{mod_id}/records/case")
        assert r_list.status_code == 200 and any(row["id"] == rec_id for row in r_list.json()["records"])

        r_off = owner_client.post(f"/api/modules/{mod_id}/off")
        assert r_off.status_code == 200, r_off.text

        r_del = op_client.delete(f"/api/modules/{mod_id}/package")
        assert r_del.status_code in (200, 204), r_del.text
    finally:
        sw = new_session.sweep()
        for tbl in ("module_records", "audit_logs", "workspace_modules", "skills", "workspace_members"):
            sw.execute(text(f"DELETE FROM {tbl} WHERE workspace_id = :ws"), {"ws": str(ws)})  # noqa: S608
        sw.execute(text("DELETE FROM module_packages WHERE module_id = :mid"), {"mid": mod_id})
        sw.execute(text("DELETE FROM workspaces WHERE id = :ws"), {"ws": str(ws)})
        sw.execute(text("DELETE FROM users WHERE id = ANY(:ids)"), {"ids": [owner_uid, op_uid]})
        sw.commit()
        sw.close()
        eng.dispose()
