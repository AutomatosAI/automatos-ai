"""PRD-326: PDLC Studio entry & section sub-entries in ``GET /api/menu``."""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import config as config_module
from config import config
from core.auth.dependencies import RequestContext, UserContext
from core.database.database import SessionLocal
from core.models.workspaces import Workspace
from services.core_menu import document
from services.core_menu.entries import PDLC_HREF, PDLC_ID

TIERS = {"business": {"display_name": "Business", "families": {"nl2sql": True, "team": True}}}


def _ctx(ws_id: uuid.UUID) -> RequestContext:
    user = UserContext(id="u-pdlc", email="dave@example.test", system_role="super_admin", clerk_user_id="clerk_pdlc")
    return RequestContext(workspace_id=ws_id, user=user, auth_type="clerk")


class _StubDb:
    def __init__(self, settings: dict) -> None:
        self._settings = settings

    def get(self, model, workspace_id):
        assert model is Workspace
        return SimpleNamespace(id=workspace_id, plan="business", settings=self._settings)


def test_pdlc_menu_entry_and_sub_entries_stub_db(monkeypatch):
    ws_id = uuid.uuid4()
    monkeypatch.setattr(config_module, "PLAN_TIERS", TIERS)
    monkeypatch.setattr(document, "visible_modules", lambda db, ctx: ())
    monkeypatch.setattr(config, "ROOMS_ENABLED", False)
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", False)
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")

    menu_off = document.build_menu(_StubDb({}), _ctx(ws_id))
    ops_off = next(s for s in menu_off["sections"] if s["id"] == "operations")["entries"]
    assert all(e["id"] != PDLC_ID for e in ops_off)

    menu_on = document.build_menu(_StubDb({"pdlc_enabled": True}), _ctx(ws_id))
    ops_on = next(s for s in menu_on["sections"] if s["id"] == "operations")["entries"]
    pdlc = next(e for e in ops_on if e["id"] == PDLC_ID)
    assert pdlc["label"] == "PDLC"
    assert pdlc["href"] == PDLC_HREF
    assert pdlc["icon"] == "git-pull-request"
    assert pdlc["match"] == ["/pdlc"]
    assert pdlc["description"] == "Check your apps' changes before they go out"
    assert [(c["id"], c["label"], c["href"]) for c in pdlc["children"]] == [
        ("pdlc/apps", "Apps", "/pdlc"),
        ("pdlc/targets", "Hosting", "/pdlc/targets"),
        ("pdlc/reviews", "Reviews", "/pdlc/reviews"),
        ("pdlc/compound", "Lessons", "/pdlc/compound"),
        ("pdlc/trajectories", "Trajectories", "/pdlc/trajectories"),
    ]
    assert pdlc["children"][0]["match"] == [
        "/pdlc", "/pdlc/connect", "/pdlc/check", "/pdlc/build", "/pdlc/apps", "/pdlc/changes", "/pdlc/settings"]
    assert [c["match"] for c in pdlc["children"][1:]] == [["/pdlc/targets"], ["/pdlc/reviews"], ["/pdlc/compound"], ["/pdlc/trajectories"]]


def test_pdlc_menu_entry_real_db_follows_is_pdlc_enabled(monkeypatch):
    monkeypatch.setattr(document, "visible_modules", lambda db, ctx: ())
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    with SessionLocal() as db:
        ws_on = Workspace(id=uuid.uuid4(), name="PDLC Local", slug=f"pdlc-menu-on-{uuid.uuid4().hex[:8]}", settings={})
        ws_off = Workspace(
            id=uuid.uuid4(), name="PDLC Off", slug=f"pdlc-menu-off-{uuid.uuid4().hex[:8]}", settings={"pdlc_enabled": False},
        )
        db.add_all([ws_on, ws_off])
        db.flush()

        m_on = document.build_menu(db, _ctx(ws_on.id))
        ops_on = next(s for s in m_on["sections"] if s["id"] == "operations")["entries"]
        assert any(e["id"] == PDLC_ID for e in ops_on)

        m_off = document.build_menu(db, _ctx(ws_off.id))
        ops_off = next(s for s in m_off["sections"] if s["id"] == "operations")["entries"]
        assert all(e["id"] != PDLC_ID for e in ops_off)
        db.rollback()
