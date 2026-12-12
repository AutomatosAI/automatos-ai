"""PRD-301 US-105 (§4.8) — the Studio look's four routes (``api/themes_studio_look.py``).

The real router runs on a mini FastAPI app over in-memory SQLite, with the REAL workspace-permission gate (only
the caller's role is stubbed, as ``test_prd261_theme_settings.py`` does) and the REAL ``resolve_user_pk``.
Pins: the default state (no workspace look, no locks, nothing of the person's, six presets, the fonts, resolved
look and tokens null); a viewer or editor can't PUT the workspace look and isn't told they may; an owner's look
comes back resolved with its tokens and ``private, no-store``; another workspace and another member see nothing
of it; a member's own look is stored under ``automatos/studio``; a refused look is 422 ``{detail, errors}`` and
writes nothing; a body of the wrong shape is FastAPI's 422; a lock ignores but keeps the person's fields, density
and motion can't be locked; a person's fields are checked layered on the workspace look (a heading font is held to
the resolved heading weight); a read drops a layer that no longer passes; a paired phone reads the resolved look.
"""
from __future__ import annotations

import copy
import os
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

import sqlalchemy as sa  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

import api.themes_studio_look as studio_look_api  # noqa: E402
import core.auth.workspace_permission as permission_mod  # noqa: E402
import core.models  # noqa: E402,F401  (registers every table the FKs name)
from core.auth.dependencies import RequestContext, UserContext  # noqa: E402
from core.auth.device import DEVICE_AUTH_TYPE  # noqa: E402
from core.auth.hybrid import get_request_context_hybrid  # noqa: E402
from core.auth.principal import MOBILE_DEVICE_CLAIM_SOURCE  # noqa: E402
from core.database.database import get_db  # noqa: E402
from core.models.themes import (  # noqa: E402
    ThemeChoice,
    ThemeInstallation,
    ThemeLook,
    ThemeOptIn,
    ThemePackage,
    ThemeRevocation,
    ThemeWorkspaceSettings,
)
from services.themes.studio_look_data import (  # noqa: E402
    FONTS_BY_ID, PRESET_IDS, STUDIO_LOOK_SCHEMA, STUDIO_LOOK_THEME_ID,
)
from tests.helpers_prd301_studio_look import (  # noqa: E402
    PLAIN_COLOURS, PLAIN_FONTS, colours_with_tokens, plain_look, with_tone,
)

WS_A = uuid.uuid4()
WS_B = uuid.uuid4()
OWNER_PK, OTHER_PK = 7, 8
STATE = "/api/themes/studio-look"
RESOLVED = "/api/themes/studio-look/resolved"
MINE = "/api/themes/studio-look/mine"
WORKSPACE = "/api/themes/studio-look/workspace"
GROUPS = ("colours", "fonts", "shape", "density", "motion")
NO_LOCKS = {"colours": False, "fonts": False, "shape": False}
ALL_LOCKS = {"colours": True, "fonts": True, "shape": True}
# The person's own colours: Plain with a darker light-tone accent (still well above every pair's floor).
MY_COLOURS = colours_with_tokens(with_tone(PLAIN_COLOURS, "light", accent="#1e40af"))
# Fredoka ships 600 only: a heading in it passes on a workspace look at 600 and fails on Studio's 500.
ONE_WEIGHT_HEADING = {"fonts": {"heading": "fredoka"}}
TABLES = [m.__table__ for m in (
    ThemePackage, ThemeInstallation, ThemeChoice, ThemeLook, ThemeOptIn, ThemeWorkspaceSettings, ThemeRevocation,
)]
MEMBERS_DDL = (
    "CREATE TABLE workspace_members (id INTEGER PRIMARY KEY, workspace_id CHAR(32) NOT NULL, "
    "user_id INTEGER NOT NULL, role VARCHAR(50), invited_by INTEGER, invited_at DATETIME, "
    "joined_at DATETIME, is_active BOOLEAN)"
)
WORKSPACES_DDL = "CREATE TABLE workspaces (id CHAR(32) PRIMARY KEY, owner_id INTEGER)"


def _ctx(workspace_id=WS_A, clerk="clerk-7"):
    """A signed-in Clerk member of ``workspace_id``."""
    claims = {"sub": clerk}
    return RequestContext(
        workspace_id=workspace_id, user=UserContext(id=clerk, clerk_user_id=clerk, system_role="user", raw_claims=claims),
        auth_type="clerk",
    )


def _device_ctx(workspace_id=WS_A, user_pk=OWNER_PK):
    """A paired phone bound to ``user_pk`` in ``workspace_id`` (PRD-266's device lane)."""
    claims = {"source": MOBILE_DEVICE_CLAIM_SOURCE, "device_id": "phone-1", "user_id": user_pk}
    user = UserContext(id="phone@t.test", email="phone@t.test", raw_claims=claims)
    return RequestContext(workspace_id=workspace_id, user=user, auth_type=DEVICE_AUTH_TYPE)


@pytest.fixture
def api(monkeypatch):
    engine = sa.create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    ThemePackage.metadata.create_all(engine, tables=TABLES)
    with engine.begin() as conn:
        conn.execute(sa.text("CREATE TABLE users (id INTEGER PRIMARY KEY, clerk_user_id TEXT, email TEXT)"))
        conn.execute(sa.text("INSERT INTO users (id, clerk_user_id) VALUES (7, 'clerk-7'), (8, 'clerk-8')"))
        conn.execute(sa.text(MEMBERS_DDL))
        conn.execute(sa.text(WORKSPACES_DDL))
    session = sessionmaker(bind=engine)()
    state = SimpleNamespace(db=session, ctx=_ctx(), role="owner")
    monkeypatch.setattr(permission_mod, "resolve_workspace_role", lambda db, ctx: state.role)
    app = FastAPI()
    app.include_router(studio_look_api.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: state.ctx
    app.dependency_overrides[get_db] = lambda: session
    state.client = TestClient(app)
    try:
        yield state
    finally:
        session.close()
        engine.dispose()


def _get(api, path=STATE):
    resp = api.client.get(path)
    assert resp.status_code == 200, resp.text
    return resp.json()


def _put_workspace(api, look, locks=NO_LOCKS):
    return api.client.put(WORKSPACE, json={"look": look, "locks": locks})


def _put_mine(api, fields, saved=()):
    return api.client.put(MINE, json={"fields": fields, "saved": list(saved)})


def _ok(resp):
    assert resp.status_code == 200, resp.text
    return resp.json()


def _at_weight(weight):
    """The Plain look with its Geist heading at ``weight`` (Geist ships 400, 500 and 600)."""
    return plain_look(fonts={**PLAIN_FONTS, "headingWeight": weight})


def _looks_rows(api):
    api.db.expire_all()
    return api.db.query(ThemeLook).all()


# ---------------------------------------------------------------------------
# The default state
# ---------------------------------------------------------------------------


def test_a_workspace_with_nothing_set_reads_plain_studio(api):
    body = _get(api)
    assert body["workspace"] == {"look": None, "locks": NO_LOCKS}
    assert body["mine"] == {"fields": {}, "saved": []}
    assert [preset["id"] for preset in body["presets"]] == list(PRESET_IDS) and len(body["presets"]) == 6
    assert sorted(font["id"] for font in body["fonts"]) == sorted(FONTS_BY_ID)
    assert body["resolved"]["look"] is None and body["resolved"]["tokens"] is None
    assert body["resolved"]["sources"] == {group: "studio" for group in GROUPS}
    assert body["mayManage"] is True


def test_the_resolved_route_answers_null_tokens_by_default_and_no_store(api):
    resp = api.client.get(RESOLVED)
    assert resp.status_code == 200, resp.text
    assert resp.json() == {
        "schema": STUDIO_LOOK_SCHEMA, "look": None, "sources": {group: "studio" for group in GROUPS}, "tokens": None,
    }
    assert resp.headers["cache-control"] == "private, no-store"


def test_a_caller_with_no_person_is_refused(api):
    api.ctx = _ctx(clerk="clerk-nobody")
    resp = api.client.get(STATE)
    assert resp.status_code == 403
    assert "signed-in person" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# Who may change the workspace look
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("role", ["viewer", "editor"])
def test_a_viewer_or_editor_cannot_put_the_workspace_look(api, role):
    api.role = role
    resp = _put_workspace(api, plain_look())
    assert resp.status_code == 403
    assert _get(api)["mayManage"] is False
    api.db.expire_all()
    assert api.db.get(ThemeWorkspaceSettings, WS_A) is None


@pytest.mark.parametrize("role", ["owner", "admin"])
def test_an_owner_or_admin_sets_the_look_and_it_resolves_with_its_tokens(api, role):
    api.role = role
    look = plain_look()
    body = _ok(_put_workspace(api, look, {"colours": True, "fonts": False, "shape": False}))
    assert body["workspace"] == {"look": look, "locks": {"colours": True, "fonts": False, "shape": False}}
    resp = api.client.get(RESOLVED)
    assert resp.headers["cache-control"] == "private, no-store"
    resolved = resp.json()
    assert resolved["look"] == look
    assert resolved["tokens"] == look["colours"]["tokens"]
    assert resolved["sources"] == {group: "workspace" for group in GROUPS}


def test_a_null_workspace_look_puts_the_workspace_back_on_studio(api):
    _ok(_put_workspace(api, plain_look()))
    body = _ok(_put_workspace(api, None))
    assert body["workspace"]["look"] is None
    assert _get(api, RESOLVED)["tokens"] is None


# ---------------------------------------------------------------------------
# Tenant isolation
# ---------------------------------------------------------------------------


def test_another_workspace_sees_nothing_of_this_ones_looks(api):
    _ok(_put_workspace(api, plain_look()))
    _ok(_put_mine(api, {"density": "compact"}))
    api.ctx = _ctx(workspace_id=WS_B)
    body = _get(api)
    assert body["workspace"]["look"] is None and body["mine"] == {"fields": {}, "saved": []}
    assert _get(api, RESOLVED)["look"] is None


def test_another_member_sees_the_workspace_look_but_not_this_persons(api):
    _ok(_put_workspace(api, plain_look()))
    _ok(_put_mine(api, {"colours": MY_COLOURS, "density": "compact"}))
    api.ctx = _ctx(clerk="clerk-8")
    body = _get(api)
    assert body["mine"] == {"fields": {}, "saved": []}
    assert body["resolved"]["sources"]["colours"] == "workspace"
    assert body["resolved"]["look"]["density"] == "standard"


# ---------------------------------------------------------------------------
# A person's own look
# ---------------------------------------------------------------------------


def test_a_member_saves_their_own_look_under_the_reserved_id(api):
    api.role = "viewer"
    saved = [{"id": "mine", "name": "Mine", "look": plain_look()}]
    body = _ok(_put_mine(api, {"fonts": {"heading": "chakra-petch"}, "motion": "reduced"}, saved))
    assert body["mine"] == {"fields": {"fonts": {"heading": "chakra-petch"}, "motion": "reduced"}, "saved": saved}
    assert body["resolved"]["look"]["fonts"]["heading"] == "chakra-petch"
    assert body["resolved"]["sources"]["fonts"] == "mine"
    assert body["resolved"]["sources"]["colours"] == "studio" and body["resolved"]["tokens"] is None
    rows = _looks_rows(api)
    assert [(row.theme_id, row.user_id, str(row.workspace_id)) for row in rows] == [
        (STUDIO_LOOK_THEME_ID, OWNER_PK, str(WS_A))]
    assert rows[0].active == body["mine"]["fields"] and rows[0].looks == saved


def test_a_second_save_replaces_the_first(api):
    _ok(_put_mine(api, {"density": "compact"}))
    body = _ok(_put_mine(api, {"motion": "off"}))
    assert body["mine"]["fields"] == {"motion": "off"}
    assert len(_looks_rows(api)) == 1


def test_a_refused_look_is_422_naming_the_field_and_writes_nothing(api):
    resp = _put_mine(api, {"fonts": {"code": "nunito"}})
    assert resp.status_code == 422
    body = resp.json()
    assert set(body) == {"detail", "errors"}
    assert body["detail"].startswith("This look can't be saved: ")
    assert any(error["path"] == "fonts.code" and error["code"] == "STUDIO_LOOK_BAD_FONT" for error in body["errors"])
    assert _looks_rows(api) == []


def test_a_heading_font_that_lacks_the_resolved_weight_is_refused(api):
    # Studio's heading weight is 500; Outfit ships 600 and 700 only.
    resp = _put_mine(api, {"fonts": {"heading": "outfit"}})
    assert resp.status_code == 422
    assert [error["path"] for error in resp.json()["errors"]] == ["fonts.headingWeight"]


def test_a_refused_workspace_look_is_422_and_writes_nothing(api):
    bad = plain_look(colours=colours_with_tokens(with_tone(PLAIN_COLOURS, "light", text="#bbbbbb")))
    resp = _put_workspace(api, bad)
    assert resp.status_code == 422
    errors = resp.json()["errors"]
    assert any(error["path"] == "colours.light.text" and "pair" in error for error in errors)
    api.db.expire_all()
    assert api.db.get(ThemeWorkspaceSettings, WS_A) is None


@pytest.mark.parametrize("path, body", [
    (MINE, {"fields": {}}),
    (MINE, {"saved": []}),
    (MINE, {"fields": {}, "saved": [], "edited": True}),
    (WORKSPACE, {"look": None}),
    (WORKSPACE, {"look": None, "locks": {"colours": False, "fonts": False}}),
    (WORKSPACE, {"look": None, "locks": {**NO_LOCKS, "density": True}}),
    (WORKSPACE, {"look": None, "locks": {**NO_LOCKS, "colours": "yes"}}),
])
def test_a_body_of_the_wrong_shape_is_fastapis_422(api, path, body):
    resp = api.client.put(path, json=body)
    assert resp.status_code == 422
    assert isinstance(resp.json()["detail"], list)
    assert _looks_rows(api) == []


# ---------------------------------------------------------------------------
# Locks (D8, D15)
# ---------------------------------------------------------------------------


def test_a_lock_ignores_the_persons_fields_but_keeps_them(api):
    workspace = plain_look()
    _ok(_put_workspace(api, workspace))
    _ok(_put_mine(api, {"colours": MY_COLOURS, "fonts": {"heading": "chakra-petch"}}))
    locked = _ok(_put_workspace(api, workspace, ALL_LOCKS))
    assert locked["resolved"]["sources"]["colours"] == "workspace"
    assert locked["resolved"]["tokens"] == workspace["colours"]["tokens"]
    assert locked["resolved"]["look"]["fonts"]["heading"] == "geist"
    assert locked["mine"]["fields"]["colours"] == MY_COLOURS
    lifted = _ok(_put_workspace(api, workspace, NO_LOCKS))
    assert lifted["resolved"]["sources"]["colours"] == "mine"
    assert lifted["resolved"]["tokens"] == MY_COLOURS["tokens"]
    assert lifted["resolved"]["look"]["fonts"]["heading"] == "chakra-petch"


def test_density_and_motion_are_never_locked(api):
    _ok(_put_workspace(api, plain_look(), ALL_LOCKS))
    body = _ok(_put_mine(api, {"density": "compact", "motion": "off"}))
    assert body["resolved"]["look"]["density"] == "compact" and body["resolved"]["look"]["motion"] == "off"
    assert body["resolved"]["sources"]["density"] == "mine" and body["resolved"]["sources"]["motion"] == "mine"


def test_colours_a_lock_hides_are_still_checked(api):
    _ok(_put_workspace(api, plain_look(), ALL_LOCKS))
    faint = colours_with_tokens(with_tone(PLAIN_COLOURS, "dark", text="#2a2d33"))
    resp = _put_mine(api, {"colours": faint})
    assert resp.status_code == 422
    assert any(error["path"] == "colours.dark.text" for error in resp.json()["errors"])


# ---------------------------------------------------------------------------
# The resolved check (§4.5) and the read fallback
# ---------------------------------------------------------------------------


def test_a_persons_fields_are_checked_on_the_workspace_look(api):
    _ok(_put_workspace(api, _at_weight(500)))
    resp = _put_mine(api, ONE_WEIGHT_HEADING)
    assert resp.status_code == 422
    assert [error["path"] for error in resp.json()["errors"]] == ["fonts.headingWeight"]
    assert _looks_rows(api) == []
    _ok(_put_workspace(api, _at_weight(600)))
    body = _ok(_put_mine(api, ONE_WEIGHT_HEADING))
    assert body["resolved"]["sources"]["fonts"] == "mine"
    assert body["resolved"]["look"]["fonts"]["heading"] == "fredoka"


def test_a_read_drops_a_persons_layer_that_no_longer_passes(api):
    _ok(_put_workspace(api, _at_weight(600)))
    _ok(_put_mine(api, {**ONE_WEIGHT_HEADING, "colours": MY_COLOURS, "density": "compact"}))
    later = _at_weight(500)
    _ok(_put_workspace(api, later))
    resolved = _get(api, RESOLVED)
    assert resolved["sources"] == {group: "workspace" for group in GROUPS}
    assert resolved["tokens"] == later["colours"]["tokens"]
    assert resolved["look"]["fonts"]["heading"] == "geist" and resolved["look"]["density"] == "standard"
    assert _get(api)["mine"]["fields"] == {**ONE_WEIGHT_HEADING, "colours": MY_COLOURS, "density": "compact"}


def test_a_failing_stored_workspace_look_paints_plain_studio(api):
    _ok(_put_workspace(api, plain_look()))
    api.db.expire_all()
    row = api.db.get(ThemeWorkspaceSettings, WS_A)
    broken = copy.deepcopy(row.studio_look)
    broken["fonts"]["code"] = "nunito"
    row.studio_look = broken
    api.db.commit()
    resolved = _get(api, RESOLVED)
    assert resolved["look"] is None and resolved["tokens"] is None


# ---------------------------------------------------------------------------
# The phone
# ---------------------------------------------------------------------------


def test_a_paired_phone_reads_its_persons_resolved_look(api):
    _ok(_put_workspace(api, plain_look()))
    _ok(_put_mine(api, {"colours": MY_COLOURS}))
    api.ctx, api.role = _device_ctx(), "viewer"
    resp = api.client.get(RESOLVED)
    assert resp.status_code == 200, resp.text
    assert resp.json()["tokens"] == MY_COLOURS["tokens"]
    assert resp.headers["cache-control"] == "private, no-store"


def test_a_phone_bound_to_another_person_sees_only_the_workspace_look(api):
    workspace = plain_look()
    _ok(_put_workspace(api, workspace))
    _ok(_put_mine(api, {"colours": MY_COLOURS}))
    api.ctx = _device_ctx(user_pk=OTHER_PK)
    assert _get(api, RESOLVED)["tokens"] == workspace["colours"]["tokens"]
