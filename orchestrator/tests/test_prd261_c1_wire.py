"""PRD-261 C1-wire: the W-C1 Marketplace routers, wired once into the app.

Pins (plan §2.4 W-C1 row, §2.6 C1-wire; Gerard D3, 19 Oct):

* ``main.py`` mounts each of the three W-C1 routers exactly once, and the live app serves every
  W-C1 route once, each answered by its own handler (no earlier route shadows one; a probe in a
  clean subprocess with an unreachable Postgres, the ``test_prd261_b2_wire.py`` precedent);
* every W-C1 route is in ``reports/route-manifest.json`` and ``route_count == len(routes)``;
* the submit route's body limit is sized from ``THEME_MAX_PACKAGE_MB``;
* step-up (A-07c) is on submit and listing install, after the permission gate, and nowhere else
  among the W-C1 routes besides the four admin ones; app-wide it is on exactly the W-B2 and account
  routes, these and W-C3's revocation create and lift;
* the admin review routes carry no workspace gate, call ``_require_admin(ctx)`` first, and every
  mutating one is in the authZ sweep's ``ADMIN_GATED_IN_HANDLER``; every other W-C1 mutating route
  carries ``require_workspace_permission`` (bucket a);
* the review config names are on ``config`` and in ``reports/config-surface.json``, with the
  defaults the lanes read (Q9 off; the LLM chunking of ``llm_stage.py``), and none names a key;
* the seam: approving a version offers it to the listing installs that run an older one
  (``listing_updates.offer_listed_update`` called from ``review.approve``) and moves the unpinned
  ones to it (``auto_update.apply_listed_update``, publish contract D1; the rest of that rule is
  ``test_prd261_theme_auto_update.py``).

Submit's default review stage (C-02a, wired here) is proven on the route in
``test_prd261_theme_submit.py``; ``sdk-surface.json`` against ``frontend/`` in
``test_prd261_sdk_surface_drift.py``.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

ORCH = Path(__file__).resolve().parents[1]
if str(ORCH) not in sys.path:
    sys.path.insert(0, str(ORCH))

import sqlalchemy as sa  # noqa: E402
from fastapi.routing import APIRoute  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

import api.admin_themes as admin_api  # noqa: E402
import api.marketplace_themes as listings_api  # noqa: E402
import api.marketplace_themes_submit as submit_api  # noqa: E402
import core.auth.workspace_permission as permission_mod  # noqa: E402
import core.models  # noqa: E402,F401  (registers every table the FKs name)
from config import config  # noqa: E402
from core.auth import step_up  # noqa: E402
from core.models.themes import ThemeInstallation, ThemePackage, ThemeReviewEvent, ThemeRevocation  # noqa: E402
from services.themes import llm_stage, review, review_limits, submissions  # noqa: E402
from services.themes.digest import package_digest  # noqa: E402
from tests.test_p2w2_authz_boundary_sweep import ADMIN_GATED_IN_HANDLER  # noqa: E402
from tests.test_prd261_b2_wire import ACCOUNT_STEP_UP_ROUTES  # noqa: E402
from tests.test_prd261_b2_wire import STEP_UP_ROUTES as B2_STEP_UP_ROUTES  # noqa: E402
from tests.test_prd261_c3_wire import C3_STEP_UP_ROUTES  # noqa: E402
from tests.test_prd277_w3_session_routes import SESSION_STEP_UP_ROUTES  # noqa: E402
from tests.test_prd277_us704_cloud_sync_admin import CLOUD_SYNC_STEP_UP_ROUTES  # noqa: E402
from tests.test_prd277_w5_web_routes import WAITING_STEP_UP_ROUTES  # noqa: E402
from tests.test_prd277_w6_paired_phone import PUSH_CONSENT_STEP_UP_ROUTES  # noqa: E402
from tests.test_prd288_w1_routes import MODULE_STEP_UP_ROUTES  # noqa: E402
from tests.test_prd288_w3_records_routes import RECORDS_STEP_UP_ROUTES  # noqa: E402
from tests.test_prd293_us409_webhook_address_routes import WEBHOOK_ADDRESS_STEP_UP_ROUTES  # noqa: E402
from tests.test_prd313_w3_holds import HOLD_STEP_UP_ROUTES  # noqa: E402
from tests.test_prd314_slack_connect_routes import SLACK_STEP_UP_ROUTES  # noqa: E402
from tests.test_prd295_w0_s02_credential_rotation import CREDENTIAL_ROTATION_STEP_UP_ROUTES  # noqa: E402
from tests.test_prd307_w1_budget_routes import SPENDING_LIMIT_STEP_UP_ROUTES  # noqa: E402
from tests.test_prd316_w1_approver_keys import APPROVER_KEY_STEP_UP_ROUTES  # noqa: E402
from tests.test_readiness_security_hardening import HARDENING_STEP_UP_ROUTES  # noqa: E402

C1_MODULES = {
    "marketplace_themes_submit_router": submit_api, "marketplace_themes_router": listings_api,
    "admin_themes_router": admin_api,
}
ADMIN = "/api/admin/themes/{package_id}"
LISTING = "/api/marketplace/themes/{listing_id}"
C1_ROUTES = {
    ("POST", "/api/marketplace/themes/submit"),
    ("GET", "/api/marketplace/themes"), ("GET", LISTING), ("POST", LISTING + "/install"),
    ("GET", "/api/admin/themes/pending"), ("GET", ADMIN + "/report"), ("GET", ADMIN + "/review-package"),
    ("POST", ADMIN + "/report-note"),
    ("POST", ADMIN + "/approve"), ("POST", ADMIN + "/reject"), ("POST", ADMIN + "/deactivate"),
    ("POST", ADMIN + "/signature"),
}
# L7: the admin routes that publish, take down or vouch for a version need a fresh step-up too.
ADMIN_STEP_UP_ROUTES = {
    ("POST", ADMIN + "/report-note"), ("POST", ADMIN + "/approve"), ("POST", ADMIN + "/deactivate"),
    ("POST", ADMIN + "/signature"),
}
C1_STEP_UP_ROUTES = {("POST", "/api/marketplace/themes/submit"), ("POST", LISTING + "/install")} | ADMIN_STEP_UP_ROUTES
C1_CONFIG_DEFAULTS = {
    "THEMES_ONE_OPEN_SUBMISSION": True,
    "THEME_LLM_CHUNK_TOKENS": llm_stage.DEFAULT_CHUNK_TOKENS,
    "THEME_LLM_MAX_CHUNKS": llm_stage.DEFAULT_MAX_CHUNKS,
    "THEME_LLM_STAGE_SECONDS": llm_stage.DEFAULT_STAGE_SECONDS,
    "THEME_LLM_TIMEOUT_SECONDS": llm_stage.DEFAULT_TIMEOUT_SECONDS,
    "THEME_REVIEW_MAX_CONCURRENT": review_limits.DEFAULT_MAX_CONCURRENT,
    "THEME_SUBMISSIONS_PER_DAY": review_limits.DEFAULT_SUBMISSIONS_PER_DAY,
    "THEME_UPLOADS_PER_DAY": review_limits.DEFAULT_UPLOADS_PER_DAY,
    "THEME_REVIEW_DAILY_TOKENS": review_limits.DEFAULT_DAILY_TOKENS,
}
MUTATING = {"POST", "PUT", "PATCH", "DELETE"}
MB, MULTIPART_ENVELOPE = 1024 * 1024, 512 * 1024
KEY_NAME = re.compile(r"(KEY|SECRET|TOKEN|PASSWORD)$|SIGN")


def _calls(dependant):
    """Every dependency callable of a route, in resolution order (depth first)."""
    found = []
    for sub in dependant.dependencies:
        found += [sub.call] + _calls(sub)
    return found


def _c1_routes():
    """``{(method, path): APIRoute}`` over the three W-C1 routers."""
    table = {}
    for module in C1_MODULES.values():
        for route in module.router.routes:
            assert isinstance(route, APIRoute)
            for method in route.methods - {"HEAD", "OPTIONS"}:
                table[(method, route.path)] = route
    return table


def _index(calls, predicate):
    return next((n for n, call in enumerate(calls) if predicate(call)), None)


def _is_step_up(call):
    return getattr(call, step_up.STEP_UP_MARKER_ATTR, None) is not None


def _is_gate(call):
    return getattr(call, permission_mod.PERMISSION_MARKER_ATTR, None) is not None


# ---------------------------------------------------------------------------
# main.py, the manifest and config
# ---------------------------------------------------------------------------


def test_main_mounts_each_w_c1_router_exactly_once():
    tree = ast.parse((ORCH / "main.py").read_text(encoding="utf-8"))
    mounted = [
        node.args[0].id for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "include_router"
        and node.args and isinstance(node.args[0], ast.Name) and node.args[0].id in C1_MODULES
    ]
    assert sorted(mounted) == sorted(C1_MODULES)


def test_the_routers_declare_exactly_the_planned_routes():
    assert set(_c1_routes()) == C1_ROUTES


def test_every_w_c1_route_is_in_the_manifest_and_the_count_holds():
    manifest = json.loads((ORCH / "reports" / "route-manifest.json").read_text(encoding="utf-8"))
    assert manifest["route_count"] == len(manifest["routes"])
    served = {(r["method"], r["path"]) for r in manifest["routes"]}
    assert not C1_ROUTES - served, sorted(C1_ROUTES - served)


def test_every_review_config_name_is_on_config_and_in_the_config_surface():
    surface = set(json.loads((ORCH / "reports" / "config-surface.json").read_text(encoding="utf-8"))["settings"])
    assert set(C1_CONFIG_DEFAULTS) <= surface
    source = (ORCH / "config.py").read_text(encoding="utf-8")
    for name, default in C1_CONFIG_DEFAULTS.items():
        assert hasattr(config, name), name
        if isinstance(default, bool):
            assert f'os.getenv("{name}", "{str(default).lower()}")' in source, name
        else:
            assert f'os.getenv("{name}", "{default}")' in source, name
    assert submissions.ONE_OPEN_SUBMISSION_SETTING in C1_CONFIG_DEFAULTS


def test_no_w_c1_config_name_holds_a_key():
    # D3-c: signing is the kit repo's CI step; the orchestrator holds no key and no GitHub token.
    assert [name for name in C1_CONFIG_DEFAULTS if KEY_NAME.search(name)] == []


# ---------------------------------------------------------------------------
# The gates on the routers themselves
# ---------------------------------------------------------------------------


def test_step_up_is_on_submit_listing_install_and_four_admin_routes_only_after_the_gate():
    marked = set()
    for key, route in _c1_routes().items():
        calls = _calls(route.dependant)
        at = _index(calls, _is_step_up)
        if at is None:
            continue
        marked.add(key)
        assert getattr(calls[at], step_up.STEP_UP_MARKER_ATTR) == config.STEP_UP_MAX_AGE_MINUTES
        gate = admin_api.require_theme_admin if key in ADMIN_STEP_UP_ROUTES else None
        first = calls.index(gate) if gate is not None else _index(calls, _is_gate)
        assert first is not None and first < at, f"{key}: the admin or permission gate must run before step-up"
    assert marked == C1_STEP_UP_ROUTES


def test_admin_routes_check_caller_is_admin_first_and_are_in_the_sweep_bucket():
    for key, route in _c1_routes().items():
        if not key[1].startswith("/api/admin/"):
            continue
        assert _index(_calls(route.dependant), _is_gate) is None, f"{key} is platform-wide, not workspace-gated"
        body = inspect.getsource(route.endpoint).split('"""')[-1]
        first = next(line.strip() for line in body.splitlines() if line.strip() and not line.strip().startswith(")"))
        assert first == "_require_admin(ctx)", f"{key} must check caller_is_admin first, found {first!r}"
        assert (key in ADMIN_GATED_IN_HANDLER) == (key[0] in MUTATING), key


def test_every_other_mutating_w_c1_route_is_workspace_gated():
    for key, route in _c1_routes().items():
        if key[1].startswith("/api/admin/") or key[0] not in MUTATING:
            continue
        assert _index(_calls(route.dependant), _is_gate) is not None, f"{key} lands outside bucket (a)"
        assert key not in ADMIN_GATED_IN_HANDLER, f"{key} would sit in two sweep buckets"


# ---------------------------------------------------------------------------
# The live app (a clean subprocess; no database is dialled on import)
# ---------------------------------------------------------------------------

_PROBE = """
import collections, json
from fastapi.routing import APIRoute, iter_route_contexts
from core.auth import step_up
import main

SAMPLES = {
    "POST /api/marketplace/themes/submit": "/api/marketplace/themes/submit",
    "GET /api/marketplace/themes": "/api/marketplace/themes",
    "GET /api/marketplace/themes/{listing_id}": "/api/marketplace/themes/acme.ink",
    "POST /api/marketplace/themes/{listing_id}/install": "/api/marketplace/themes/acme.ink/install",
    "GET /api/admin/themes/pending": "/api/admin/themes/pending",
}
READS = ("report", "review-package")  # the admin GETs; the other tails are POSTs
for tail in READS + ("report-note", "approve", "reject", "deactivate", "signature"):
    method = "GET" if tail in READS else "POST"
    SAMPLES[method + " /api/admin/themes/{package_id}/" + tail] = (
        "/api/admin/themes/00000000-0000-4000-8000-000000000000/" + tail)

def calls(dependant):
    out = []
    for sub in dependant.dependencies:
        out += [sub.call] + calls(sub)
    return out

# FastAPI 0.137+ keeps an included router as one node of app.routes (PRD-262 US-008). The
# walk gives each served route, in the order the app tries them, with its full path and
# its inherited dependencies.
served_routes = list(iter_route_contexts(main.app.routes))

def first_handler(method, path):
    for route in served_routes:
        if isinstance(route.original_route, APIRoute) and method in route.methods and route.path_regex.match(path):
            return route.endpoint.__module__ + "." + route.endpoint.__name__ + " " + route.path
    return None

served = collections.Counter()
step_up_routes = []
for route in served_routes:
    if not isinstance(route.original_route, APIRoute):
        continue
    marked = any(getattr(c, step_up.STEP_UP_MARKER_ATTR, None) for c in calls(route.dependant))
    for method in sorted(route.methods - {"HEAD", "OPTIONS"}):
        served[method + " " + route.path] += 1
        if marked:
            step_up_routes.append(method + " " + route.path)
answered = {key: first_handler(key.split(" ", 1)[0], path) for key, path in SAMPLES.items()}
print(json.dumps({
    "served": dict(served), "step_up": sorted(step_up_routes), "answered": answered,
    "submit_limit": main._body_limit_for("/api/marketplace/themes/submit"),
    "listing_limit": main._body_limit_for("/api/marketplace/themes/acme.ink/install"),
    "default_limit": main.MAX_BODY_SIZE,
    "capped_body": [
        dict(item.kwargs.get("limits", {})) == main.PATH_BODY_LIMITS
        for item in main.app.user_middleware if item.cls.__name__ == "CappedBodyMiddleware"
    ],
}))
"""


@pytest.fixture(scope="module")
def live_app():
    env = dict(os.environ)
    env.update({
        "POSTGRES_USER": "test", "POSTGRES_PASSWORD": "test", "POSTGRES_HOST": "127.0.0.1",
        "POSTGRES_PORT": "59432", "POSTGRES_DB": "test",
        "DATABASE_URL": "postgresql://test:test@127.0.0.1:59432/test",
    })
    proc = subprocess.run([sys.executable, "-c", _PROBE], cwd=str(ORCH), env=env,
                          capture_output=True, text=True, timeout=240)
    assert proc.returncode == 0, f"probe failed (rc={proc.returncode})\nSTDERR:\n{proc.stderr[-3000:]}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _key(method_path):
    method, path = method_path.split(" ", 1)
    return method, path


def test_the_app_serves_every_w_c1_route_exactly_once(live_app):
    served = {_key(name): count for name, count in live_app["served"].items()}
    for key in C1_ROUTES:
        assert served.get(key) == 1, f"{key} served {served.get(key, 0)} times"


def test_no_earlier_route_shadows_a_w_c1_route(live_app):
    modules = {key: route.endpoint.__module__ for key, route in _c1_routes().items()}
    for name, answer in live_app["answered"].items():
        key = _key(name)
        assert answer is not None, f"{key}: nothing answers it"
        handler, path = answer.split(" ", 1)
        assert handler.startswith(modules[key] + ".") and path == key[1], f"{key} is answered by {answer}"


def test_the_app_carries_step_up_on_the_w_b2_account_w_c1_and_w_c3_routes_only(live_app):
    # W-B2's theme routes, A-07f's account routes (role change, invite, API key), W-C1's and
    # W-C3's revocation create and lift (test_prd261_c3_wire.py), and PRD-277 Wave 3's install-admin
    # session changes (test_prd277_w3_session_routes.py), and Wave 5's placing of a person waiting for a
    # workspace (test_prd277_w5_web_routes.py), which grants rights as an invitation does, and PRD-277
    # US-704's Sync with Automatos Cloud, which changes the whole install (test_prd277_us704_cloud_sync_admin.py),
    # and US-601's push decision, an install admin's in enterprise (test_prd277_w6_paired_phone.py),
    # and PRD-288's module packages, which reach the whole install, and switching a module on, which
    # mints its key (test_prd288_w1_routes.py), and deleting a module's records (test_prd288_w3_records_routes.py),
    # and PRD-293 US-409's replacing of a workspace's webhook address, after which the old address stops
    # working for every channel (test_prd293_us409_webhook_address_routes.py),
    # and PRD-307's change of a workspace's spending limit (test_prd307_w1_budget_routes.py),
    # and PRD-316's adding and removing of a person's own approval key (test_prd316_w1_approver_keys.py).
    expected = (B2_STEP_UP_ROUTES | ACCOUNT_STEP_UP_ROUTES | C1_STEP_UP_ROUTES | C3_STEP_UP_ROUTES
                | SESSION_STEP_UP_ROUTES | WAITING_STEP_UP_ROUTES | CLOUD_SYNC_STEP_UP_ROUTES
                | PUSH_CONSENT_STEP_UP_ROUTES | MODULE_STEP_UP_ROUTES | RECORDS_STEP_UP_ROUTES
                | HOLD_STEP_UP_ROUTES | SLACK_STEP_UP_ROUTES
                | WEBHOOK_ADDRESS_STEP_UP_ROUTES | CREDENTIAL_ROTATION_STEP_UP_ROUTES | SPENDING_LIMIT_STEP_UP_ROUTES
                | APPROVER_KEY_STEP_UP_ROUTES | HARDENING_STEP_UP_ROUTES
                | {("POST", "/api/dashboards/datasources"),
                   ("PATCH", "/api/dashboards/datasources/{datasource_id}"),
                   ("DELETE", "/api/dashboards/datasources/{datasource_id}"),
                   ("POST", "/api/credentials/"),
                   ("POST", "/api/credentials/guided-setup"),
                   ("PUT", "/api/credentials/{credential_id}"),
                   ("DELETE", "/api/credentials/{credential_id}"),
                   ("POST", "/api/credentials/cache/clear"),
                   ("POST", "/api/connectors/oauth/start"),
                   ("POST", "/api/connectors/oauth/callback"),
                   ("POST", "/api/connectors/oauth/firebase/start"),
                   ("POST", "/api/v1/auth/cli/authorize"),
                   ("POST", "/api/workflow-definitions/{definition_id}/webhook/set-secret"),
                   ("POST", "/api/workflow-definitions/{definition_id}/webhook/rotate-secret")})
    assert {_key(name) for name in live_app["step_up"]} == expected


def test_the_capped_paths_count_their_body_on_the_wire(live_app):
    # M4: the app carries the ASGI middleware once, over exactly main.PATH_BODY_LIMITS.
    assert live_app["capped_body"] == [True]


def test_the_submit_body_limit_is_sized_from_the_package_cap(live_app):
    assert live_app["submit_limit"] == config.THEME_MAX_PACKAGE_MB * MB + MULTIPART_ENVELOPE
    assert live_app["listing_limit"] == live_app["default_limit"]  # install sends a small JSON body


# ---------------------------------------------------------------------------
# The seam: approve offers the version to older listing installs
# ---------------------------------------------------------------------------

PLAY = "automatos/play"
ENGINES = {"automatos": "^1.0.0", "sdk": "^1.0.0"}
SEAM_TABLES = [m.__table__ for m in (ThemePackage, ThemeInstallation, ThemeReviewEvent, ThemeRevocation)]


@pytest.fixture
def db(monkeypatch):
    engine = sa.create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    ThemePackage.metadata.create_all(engine, tables=SEAM_TABLES)
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _version(db, version, status):
    files = {"dist/entry.js": {"type": "text/javascript", "size": 1,
                               "sha256": hashlib.sha256(version.encode()).hexdigest()}}
    row = ThemePackage(
        theme_id=PLAY, version=version, owner_type="marketplace", status=status, reviewed=status == "approved",
        manifest={"id": PLAY, "name": "Play", "version": version, "engines": ENGINES},
        file_manifest=files, storage_prefix=f"themes/{PLAY}/{version}/", scan_verdict="review_required",
        digest=package_digest({path: entry["sha256"] for path, entry in files.items()}),
    )
    db.add(row)
    db.commit()
    return row


def test_approving_a_version_offers_it_to_older_listing_installs_and_moves_the_unpinned_one(db):
    old = _version(db, "1.0.0", "approved")
    install = ThemeInstallation(workspace_id=uuid.uuid4(), theme_id=PLAY, package_id=old.id)
    db.add(install)
    db.commit()
    new = _version(db, "1.1.0", "pending")

    note = f"Outcome: pass\nPackage digest:  {new.digest}\nisolated job: reproducible build, digests equal"
    review.add_report_note(db, new.id, note, "pass", None)
    answer = review.approve(db, new.id, None)
    db.commit()

    db.refresh(install)
    assert answer["updatesOffered"] == 1 and answer["updatesApplied"] == 1 and answer["status"] == "approved"
    # Offered, then moved by the platform (D1): the old version is the rollback target, the offer is spent.
    assert (install.package_id, install.previous_package_id, install.pending_package_id) == (new.id, old.id, None)
