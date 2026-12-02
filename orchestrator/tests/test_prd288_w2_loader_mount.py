"""PRD-288 Wave 2 (§10.1, §10.2, §10.3, D26): mounting built-in routes, and the app with none.

* The default app (``main``, ``BUILT_IN_MODULES`` unset) ran the loader, which loaded nothing and closed the
  registry, and serves no route under ``/api/m/``: every route it serves is in the committed
  ``reports/route-manifest.json``. Probed in a clean subprocess with Postgres unreachable, as
  ``tests/test_route_manifest.py`` does.
* The throwaway module's router is served under ``/api/m/acme/throwaway`` only, behind the module's gate, which
  runs first on every route; each route carries its own permission gate, with the marker the authorization sweep
  reads (``PERMISSION_MARKER_ATTR``), so a mutating built-in route counts as gated.
* A route the module adds to its router after the mount is never served.
* Mounting stops start-up (``BuiltInRefused``, 'route') for a route with no permission gate, naming the route, and
  for a websocket route; and before the loader has closed the registry ('closed').

The apps here are small FastAPI apps built in the test; the global app and the global registry are left as they
were found.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.routing import APIRoute, iter_route_contexts  # noqa: E402

from core.auth.workspace_permission import PERMISSION_MARKER_ATTR  # noqa: E402
from services.module_host.built_in import loader  # noqa: E402
from services.module_host.built_in.errors import BuiltInRefused  # noqa: E402
from services.module_host.built_in.gate import BUILT_IN_GATE_ATTR  # noqa: E402
from services.module_host.built_in.registry import REGISTRY  # noqa: E402
from tests.fixtures import throwaway_built_in_module as throwaway  # noqa: E402
from tests.fixtures.throwaway_built_in_module.variants import ungated_route, websocket_route  # noqa: E402

ORCH = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ORCH / "reports" / "route-manifest.json"
PACKAGE = "tests.fixtures.throwaway_built_in_module"
VARIANTS = f"{PACKAGE}.variants"
PREFIX = "/api/m/acme/throwaway"
BUILT_IN_PREFIX = "/api/m/"

PROBE = """
import json
from main import app
from scripts.dump_routes import collect_pairs
from services.module_host.built_in.registry import REGISTRY
print(json.dumps({"closed": REGISTRY.closed, "modules": [r.module_id for r in REGISTRY.registrations()],
                  "routes": collect_pairs(app)}))
"""


@pytest.fixture(autouse=True)
def empty_registry():
    previous = REGISTRY.reset_for_tests()
    yield REGISTRY
    REGISTRY.reset_for_tests(previous)


def _mounted(*packages) -> FastAPI:
    loader.load_built_in_modules(list(packages))
    app = FastAPI()
    loader.mount_built_in_routes(app)
    return app


def _served(app: FastAPI) -> dict:
    """Each served HTTP route by (method, path), HEAD and OPTIONS left out."""
    return {(method, route.path): route for route in iter_route_contexts(app.routes)
            if isinstance(route.original_route, APIRoute)
            for method in route.methods if method not in {"HEAD", "OPTIONS"}}


def _calls(dependant) -> list:
    calls = []
    for sub in dependant.dependencies:
        if sub.call is not None:
            calls.append(sub.call)
        calls.extend(_calls(sub))
    return calls


# --------------------------------------------------------------------------- the default app


def test_the_default_app_loads_nothing_and_serves_only_its_committed_routes():
    env = dict(os.environ)
    env.update({"POSTGRES_USER": "test", "POSTGRES_PASSWORD": "test", "POSTGRES_HOST": "127.0.0.1",
                "POSTGRES_PORT": "59432", "POSTGRES_DB": "test",
                "DATABASE_URL": "postgresql://test:test@127.0.0.1:59432/test"})
    env.pop("BUILT_IN_MODULES", None)
    proc = subprocess.run([sys.executable, "-c", PROBE], cwd=str(ORCH), env=env, capture_output=True, text=True,
                          timeout=240)
    assert proc.returncode == 0, proc.stderr[-3000:]
    probed = json.loads(proc.stdout.strip().splitlines()[-1])

    assert probed["closed"] is True and probed["modules"] == []
    served = {(r["method"], r["path"]) for r in probed["routes"]}
    committed = {(r["method"], r["path"]) for r in json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["routes"]}
    assert len(served) > 500, "the probe read almost no routes"
    assert not [path for _, path in served if path.startswith(BUILT_IN_PREFIX)]
    assert not [path for _, path in committed if path.startswith(BUILT_IN_PREFIX)]
    assert served - committed == set(), "the default app serves routes the committed manifest does not list"


# --------------------------------------------------------------------------- the throwaway module, mounted


def test_its_routes_are_served_under_its_prefix_only():
    served = _served(_mounted(PACKAGE))
    assert set(served) == {("GET", f"{PREFIX}/things"), ("POST", f"{PREFIX}/things")}


def test_the_module_s_gate_runs_first_and_each_route_carries_its_permission_gate():
    served = _served(_mounted(PACKAGE))
    for (method, path), route in served.items():
        first = route.dependant.dependencies[0].call
        assert first.__name__ == "built_in_module_gate_acme_throwaway", (method, path)
        gates = [call for call in _calls(route.dependant) if hasattr(call, BUILT_IN_GATE_ATTR)]
        expected = "acme.throwaway:read" if method == "GET" else "acme.throwaway:write"
        assert [getattr(gate, PERMISSION_MARKER_ATTR) for gate in gates] == [expected]
        assert {getattr(gate, BUILT_IN_GATE_ATTR) for gate in gates} == {throwaway.MODULE_ID}


def test_a_route_added_after_the_mount_is_never_served():
    app = _mounted(PACKAGE)
    router = REGISTRY.registration(throwaway.MODULE_ID).router
    router.add_api_route("/late", lambda: {}, methods=["GET"])
    assert ("GET", f"{PREFIX}/late") not in _served(app)


# --------------------------------------------------------------------------- refused at the mount


def test_a_route_with_no_permission_gate_stops_the_mount_naming_it():
    with pytest.raises(BuiltInRefused) as refused:
        _mounted(f"{VARIANTS}.ungated_route")
    assert refused.value.code == "route"
    assert f"POST {ungated_route.PATH}" in refused.value.message and ungated_route.MODULE_ID in refused.value.message


def test_a_websocket_route_stops_the_mount():
    with pytest.raises(BuiltInRefused) as refused:
        _mounted(f"{VARIANTS}.websocket_route")
    assert refused.value.code == "route" and websocket_route.PATH in refused.value.message


def test_nothing_is_mounted_before_the_loader_has_run():
    with pytest.raises(BuiltInRefused) as refused:
        loader.mount_built_in_routes(FastAPI())
    assert refused.value.code == "closed"
