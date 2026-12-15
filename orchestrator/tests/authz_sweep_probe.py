"""PRD-195 S2 — boundary-sweep probe (run as a SUBPROCESS, never imported).

Imports the real FastAPI app (DB-free by construction — the
``scripts/dump_routes.py`` / ``test_route_manifest.py`` precedent: create_engine
is lazy and the lifespan never runs on import) and prints one JSON record per
served route+method with the authorization facts the sweep asserts on:

- ``hybrid``   — ``get_request_context_hybrid`` in the flattened dependency tree
- ``su``       — ``require_super_admin`` present (PRD-143 obs lock)
- ``wsadmin``  — ``require_workspace_admin`` present (PRD-185 S12)
- ``wsanswer`` — ``require_workspace_answerer`` present (PRD-266 D16: owner, admin or editor)
- ``wsgrant``  — ``require_grant_answerer`` present (PRD-292: the grant verbs; a plain question by an
  owner, admin, editor or member, any other grant, an approval-like question included, by the ``wsanswer`` rule)
- ``wseraser`` — ``require_workspace_eraser`` present (#1443: the workspace-admin gate, plus a
  closed workspace's owner finishing its erasure)
- ``perm``     — the ``require_workspace_permission`` marker string, if gated
- ``admin_in_handler`` — the endpoint body asserts the shared admin check
  (``assert_admin(ctx)`` / ``_assert_admin(ctx)`` / ``_require_admin(ctx…)`` /
  ``_require_platform_admin(ctx)``)
- ``own_gate_in_handler`` — the endpoint body carries its own explicit
  auth-type gate (credentials resolve, the voice mint, the mobile device routes,
  the pairing-code mint, digest now)
- ``writes`` — the state-changing calls the endpoint and its dependencies make in their own
  source (``tests/helpers_safe_method_writes.py``), and ``reads_session_cookie`` — the endpoint
  reads the session cookie itself (PRD-277 US-302's safe-method guard)

Every declared method gets a record, HEAD and OPTIONS included; the sweep reads only the mutating
ones.

Usage (from ``orchestrator/``)::

    python3 tests/authz_sweep_probe.py > routes.json

The caller (tests/test_p2w2_authz_boundary_sweep.py) provides the fake
POSTGRES_* env so generation is provably DB-free.
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

# Script-mode sys.path[0] is tests/, not the orchestrator root — put the root
# first so `import core` / `import main` resolve (the -m lanes get this free).
_ORCH_ROOT = str(Path(__file__).resolve().parents[1])
if _ORCH_ROOT not in sys.path:
    sys.path.insert(0, _ORCH_ROOT)


def _flatten_calls(dependant, acc):
    for sub in dependant.dependencies:
        if sub.call is not None:
            acc.append(sub.call)
        _flatten_calls(sub, acc)


def main() -> None:
    from fastapi.routing import APIRoute, iter_route_contexts

    from core.auth.hybrid import get_request_context_hybrid
    from core.auth.super_admin import require_super_admin
    from core.auth.workspace_admin import require_grant_answerer, require_workspace_admin, require_workspace_answerer
    from core.auth.workspace_eraser import require_workspace_eraser
    from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
    from main import app
    from tests.helpers_safe_method_writes import route_writes

    records = []
    # FastAPI 0.137+ keeps an included router as one node of app.routes; the walk
    # gives each served route with its full path and inherited dependencies.
    for route in iter_route_contexts(app.routes):
        if not isinstance(route.original_route, APIRoute):
            continue
        calls: list = []
        _flatten_calls(route.dependant, calls)

        perm = None
        for call in calls:
            marker = getattr(call, PERMISSION_MARKER_ATTR, None)
            if marker:
                perm = marker
                break

        try:
            src = inspect.getsource(route.endpoint)
        except (OSError, TypeError):
            src = ""

        writes = route_writes(route.endpoint, calls)
        for method in sorted(route.methods):
            records.append(
                {
                    "method": method,
                    "path": route.path,
                    "module": getattr(route.endpoint, "__module__", ""),
                    "hybrid": get_request_context_hybrid in calls,
                    "su": require_super_admin in calls,
                    "wsadmin": require_workspace_admin in calls,
                    "wsanswer": require_workspace_answerer in calls,
                    "wsgrant": require_grant_answerer in calls,
                    "wseraser": require_workspace_eraser in calls,
                    "perm": perm,
                    "admin_in_handler": (
                        "assert_admin(ctx)" in src
                        or "_require_admin(ctx" in src
                        # api/gdpr.py's hand-rolled gate — PRD-196 S7 owns its
                        # consolidation; classified, not touched (PRD-195).
                        or "_require_workspace_admin(ctx)" in src
                        # PRD-207 voice/arm: platform-admin gate in the handler.
                        or "_is_platform_admin(ctx)" in src
                        # PRD-265 US-007: api/admin_credits.py's platform-admin
                        # gate in the handler body (caller_is_admin, 403).
                        or "_require_platform_admin(ctx)" in src
                    ),
                    "own_gate_in_handler": (
                        "Admin access required to resolve credentials" in src
                        # PRD-207 voice/web-call: the mint's own signed-in-user gate.
                        or "Live voice requires a signed-in user" in src
                        # PRD-266 api/mobile_devices.py: the device routes' person gate.
                        or "caller = _caller(db, ctx" in src
                        # PRD-277 US-601 api/mobile_devices.py: who may make a pairing code.
                        or "Depends(pairing_code_owner)" in src
                        # PRD-266 api/mobile_push.py digest now: the caller's own
                        # person and membership gate (404 / 403 before anything runs).
                        or "user_pk = _digest_asker(db, ctx)" in src
                        # PRD-309 Wave 4 api/auth_cli.py: Enterprise human session + step-up gate.
                        or "CLI authorization requires a signed-in Enterprise human session" in src
                    ),
                    # PRD-277 US-302 (test_prd277_safe_methods_change_nothing.py): the writes the
                    # endpoint and its dependencies make in their own source, and whether the
                    # endpoint reads the session cookie itself.
                    "writes": list(writes),
                    "reads_session_cookie": "session_cookie_token(" in src,
                }
            )

    json.dump(records, sys.stdout)


if __name__ == "__main__":
    main()
