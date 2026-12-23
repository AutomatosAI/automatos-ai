"""Regression tests for issue #1307 CI and API stats leftovers.

Covers:
1. ``images.yml`` concurrency group keeps ``schedule`` runs separate from ``push``,
   ``pull_request``, and ``workflow_dispatch`` runs on ``refs/heads/main`` while
   keeping ``media_assets`` separate too.
2. ``smoke-images.yml`` ``pull_request.paths`` watches ``scripts/ci/promote_edge.py``.
3. ``main.api_tracking_middleware`` collapses unmatched routes (``None`` or ``""``)
   to ``<METHOD> unmatched`` and normalizes unknown HTTP methods to ``OTHER`` so
   scanner traffic cannot exhaust the 500-entry ``api_call_stats`` cap.
"""
from __future__ import annotations

import ast
import asyncio
import logging
import re
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO / ".github" / "workflows"
MAIN_PY = REPO / "orchestrator" / "main.py"

_EXPR = re.compile(r"\$\{\{\s*(.*?)\s*\}\}")


def _load_workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _triggers(workflow: dict) -> dict:
    return workflow.get("on", workflow.get(True))


def _eval_images_group(group: str, *, workflow: str, ref: str, event_name: str, media_assets: bool) -> str:
    """Evaluate the GitHub Actions ``${{ ... }}`` terms used in ``images.yml``'s group."""
    def _replace(match: re.Match[str]) -> str:
        expr = match.group(1)
        if expr == "github.workflow":
            return workflow
        if expr == "github.ref":
            return ref
        if expr == "inputs.media_assets && '-media-assets' || ''":
            return "-media-assets" if media_assets else ""
        if expr == "github.event_name == 'schedule' && '-schedule' || ''":
            return "-schedule" if event_name == "schedule" else ""
        raise AssertionError(f"Unexpected concurrency expression term: {expr!r}")

    return _EXPR.sub(_replace, group)


def _load_api_tracking_middleware(stats: dict, route_template):
    """Compile ``KNOWN_METHODS`` and ``api_tracking_middleware`` from ``orchestrator/main.py``.

    Importing ``main`` pulls in optional runtime dependencies and database setup at
    import time; compiling the AST nodes exercises the exact middleware logic.
    """
    source = MAIN_PY.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MAIN_PY))
    known_methods = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "KNOWN_METHODS" for t in node.targets)
    )
    func = next(
        node
        for node in tree.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "api_tracking_middleware"
    )
    func.decorator_list = []
    module = ast.Module(body=[known_methods, func], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "time": time,
        "datetime": datetime,
        "logger": logging.getLogger("test_1307"),
        "route_template": route_template,
        "api_call_stats": stats,
    }
    exec(compile(module, str(MAIN_PY), "exec"), namespace)
    return namespace["api_tracking_middleware"]


def _new_stats() -> dict:
    return defaultdict(
        lambda: {
            "call_count": 0,
            "total_time": 0,
            "avg_time": 0,
            "min_time": float("inf"),
            "max_time": 0,
            "recent_times": deque(maxlen=100),
            "error_count": 0,
            "last_called": None,
            "status_codes": defaultdict(int),
        }
    )


def test_images_concurrency_group_isolates_schedule_and_media_assets():
    workflow = _load_workflow("images.yml")
    group = workflow["concurrency"]["group"]

    push_group = _eval_images_group(
        group, workflow="images", ref="refs/heads/main", event_name="push", media_assets=False
    )
    pr_group = _eval_images_group(
        group, workflow="images", ref="refs/pull/42/merge", event_name="pull_request", media_assets=False
    )
    dispatch_group = _eval_images_group(
        group, workflow="images", ref="refs/heads/main", event_name="workflow_dispatch", media_assets=False
    )
    schedule_group = _eval_images_group(
        group, workflow="images", ref="refs/heads/main", event_name="schedule", media_assets=False
    )
    media_assets_group = _eval_images_group(
        group, workflow="images", ref="refs/heads/main", event_name="workflow_dispatch", media_assets=True
    )

    assert push_group == "images-refs/heads/main"
    assert dispatch_group == "images-refs/heads/main"
    assert pr_group == "images-refs/pull/42/merge"
    assert schedule_group == "images-refs/heads/main-schedule"
    assert media_assets_group == "images-refs/heads/main-media-assets"
    assert len({push_group, pr_group, schedule_group, media_assets_group}) == 4


def test_smoke_images_watches_promote_edge():
    workflow = _load_workflow("smoke-images.yml")
    paths = _triggers(workflow)["pull_request"]["paths"]
    assert "scripts/ci/promote_edge.py" in paths


def test_api_tracking_middleware_groups_unmatched_routes_without_raw_path():
    stats = _new_stats()
    middleware = _load_api_tracking_middleware(stats, route_template=lambda _scope: None)

    async def _run():
        async def call_next(_request):
            return SimpleNamespace(status_code=404)

        for path in ("/wp-login.php", "/.env", "/admin/secret/123"):
            req = SimpleNamespace(method="GET", url=SimpleNamespace(path=path), scope={})
            response = await middleware(req, call_next)
            assert response.status_code == 404

    asyncio.run(_run())

    assert list(stats.keys()) == ["GET unmatched"]
    assert stats["GET unmatched"]["call_count"] == 3
    assert stats["GET unmatched"]["error_count"] == 3
    assert stats["GET unmatched"]["status_codes"][404] == 3


def test_api_tracking_middleware_groups_empty_route_template_as_unmatched():
    stats = _new_stats()
    middleware = _load_api_tracking_middleware(stats, route_template=lambda _scope: "")

    async def _run():
        async def call_next(_request):
            return SimpleNamespace(status_code=404)

        req = SimpleNamespace(method="POST", url=SimpleNamespace(path="/scan/probe"), scope={})
        response = await middleware(req, call_next)
        assert response.status_code == 404

    asyncio.run(_run())

    assert list(stats.keys()) == ["POST unmatched"]
    assert stats["POST unmatched"]["call_count"] == 1
    assert stats["POST unmatched"]["error_count"] == 1


def test_api_tracking_middleware_normalizes_unknown_method_to_other():
    stats = _new_stats()
    middleware = _load_api_tracking_middleware(stats, route_template=lambda _scope: None)

    async def _run():
        async def call_next(_request):
            return SimpleNamespace(status_code=405)

        for method in ("PROPFIND", "BREW", "FOOBAR"):
            req = SimpleNamespace(method=method, url=SimpleNamespace(path="/dav/x"), scope={})
            response = await middleware(req, call_next)
            assert response.status_code == 405

    asyncio.run(_run())

    assert list(stats.keys()) == ["OTHER unmatched"]
    assert stats["OTHER unmatched"]["call_count"] == 3
    assert stats["OTHER unmatched"]["error_count"] == 3
    assert stats["OTHER unmatched"]["status_codes"][405] == 3


def test_api_tracking_middleware_keeps_matched_route_template():
    stats = _new_stats()
    middleware = _load_api_tracking_middleware(
        stats, route_template=lambda _scope: "/api/agents/{agent_id}"
    )

    async def _run():
        async def call_next(_request):
            return SimpleNamespace(status_code=200)

        req = SimpleNamespace(method="GET", url=SimpleNamespace(path="/api/agents/42"), scope={})
        response = await middleware(req, call_next)
        assert response.status_code == 200

    asyncio.run(_run())

    assert list(stats.keys()) == ["GET /api/agents/{agent_id}"]
    assert stats["GET /api/agents/{agent_id}"]["call_count"] == 1
    assert stats["GET /api/agents/{agent_id}"]["error_count"] == 0
