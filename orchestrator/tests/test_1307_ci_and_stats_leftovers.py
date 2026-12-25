"""Regression tests for issue #1307 CI and API stats leftovers.

Covers:
1. ``images.yml`` concurrency group keeps ``schedule`` runs separate from ``push``,
   ``pull_request``, and ``workflow_dispatch`` runs on ``refs/heads/main`` while
   keeping ``media_assets`` separate too.
2. ``smoke-images.yml`` ``pull_request.paths`` watches ``scripts/ci/promote_edge.py``.
3. ``ApiStatsMiddleware`` collapses unmatched routes (``None`` or ``""``)
   to ``<METHOD> unmatched`` and normalizes unknown HTTP methods to ``OTHER`` so
   scanner traffic cannot exhaust the 500-entry ``api_call_stats`` cap.
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path

import yaml

from core.middleware import api_stats

REPO = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO / ".github" / "workflows"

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


def _stats_after(monkeypatch, template, status: int, *requests: tuple) -> dict:
    """The stats once each ``(method, path)`` was answered with ``status``, its route's template being ``template``."""
    monkeypatch.setattr(api_stats, "route_template", lambda _scope: template)
    table, answered = api_stats.new_stats(), []

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def send(message):
        answered.append(message)

    async def serve():
        for method, path in requests:
            await api_stats.ApiStatsMiddleware(app, table)(
                {"type": "http", "method": method, "path": path, "headers": []}, None, send)

    asyncio.run(serve())
    assert [m["status"] for m in answered if m["type"] == "http.response.start"] == [status] * len(requests)
    return table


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


def test_the_api_stats_group_unmatched_routes_without_their_raw_path(monkeypatch):
    stats = _stats_after(monkeypatch, None, 404,
                         ("GET", "/wp-login.php"), ("GET", "/.env"), ("GET", "/admin/secret/123"))

    assert list(stats.keys()) == ["GET unmatched"]
    assert stats["GET unmatched"]["call_count"] == 3
    assert stats["GET unmatched"]["error_count"] == 3
    assert stats["GET unmatched"]["status_codes"][404] == 3


def test_the_api_stats_group_an_empty_route_template_as_unmatched(monkeypatch):
    stats = _stats_after(monkeypatch, "", 404, ("POST", "/scan/probe"))

    assert list(stats.keys()) == ["POST unmatched"]
    assert stats["POST unmatched"]["call_count"] == 1
    assert stats["POST unmatched"]["error_count"] == 1


def test_the_api_stats_count_an_unknown_method_as_other(monkeypatch):
    stats = _stats_after(monkeypatch, None, 405, ("PROPFIND", "/dav/x"), ("BREW", "/dav/x"), ("FOOBAR", "/dav/x"))

    assert list(stats.keys()) == ["OTHER unmatched"]
    assert stats["OTHER unmatched"]["call_count"] == 3
    assert stats["OTHER unmatched"]["error_count"] == 3
    assert stats["OTHER unmatched"]["status_codes"][405] == 3


def test_the_api_stats_keep_a_matched_route_s_template(monkeypatch):
    stats = _stats_after(monkeypatch, "/api/agents/{agent_id}", 200, ("GET", "/api/agents/42"))

    assert list(stats.keys()) == ["GET /api/agents/{agent_id}"]
    assert stats["GET /api/agents/{agent_id}"]["call_count"] == 1
    assert stats["GET /api/agents/{agent_id}"]["error_count"] == 0
