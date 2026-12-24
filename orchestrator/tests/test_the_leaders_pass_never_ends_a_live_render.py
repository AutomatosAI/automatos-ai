"""The leader's pass ends a render only once no worker can still be running it.

It runs every few minutes while other workers render, so ``BOOT_REAPER_STALE_MINUTES`` alone is not
enough: set shorter than a render's own limit (``SOCIALS_RENDER_MAX_WAIT_SECONDS``), it would fail a
post whose render then finishes and is thrown away. The longer of the two decides.

On the harness of ``tests/test_prd251w1_render_lifecycle.py``.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import tests.test_prd251w1_render_lifecycle as harness
from core.boot import reaper
from modules.socials import schedule_jobs

env = harness.env


@pytest.mark.parametrize("stale_minutes, render_limit_seconds, ended_after_minutes", [
    (20, 1500, 30),  # the render's limit and the margin decide
    (30, 3600, 65),
    (60, 1500, 60),  # the stale cutoff decides
])
def test_a_render_ends_past_the_longer_of_the_cutoff_and_its_own_limit(
    env, monkeypatch, stale_minutes, render_limit_seconds, ended_after_minutes,
):
    monkeypatch.setattr(reaper, "record_error", MagicMock())
    live, lost = harness._renderable(env), harness._renderable(env)
    for post in (live, lost):
        harness._start(env, post)
    for config in (reaper.config, schedule_jobs.config):
        monkeypatch.setattr(config, "BOOT_REAPER_STALE_MINUTES", stale_minutes)
        monkeypatch.setattr(config, "SOCIALS_RENDER_MAX_WAIT_SECONDS", render_limit_seconds)
    now = datetime.now(timezone.utc)
    harness._rendering_since(env, live, now - timedelta(minutes=ended_after_minutes - 1))
    harness._rendering_since(env, lost, now - timedelta(minutes=ended_after_minutes + 1))

    result = schedule_jobs.reconcile(SimpleNamespace(running=True, get_jobs=list), env.session)

    assert result["ended"] == 1
    assert [harness._post(env, post["id"]).status for post in (live, lost)] == ["rendering", "failed"]
