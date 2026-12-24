"""PRD-221 S8 — digest snapshot builder tests (pure: ActivityService mocked).

Locks the state-hash contract (stable under feed reordering; changes when a
needs-attention item appears) and the plain-language shape (names + reasons,
no raw event payloads), plus the deterministic fallback digest.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

# CI collection-order guard (see PR #434).
import sys as _sys_guard  # noqa: E402
for _name in [n for n, m in list(_sys_guard.modules.items())
              if (n == "modules" or n.startswith("modules.")
                  or n == "consumers" or n.startswith("consumers.")
                  or n == "services" or n.startswith("services."))
              and getattr(m, "__spec__", None) is None]:
    _sys_guard.modules.pop(_name, None)

import services.workspace_digest as wd  # noqa: E402


def _mock_service(monkeypatch, items, stats=None):
    svc = MagicMock()
    svc.get_stats.return_value = stats or {
        "working_now": 0, "completed_today": 0,
        "needs_attention": 0, "channels_live": 0, "period": "1d",
    }
    svc.get_feed.return_value = {"items": items, "total": len(items),
                                 "limit": 50, "offset": 0}
    monkeypatch.setattr(wd, "ActivityService", lambda db, ws: svc)
    return svc


def _item(id_, type_, status, name="thing", **extra):
    return {"id": id_, "type": type_, "status": status, "name": name, **extra}


def test_digest_hash_stable_under_reordering(monkeypatch):
    items_a = [_item("1", "mission", "running"), _item("2", "task", "completed")]
    items_b = list(reversed(items_a))
    _mock_service(monkeypatch, items_a)
    h1 = wd.build_digest_snapshot(MagicMock(), "ws")["state_hash"]
    _mock_service(monkeypatch, items_b)
    h2 = wd.build_digest_snapshot(MagicMock(), "ws")["state_hash"]
    assert h1 == h2


def test_digest_hash_changes_on_new_attention(monkeypatch):
    base = [_item("1", "mission", "running")]
    _mock_service(monkeypatch, base)
    h1 = wd.build_digest_snapshot(MagicMock(), "ws")["state_hash"]
    _mock_service(monkeypatch, base + [_item("2", "mission", "failed")])
    h2 = wd.build_digest_snapshot(MagicMock(), "ws")["state_hash"]
    assert h1 != h2


def test_digest_hash_changes_on_status_flip(monkeypatch):
    _mock_service(monkeypatch, [_item("1", "mission", "running")])
    h1 = wd.build_digest_snapshot(MagicMock(), "ws")["state_hash"]
    _mock_service(monkeypatch, [_item("1", "mission", "failed")])
    h2 = wd.build_digest_snapshot(MagicMock(), "ws")["state_hash"]
    assert h1 != h2


def test_digest_hash_changes_when_a_channel_goes_live_or_stops(monkeypatch):
    hashes = []
    for live in (0, 1):
        _mock_service(monkeypatch, [], stats={**READ_STATS, "channels_live": live})
        hashes.append(wd.build_digest_snapshot(MagicMock(), "ws")["state_hash"])
    assert hashes[0] != hashes[1]


def test_digest_snapshot_is_plain(monkeypatch):
    items = [
        _item("1", "mission", "failed", name="Outreach",
              error_message="No email account connected",
              parts=[{"secret": "raw event payload"}]),
        _item("2", "task", "running", name="Research"),
        _item("3", "task", "completed", name="Summary"),
    ]
    _mock_service(monkeypatch, items, stats={
        "working_now": 1, "completed_today": 1,
        "needs_attention": 1, "channels_live": 2, "period": "1d",
    })
    snap = wd.build_digest_snapshot(MagicMock(), "ws")

    assert snap["needs_attention"] == [
        {"name": "Outreach", "reason": "No email account connected"}
    ]
    assert snap["needs_attention_count"] == 1
    assert {"name": "Research", "type": "task"} in snap["active"]
    assert {"name": "Summary", "type": "task"} in snap["recent_completions"]
    # no raw event payload leaks into the snapshot
    assert "raw event payload" not in repr(snap)
    assert snap["counts"]["working_now"] == 1


READ_STATS = {"working_now": 3, "completed_today": 1, "needs_attention": 0, "channels_live": 2}
RUNNING_UNREAD = "How much work is running could not be read just now."
COMPLETED_UNREAD = "How much was completed could not be read just now."


def _snapshot_without(monkeypatch, *unread):
    """The snapshot of a quiet feed, where the stats could not read the counts named."""
    stats = {name: count for name, count in READ_STATS.items() if name not in unread}
    _mock_service(monkeypatch, [], stats={**stats, "period": "1d"})
    return wd.build_digest_snapshot(MagicMock(), "ws")


@pytest.mark.parametrize("unread, said", [
    ((), "3 items working now, 1 completed."),
    (("working_now",), f"{RUNNING_UNREAD} 1 completed."),
    (("completed_today",), f"3 items working now. {COMPLETED_UNREAD}"),
    (("working_now", "completed_today"), f"{RUNNING_UNREAD} {COMPLETED_UNREAD}"),
])
def test_the_fallback_says_each_count_it_has_and_names_each_it_has_not(monkeypatch, unread, said):
    text = wd.render_fallback_digest(_snapshot_without(monkeypatch, *unread))
    assert text == f"{said} Nothing needs your attention."


def test_the_fallback_says_nothing_runs_when_only_the_completed_count_is_unread():
    text = wd.render_fallback_digest({"counts": {"working_now": 0}, "needs_attention": []})
    assert text.startswith(f"Nothing is running right now. {COMPLETED_UNREAD}")


def test_a_snapshot_says_which_count_could_not_be_read(monkeypatch):
    counts = _snapshot_without(monkeypatch, "completed_today")["counts"]
    assert counts == {"working_now": 3, "completed": "could not be read just now", "needs_attention": 0,
                      "channels_live": 2}


def test_an_unread_count_changes_the_hash_until_it_can_be_read_again(monkeypatch):
    read = _snapshot_without(monkeypatch)["state_hash"]
    no_running = _snapshot_without(monkeypatch, "working_now")["state_hash"]
    no_completed = _snapshot_without(monkeypatch, "completed_today")["state_hash"]

    assert len({read, no_running, no_completed}) == 3
    assert _snapshot_without(monkeypatch)["state_hash"] == read


def test_attention_reason_falls_back_when_no_error(monkeypatch):
    _mock_service(monkeypatch, [_item("1", "mission", "failed", name="X")])
    snap = wd.build_digest_snapshot(MagicMock(), "ws")
    assert snap["needs_attention"][0]["reason"] == "Stopped and needs a look."


def test_fallback_digest_names_attention_item():
    snap = {
        "counts": {"working_now": 2, "completed": 1},
        "needs_attention": [{"name": "Outreach", "reason": "No email account connected"}],
    }
    text = wd.render_fallback_digest(snap)
    assert "Outreach" in text
    assert "No email account connected" in text
    assert "2 items working now" in text


def test_fallback_digest_quiet_workspace():
    text = wd.render_fallback_digest({"counts": {"working_now": 0, "completed": 0},
                                      "needs_attention": []})
    assert "Nothing is running" in text
    assert "Nothing needs your attention" in text
