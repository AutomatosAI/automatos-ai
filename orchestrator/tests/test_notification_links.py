"""#1071: a message sent outside the app ends in a real address, or in no link line at all."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from config import config
from core.services import notification_links as links
from core.services.notification_dispatcher import NotificationDispatcher

SITE = "https://app.example.com"
BELL = Path(__file__).resolve().parents[2] / "frontend/components/notifications/notification-bell.tsx"


@pytest.fixture
def site(monkeypatch):
    monkeypatch.setattr(config, "FRONTEND_URL", f"{SITE}/")


def _message(url):
    return NotificationDispatcher._format_external_message(
        title="Report ready", status="ok", agent_name="Runner", message="Done.", url=url)


@pytest.mark.parametrize("link_type, link_id, path", [
    ("task", "42", "/command-center/board?task_id=42"),
    ("task", None, "/command-center/board"),
    ("question", "7", "/command-center/board?question=7"),
    ("report", "9", "/command-center/activity?report=9"),
    ("suggestion", "s1", "/command-center?suggestion=s1"),
    ("room", "r1", "/rooms?room=r1"),
    ("dashboard", "d1", "/dashboards/d1"),
    ("workflow", "w1", "/assignments?tab=workflows&workflow=w1"),
    ("workflow_run", "r1", "/assignments?tab=workflows&run=r1"),
    ("model_key", "openai", "/settings/models"),
])
def test_a_notice_opens_the_page_the_bell_opens(site, link_type, link_id, path):
    assert links.notice_url(link_type, link_id) == f"{SITE}{path}"


def test_an_id_cannot_change_the_address(site):
    assert links.notice_url("dashboard", "../x?y=1#z") == f"{SITE}/dashboards/..%2Fx%3Fy%3D1%23z"


@pytest.mark.parametrize("link_type", [None, "", "no_such_type"])
def test_a_notice_that_opens_nothing_has_no_address(site, link_type):
    assert links.notice_url(link_type, "1") is None


@pytest.mark.parametrize("base", [
    "", "http://localhost:3000", "http://app.localhost", "http://127.0.0.1:3000", "http://[::1]:3000",
    "http://0.0.0.0:3000", "app.example.com", "ftp://app.example.com", "http://[bad",
    "http://localhost.:3000", "http://app.example.com:abc", "https://app.example.com/?from=mail",
    "https://app.example.com/#home",
])
def test_an_address_no_other_device_can_open_is_not_sent(monkeypatch, base):
    monkeypatch.setattr(config, "FRONTEND_URL", base)
    assert links.notice_url("task", "42") is None


def test_the_message_ends_in_the_address_or_in_no_link_line():
    with_link = _message(f"{SITE}/command-center/board?task_id=42").splitlines()
    assert with_link[-1] == f"🔗 {SITE}/command-center/board?task_id=42"
    without = _message(None)
    assert "🔗" not in without and "pending" not in without
    assert without.splitlines()[-1] == "Done."


def test_every_page_the_bell_knows_is_known_here():
    source = BELL.read_text(encoding="utf-8")
    routing = source[source.index("function secondaryLinkFor"):source.index("function statusDotClass")]
    cases = set(re.findall(r"case '([a-z_]+)':", routing))
    assert cases, "the bell's cases were not found: has linkFor moved?"
    assert cases == set(links.PAGES)
