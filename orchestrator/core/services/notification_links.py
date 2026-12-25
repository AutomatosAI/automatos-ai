"""The web address a notice opens, for the messages sent to Telegram, Slack and webhooks (#1071).

The bell picks the page for a notice's ``link_type`` in the browser (``linkFor`` in
``frontend/components/notifications/notification-bell.tsx``). A message outside the app needs the same page as a
full address, so this is that table for the server. ``test_notification_links.py`` reads the bell's cases and
fails when one is missing here.

``None`` means the message carries no link: the notice opens nothing, or ``FRONTEND_URL`` is not an address
another device can open (unset, malformed, or this machine's own name on a local install).
"""
from __future__ import annotations

from ipaddress import ip_address
from typing import Mapping, Optional, Tuple
from urllib.parse import quote, urlsplit

from config import config

WEB_SCHEMES = frozenset({"http", "https"})
LOCAL_NAME = "localhost"
ID = "{id}"

# link_type -> (the page for one item, the page when the notice names none).
PAGES: Mapping[str, Tuple[str, str]] = {
    "task": (f"/command-center/board?task_id={ID}", "/command-center/board"),
    "mission": (f"/assignments?tab=missions&mission={ID}", "/assignments?tab=missions"),
    "workflow": (f"/assignments?tab=workflows&workflow={ID}", "/assignments?tab=workflows"),
    "workflow_run": (f"/assignments?tab=workflows&run={ID}", "/assignments?tab=workflows"),
    "playbook": (f"/assignments?tab=playbooks&execution={ID}", "/assignments?tab=playbooks"),
    "heartbeat": ("/command-center/activity", "/command-center/activity"),
    "trigger": ("/command-center/activity", "/command-center/activity"),
    "report": (f"/command-center/activity?report={ID}", "/command-center/activity"),
    "agent": (f"/agents/{ID}", "/agents"),
    "approval_grant": ("/command-center/governance", "/command-center/governance"),
    "watch": ("/command-center/watchlist", "/command-center/watchlist"),
    "content_report": ("/command-center/governance", "/command-center/governance"),
    "chat": (f"/chat?chatId={ID}", "/chat"),
    "room": (f"/rooms?room={ID}", "/rooms"),
    "question": (f"/command-center/board?question={ID}", "/command-center/questions"),
    "social_post": (f"/deliverables?tab=socials&post={ID}", "/deliverables?tab=socials"),
    "social_plan": (f"/deliverables?tab=socials&view=plans&plan={ID}", "/deliverables?tab=socials&view=plans"),
    "social_batch": ("/deliverables?tab=socials&view=queue", "/deliverables?tab=socials&view=queue"),
    "social_posted": (f"/deliverables?tab=socials&view=posted&plan={ID}", "/deliverables?tab=socials&view=posted"),
    # Summary is the Command Center's own address, with no section after it.
    "suggestion": (f"/command-center?suggestion={ID}", "/command-center"),
    "app_connection": (f"/tools?app={ID}", "/tools"),
    "model_key": ("/settings/models", "/settings/models"),
    "model": ("/settings/models", "/settings/models"),
    "server_key": ("/settings/api-keys", "/settings/api-keys"),
    "spending_limit": ("/settings/limits", "/settings/limits"),
    "dashboard": (f"/dashboards/{ID}", "/dashboards"),
}


def _only_this_machine(host: str) -> bool:
    """Whether ``host`` names the machine itself, which opens nothing on a phone."""
    host = host.rstrip(".")  # "localhost." is the same name, written in full
    if host == LOCAL_NAME or host.endswith(f".{LOCAL_NAME}"):
        return True
    try:
        address = ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified


def _web_base() -> Optional[str]:
    """``FRONTEND_URL`` without its trailing slash, or None when another device cannot open it."""
    base = (config.FRONTEND_URL or "").strip().rstrip("/")
    try:
        parts = urlsplit(base)
        host, _port = parts.hostname, parts.port  # a port that is no number raises
    except ValueError:
        return None
    if parts.scheme.lower() not in WEB_SCHEMES or not host or _only_this_machine(host):
        return None
    if parts.query or parts.fragment:  # a page added after either is not the page opened
        return None
    return base


def notice_path(link_type: Optional[str], link_id: Optional[str]) -> Optional[str]:
    """The page inside the app a notice opens, or None when it opens nothing."""
    pages = PAGES.get(link_type or "")
    if pages is None:
        return None
    one, all_of_them = pages
    return one.replace(ID, quote(str(link_id), safe="")) if link_id else all_of_them


def notice_url(link_type: Optional[str], link_id: Optional[str]) -> Optional[str]:
    """The full address a notice opens, or None when the message should carry no link."""
    path = notice_path(link_type, link_id)
    base = _web_base() if path else None
    return f"{base}{path}" if base else None


__all__ = ["PAGES", "notice_path", "notice_url"]
