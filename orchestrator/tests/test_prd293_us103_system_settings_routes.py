"""PRD-293 US-103: the system-settings routes no screen calls are gone; the ones the screens use remain."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

from api import system_settings as settings_api  # noqa: E402
from core.models.system_settings import SettingCategory  # noqa: E402

REMOVED_ROUTES = {
    ("GET", "/api/system-settings/categories"),
    ("GET", "/api/system-settings/stats"),
    ("GET", "/api/system-settings/{setting_id}"),
    ("DELETE", "/api/system-settings/{setting_id}"),
}

KEPT_ROUTES = {
    ("GET", "/api/system-settings/"),
    ("GET", "/api/system-settings/by-category"),
    ("POST", "/api/system-settings/bulk-update"),
    ("POST", "/api/system-settings/reset-to-defaults"),
}

REMOVED_CATEGORIES = {"performance", "security", "backups", "monitoring"}


def _router_routes() -> set[tuple[str, str]]:
    return {
        (method, route.path)
        for route in settings_api.router.routes
        for method in (route.methods or set())
    }


def test_the_routes_no_screen_calls_are_not_on_the_router():
    assert not (REMOVED_ROUTES & _router_routes())


def test_the_routes_the_screens_use_are_still_on_the_router():
    assert KEPT_ROUTES <= _router_routes()


def test_the_categories_nothing_reads_are_not_setting_categories():
    assert not (REMOVED_CATEGORIES & {category.value for category in SettingCategory})
    assert SettingCategory.BACKEND_API_KEYS.value == "backend_api_keys"
