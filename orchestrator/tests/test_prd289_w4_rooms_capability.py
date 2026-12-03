"""PRD-289 Wave 4 (US-401): the discovery document tells Automatos Go whether this install has rooms.

* ``rooms`` is in ``capabilities`` only while ``ROOMS_ENABLED`` is on, in every edition; off, the
  document is what it was (no other name added or taken away).
* Like every capability, it is mapped to its first live route (``GET /api/rooms``), and it names every
  room route the app calls (``CAPABILITY_ROUTE_SETS["rooms"]``: the list, a room with its members, its
  messages, posting, the members, leaving and muting), each one served by the room routers and listed in
  the committed route manifest.
* Nothing else in the document changes.

No database: the discovery route's own app (``api/well_known.py``) and the room routers' declared routes.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import rooms, rooms_members, well_known
from config import config
from services.mobile import discovery
from services.push import consent

ORCH = Path(__file__).resolve().parents[1]
DISCOVERY = "/.well-known/automatos.json"
FRONTEND = "https://studio.prd289w4.test"
PUBLIC_API_HOST = "api.prd289w4.test"
SECTIONS = {"schema", "name", "edition", "api_url", "web_url", "auth", "pairing", "push", "capabilities"}
ROOM_ROUTES = (
    ("GET", "/api/rooms"),
    ("GET", "/api/rooms/{room_id}"),
    ("GET", "/api/rooms/{room_id}/messages"),
    ("POST", "/api/rooms/{room_id}/messages"),
    ("POST", "/api/rooms/{room_id}/members"),
    ("DELETE", "/api/rooms/{room_id}/members"),
    ("POST", "/api/rooms/{room_id}/leave"),
    ("POST", "/api/rooms/{room_id}/mute"),
    ("DELETE", "/api/rooms/{room_id}/mute"),
)


@pytest.fixture
def client(monkeypatch) -> TestClient:
    """The discovery route on a local install (no Clerk key needed), its addresses set."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "FRONTEND_URL", FRONTEND)
    monkeypatch.setattr(config, "PUBLIC_API_HOST", PUBLIC_API_HOST)
    monkeypatch.setattr(config, "LOCAL_REMOTE_ACCESS", "off")
    # The operator has not answered "Send notifications through Expo?" (no settings row).
    monkeypatch.setattr(consent, "get_system_setting", lambda category, key, default=None: default)
    application = FastAPI()
    application.include_router(well_known.router)
    return TestClient(application)


def _document(client: TestClient) -> dict:
    answer = client.get(DISCOVERY)
    assert answer.status_code == 200, answer.text
    return answer.json()


def _served() -> set:
    """Every (method, path) the two room routers declare."""
    return {(method, route.path) for router in (rooms.router, rooms_members.router)
            for route in router.routes for method in getattr(route, "methods", set()) - {"HEAD", "OPTIONS"}}


# --------------------------------------------------------------------------- on and off


def test_rooms_is_listed_while_rooms_are_on(client, monkeypatch):
    monkeypatch.setattr(config, "ROOMS_ENABLED", True)

    assert "rooms" in _document(client)["capabilities"]
    assert "rooms" in discovery.offered_capabilities()


def test_rooms_is_not_listed_while_rooms_are_off(client, monkeypatch):
    monkeypatch.setattr(config, "ROOMS_ENABLED", False)

    assert "rooms" not in _document(client)["capabilities"]
    assert "rooms" not in discovery.offered_capabilities()


@pytest.mark.parametrize("edition", ["local", "enterprise"])
def test_the_switch_adds_rooms_and_changes_nothing_else(client, monkeypatch, edition):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    monkeypatch.setattr(config, "ENTERPRISE_DEVICE_PAIRING", "true")
    monkeypatch.setattr(config, "ROOMS_ENABLED", False)
    off = _document(client)
    monkeypatch.setattr(config, "ROOMS_ENABLED", True)
    on = _document(client)

    assert set(on) == set(off) == SECTIONS
    assert on["capabilities"] == sorted([*off["capabilities"], "rooms"])
    assert {key: value for key, value in on.items() if key != "capabilities"} == {
        key: value for key, value in off.items() if key != "capabilities"}


def test_the_switch_is_read_on_every_call():
    assert discovery.CONFIGURED_CAPABILITIES["rooms"] is discovery.rooms_enabled


# --------------------------------------------------------------------------- the routes it names


def test_rooms_is_mapped_to_the_list_and_names_every_room_route_the_app_calls():
    assert discovery.CAPABILITY_ROUTES["rooms"] == ("GET", "/api/rooms")
    assert discovery.CAPABILITY_ROUTE_SETS["rooms"] == ROOM_ROUTES
    assert discovery.CAPABILITY_ROUTE_SETS["rooms"][0] == discovery.CAPABILITY_ROUTES["rooms"]


def test_every_route_it_names_is_served_by_the_room_routers():
    for name, routes in discovery.CAPABILITY_ROUTE_SETS.items():
        assert set(routes) <= _served(), name


def test_every_route_it_names_is_in_the_route_manifest():
    manifest = json.loads((ORCH / "reports" / "route-manifest.json").read_text(encoding="utf-8"))
    listed = {(route["method"], route["path"]) for route in manifest["routes"]}
    for name, routes in discovery.CAPABILITY_ROUTE_SETS.items():
        assert set(routes) <= listed, name
