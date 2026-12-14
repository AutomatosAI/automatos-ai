"""Shared fixtures for the PRD-303 product room tests (``test_prd303_product_room_*``).

They build on the ``world`` of ``tests/helpers_prd289_rooms.py`` (real Postgres, the savepoint session, two
workspaces ``home`` and ``away``, people with their roles, a people's room ``world.room``) and add, in ``home``:

* a real server key (``ApiKeyService``, as the key tests make theirs) holding the three room scopes, as the
  context the gate would bind for it (``product.key``); the gate itself is tested on its own
  (``test_prd303_product_room_gate.py``), so the routes' scope dependencies stand in as that context;
* two lean agents, ``coach`` and ``helper`` (``product.coach``, with ``.id`` and ``.public_id``), and a lean
  agent of ``away`` (``product.elsewhere``);
* the consent records of two end users, ``player-7`` and ``player-8`` (``product.records``);
* a client on both product routers (``product.client``), with ``PRODUCTS_ENABLED`` and ``LEAN_TURNS_ENABLED`` on.

``make_product_room`` makes a room through the route; ``people_client`` is a client on the people's room routers
as one of ``world``'s people.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS
from typing import Any, Dict, Optional, Sequence

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from config import config
from core.auth.dependencies import RequestContext, UserContext
from core.auth.scopes import ROOMS_MANAGE, ROOMS_POST, ROOMS_READ
from core.database.database import get_db
from tests.helpers_prd289_rooms import agent, settle

LEAN = {"runtime_profile": "lean"}
ROOM_SCOPES = (ROOMS_READ, ROOMS_POST, ROOMS_MANAGE)
ROUTE = "/api/product-rooms"


@pytest.fixture
def products_on(monkeypatch):
    """Products and lean turns switched on (rooms: ``rooms_on``)."""
    monkeypatch.setattr(config, "PRODUCTS_ENABLED", True)
    monkeypatch.setattr(config, "LEAN_TURNS_ENABLED", True)


def server_key(db: Any, workspace_id: Any, scopes: Sequence[str] = ROOM_SCOPES) -> RequestContext:
    """A real server key of ``workspace_id`` holding ``scopes``, as the context the gate binds for it."""
    from core.services.api_key_service import ApiKeyService

    made = ApiKeyService.create_api_key(db, workspace_id, "acme backend", key_type="server", permissions=list(scopes))
    return RequestContext(workspace_id=workspace_id, user=UserContext(id=f"sdk:{made['id']}", system_role="service"),
                          auth_type="sdk_key", api_key_id=str(made["id"]))


def lean_agent(db: Any, workspace_id: Any, name: str, *, configuration: Optional[Dict[str, Any]] = None) -> NS:
    """An agent with a public id (the helper's insert gives none); lean unless ``configuration`` says otherwise."""
    agent_id = agent(db, workspace_id, name, configuration=LEAN if configuration is None else configuration)
    public_id = db.execute(text("UPDATE agents SET public_id = gen_random_uuid() WHERE id = :id RETURNING public_id"),
                           {"id": agent_id}).scalar_one()
    return NS(id=agent_id, public_id=str(public_id), name=name)


def consent(db: Any, workspace_id: Any, end_user_id: str) -> str:
    """The end user's consent record in the workspace (``PUT /api/memory/end-users/{id}``'s row); its id."""
    return str(db.execute(text(
        "INSERT INTO end_users (id, workspace_id, end_user_id) VALUES (gen_random_uuid(), CAST(:w AS uuid), :e) "
        "RETURNING id"), {"w": str(workspace_id), "e": end_user_id}).scalar_one())


def product_client(db: Any, ctx: Any) -> TestClient:
    """A client on both product routers, each room scope's dependency answering ``ctx``."""
    from api import product_rooms, product_rooms_posts

    app = FastAPI()
    app.include_router(product_rooms.router)
    app.include_router(product_rooms_posts.router)
    for dependency in (product_rooms.READ_KEY, product_rooms.POST_KEY, product_rooms.MANAGE_KEY):
        app.dependency_overrides[dependency] = lambda: ctx
    app.dependency_overrides[get_db] = lambda: db
    return TestClient(app)


@pytest.fixture
def product(world, products_on) -> NS:
    """``home``'s product: its key, two lean agents, two end users with consent, and a client as the key."""
    db = world.db
    key = server_key(db, world.home)
    p = NS(key=key, coach=lean_agent(db, world.home, "Coach"), helper=lean_agent(db, world.home, "Helper"),
           elsewhere=lean_agent(db, world.away, "Elsewhere"),
           records={"player-7": consent(db, world.home, "player-7"), "player-8": consent(db, world.home, "player-8")})
    settle(db)
    p.client = product_client(db, key)
    return p


def end_user(end_user_id: str, name: str) -> Dict[str, Any]:
    return {"type": "end_user", "id": end_user_id, "name": name}


def an_agent(public_id: str) -> Dict[str, Any]:
    return {"type": "agent", "id": public_id}


def make_product_room(product: NS, *members: Dict[str, Any], title: str = "Coaching") -> Dict[str, Any]:
    """A product room made through the route, with ``members`` (default: player-7 as Ana, and Coach)."""
    chosen = list(members) or [end_user("player-7", "Ana"), an_agent(product.coach.public_id)]
    made = product.client.post(ROUTE, json={"title": title, "members": chosen})
    assert made.status_code == 201, made.text
    return made.json()


def people_client(world: NS, who: str) -> TestClient:
    """A client on the people's room routers as one of ``world``'s people."""
    from tests.helpers_prd289_rooms import as_

    return as_(world, who)


def service_user_of(db: Any, key: Any) -> Optional[int]:
    return db.execute(text("SELECT service_user_id FROM sdk_api_keys WHERE id = CAST(:k AS uuid)"),
                      {"k": str(key.api_key_id)}).scalar()


def room_uuid(room: Dict[str, Any]) -> uuid.UUID:
    return uuid.UUID(room["id"])


__all__ = ["LEAN", "ROOM_SCOPES", "ROUTE", "an_agent", "consent", "end_user", "lean_agent", "make_product_room",
           "people_client", "product", "product_client", "products_on", "room_uuid", "server_key", "service_user_of"]
