"""What every ``/api/rooms`` route shares (PRD-289 Wave 1, US-103).

* ``rooms_enabled``: the routers' first dependency. Every route answers 404 while ``ROOMS_ENABLED`` is off,
  before anything else is read (``api/products.py``'s pattern for ``PRODUCTS_ENABLED``).
* ``product_rooms_enabled``: the same for ``/api/product-rooms`` (PRD-303), on while ``ROOMS_ENABLED`` and
  ``PRODUCTS_ENABLED`` are both on.
* The permission each route is gated by, for ``require_workspace_permission``.
* ``the_person``: the caller's ``users.id``; 403 for a caller that is no person (a server key, a widget key
  or a widget turn). The routes that open a room by id refuse those through ``services.rooms.access``.
* ``refusal``: a refusal from the room services as a 4xx with its own message, never a 500; a change
  whose audit row could not be written (``RoomNotSaved``, rolled back whole) as a 503 to try again.
"""
from __future__ import annotations

from typing import Any, Optional

from fastapi import HTTPException, status

from config import config
from services.rooms.access import caller_person_id
from services.rooms.audit import RoomNotSaved
from services.rooms.members import ALREADY_A_MEMBER, person_membership

CREATE_ROOMS = "rooms:create"
READ_ROOMS = "rooms:read"
POST_IN_ROOMS = "rooms:post"
NOT_FOUND = "Not found"
PEOPLE_ONLY = "Rooms are for people signed in to this workspace."


def rooms_enabled() -> None:
    """404 while rooms are switched off."""
    if not config.ROOMS_ENABLED:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_FOUND)


def product_rooms_enabled() -> None:
    """404 unless rooms and products are both switched on: the first dependency of the product rooms' routers
    (PRD-303 §5.3)."""
    if not (config.ROOMS_ENABLED and config.PRODUCTS_ENABLED):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_FOUND)


def the_person(db: Any, ctx: Any) -> int:
    """The caller's ``users.id``; 403 for a caller that is no person."""
    user_id = caller_person_id(db, ctx)
    if user_id is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=PEOPLE_ONLY)
    return user_id


def refusal(refused: Exception) -> HTTPException:
    """A room service's refusal: 409 for a member who is already one, 503 for a change that could not be
    saved, 422 for anything else."""
    message = str(refused)
    if isinstance(refused, RoomNotSaved):
        return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=message)
    code = status.HTTP_409_CONFLICT if message == ALREADY_A_MEMBER else status.HTTP_422_UNPROCESSABLE_ENTITY
    return HTTPException(status_code=code, detail=message)


def my_membership(db: Any, room: Any, user_id: Optional[int]) -> Any:
    """The person's active membership of the room now (its role, whether it is muted), or None when they
    are not a member."""
    return person_membership(db, room.id, user_id) if user_id is not None else None


__all__ = [
    "CREATE_ROOMS",
    "PEOPLE_ONLY",
    "POST_IN_ROOMS",
    "READ_ROOMS",
    "my_membership",
    "product_rooms_enabled",
    "refusal",
    "rooms_enabled",
    "the_person",
]
