"""A validation error never repeats a picture's data (PRD-310).

A server key's chat turn and a product room's post may carry a picture as base64 in the body (``picture``).
FastAPI's 422 for a body that fails validation lists each error with its ``input``, and for an error on the
body itself (a missing field, a rule over the whole body) that input is the whole body: a picture sent with
anything else wrong would come back in the answer, and be in whatever logs that answer.

The field is checked in code (``modules.attachments.turn_picture``), so no error is raised ON it. This handler
covers the rest, on the two routes that take the field (``PICTURE_ROUTES``) only: an error whose location names
``picture``, or whose input holds a ``picture`` key, is answered without its ``input``. Every other 422, and every
422 of any other route, is FastAPI's own, unchanged.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Mapping, Sequence

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

PICTURE_FIELD = "picture"
INPUT_KEY = "input"
# How deep into an error's input a picture key is looked for: the body, a message in it, a part of that.
SEARCH_DEPTH = 4
# The routes whose body may carry ``picture``: a server key's chat turn and a product room's post.
PICTURE_METHOD = "POST"
PICTURE_ROUTES = (re.compile(r"/api/chat"), re.compile(r"/api/product-rooms/[^/]+/messages"))


def takes_a_picture(method: str, path: str) -> bool:
    """Whether the route a request reached is one whose body may carry ``picture``."""
    return method == PICTURE_METHOD and any(route.fullmatch(path) for route in PICTURE_ROUTES)


def _holds_a_picture(value: Any, depth: int = SEARCH_DEPTH) -> bool:
    """Whether ``value`` (an error's input) holds a ``picture`` key, at most ``depth`` levels in."""
    if depth <= 0:
        return False
    if isinstance(value, Mapping):
        return PICTURE_FIELD in value or any(_holds_a_picture(item, depth - 1) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_holds_a_picture(item, depth - 1) for item in value)
    return False


def names_a_picture(error: Mapping[str, Any]) -> bool:
    """Whether a validation error is about a picture, or would repeat one: its location names it, or its input
    holds it."""
    return PICTURE_FIELD in (error.get("loc") or ()) or _holds_a_picture(error.get(INPUT_KEY))


def without_pictures(errors: Sequence[Mapping[str, Any]]) -> list:
    """``errors`` with the input left out of every one that names a picture (new dicts; the rest as they are)."""
    return [{k: v for k, v in error.items() if k != INPUT_KEY} if names_a_picture(error) else error
            for error in errors]


async def picture_safe_validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """FastAPI's own 422, except that on a route that takes a picture no error in it repeats one."""
    errors = exc.errors()
    if not takes_a_picture(request.method, request.url.path) or not any(names_a_picture(e) for e in errors):
        return await request_validation_exception_handler(request, exc)
    content: Dict[str, Any] = {"detail": jsonable_encoder(without_pictures(errors))}
    return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content=content)


def install_picture_safe_validation(app: FastAPI) -> None:
    """Answer the app's validation errors through ``picture_safe_validation_handler``."""
    app.add_exception_handler(RequestValidationError, picture_safe_validation_handler)


__all__ = ["install_picture_safe_validation", "names_a_picture", "picture_safe_validation_handler", "takes_a_picture",
           "without_pictures"]
