"""What a git skill source's record shows to the caller who reads it.

Every member of a workspace reads the install's git skill sources (``GET /api/v1/skills/sources``
and ``GET /api/v1/skills/sources/{id}``). The server's cache path and the stored text of the last
sync error are shown only to a platform admin, the caller the import route accepts; every other
member reads them as null, and the keys stay in the answer.
"""
from __future__ import annotations

from typing import Any, Callable, Dict

from fastapi import HTTPException
from sqlalchemy import inspect as sa_inspect

ADMIN_ONLY_FIELDS = ("local_cache_path", "last_sync_error")

# The lanes that are an admin's by themselves: the install's admin API key (``api_key``) and the
# anonymous lane the local edition's operator signs in on. A caller on any other lane (a person,
# a paired device, a server key) is an admin only by its role.
ADMIN_LANES = ("api_key", "anonymous")


def _without_admin_fields(source: Any) -> Dict[str, Any]:
    """The source's column values as a new dict, with the admin-only fields set to None."""
    values = {attr.key: getattr(source, attr.key) for attr in sa_inspect(source).mapper.column_attrs}
    return {**values, **{field: None for field in ADMIN_ONLY_FIELDS}}


def source_for_caller(source: Any, ctx: Any, assert_admin: Callable[[Any], None]) -> Any:
    """``source`` as this caller reads it: whole for a caller ``assert_admin`` accepts, else with
    the server's cache path and the last sync error read as null."""
    try:
        assert_admin(ctx)
    except HTTPException:
        return _without_admin_fields(source)
    return source
