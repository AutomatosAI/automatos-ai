"""The throwaway module's routes: a GET any reader may call and a POST that needs ``write`` (an editor and up, D16).

Each route names its permission gate through the host, as every built-in route must. Mounted, they are served at
``/api/m/acme/throwaway/things``.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends

from core.auth.dependencies import RequestContext

THINGS = "/things"
READ = "read"
WRITE = "write"


def build_router(host) -> APIRouter:
    """The module's own router, with no prefix of core's."""
    router = APIRouter()

    @router.get(THINGS)
    def list_things(ctx: RequestContext = Depends(host.permission(READ))) -> dict:
        return {"module": host.module_id, "workspace_id": str(ctx.workspace_id), "things": []}

    @router.post(THINGS, status_code=201)
    def make_thing(ctx: RequestContext = Depends(host.permission(WRITE))) -> dict:
        return {"module": host.module_id, "workspace_id": str(ctx.workspace_id), "made": True}

    return router
