"""A router with a route that answers OPTIONS, which a built-in route may not: core answers a preflight itself."""

from fastapi import APIRouter, Depends

MODULE_ID = "acme.options"
PATH = "/things"


def register(host) -> None:
    """One gated OPTIONS route."""
    router = APIRouter()

    @router.options(PATH, dependencies=[Depends(host.permission("read"))])
    def options_things() -> dict:
        return {}

    host.add_routes(router)
