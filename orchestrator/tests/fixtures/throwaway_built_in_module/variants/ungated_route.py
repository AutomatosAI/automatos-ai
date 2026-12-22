"""A router with one route that names no permission gate: mounting it stops start-up."""

from fastapi import APIRouter, Depends

MODULE_ID = "acme.ungated"
PATH = "/open"


def register(host) -> None:
    """A gated GET, and a POST with no gate."""
    router = APIRouter()

    @router.get(PATH, dependencies=[Depends(host.permission("read"))])
    def read_open() -> dict:
        return {}

    @router.post(PATH)
    def write_open() -> dict:
        return {}

    host.add_routes(router)
