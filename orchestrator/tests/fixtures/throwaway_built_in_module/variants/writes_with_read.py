"""A router with a POST that needs only the ``read`` key, which every viewer holds: mounting it stops start-up."""

from fastapi import APIRouter, Depends

MODULE_ID = "acme.writesread"
PATH = "/things"


def register(host) -> None:
    """A GET and a POST, both gated by ``read`` only."""
    router = APIRouter()

    @router.get(PATH, dependencies=[Depends(host.permission("read"))])
    def read_things() -> dict:
        return {}

    @router.post(PATH, dependencies=[Depends(host.permission("read"))])
    def write_things() -> dict:
        return {}

    host.add_routes(router)
