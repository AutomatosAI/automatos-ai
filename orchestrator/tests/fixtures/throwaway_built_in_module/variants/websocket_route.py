"""A router with a websocket route, which a built-in router may not hold: it would not carry the module's gate."""

from fastapi import APIRouter, WebSocket

MODULE_ID = "acme.websocket"
PATH = "/socket"


def register(host) -> None:
    """One websocket route."""
    router = APIRouter()

    @router.websocket(PATH)
    async def socket(websocket: WebSocket) -> None:
        await websocket.close()

    host.add_routes(router)
