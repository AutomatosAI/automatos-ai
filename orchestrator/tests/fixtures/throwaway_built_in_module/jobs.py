"""The throwaway module's one job: it does nothing, and exists to be registered on the durable queue."""
from __future__ import annotations

from typing import Any


async def sweep(job: Any) -> None:
    """The handler of ``acme.throwaway:sweep``."""
    return None
