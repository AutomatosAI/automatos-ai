"""A model on your own server that cannot use tools is sent none (PRD-285 §5.7).

A person adding a model to their own model server says whether it can use tools: the row's
``supports_functions``. When it is false the tools are left out before the request is built, and
neither the prompt builder nor the context guard counts them. It is the person's own setting, so it is
no notice and it does not stop a run.

Only an ``own_server`` row is read, and only the row for the server that receives the call
(``own_server_models.row_for_call`` with the call's ``serving``, as the guard's window is read). Many
other providers' rows carry ``supports_functions`` unset without meaning it, so for them the tools are
always kept.

- :func:`tools_switched_off` reads the row on a session the caller holds;
- :func:`tools_the_route_takes` is the same, off the event loop, for the guard and the prompt builder;
- :func:`tools_for_the_call` is what ``LLMManager.generate_response`` sends, read in a session of its own.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, List, Optional

from core.llm import own_server_models as own

logger = logging.getLogger(__name__)

Tools = Optional[List[Any]]


def _on_own_server(route: Any) -> bool:
    return route is not None and getattr(route, "provider", None) == own.OWN_SERVER


def tools_switched_off(db: Any, route: Any) -> bool:
    """Is ``route`` a call to your own server for a model whose row says it cannot use tools?

    False for any other provider, with no session, with no row (rule 1 refuses that call anyway),
    and when the row cannot be read (logged): the tools are then kept, as before.
    """
    if db is None or not _on_own_server(route):
        return False
    try:
        row = own.row_for_call(db, route.model, route.serving)
    except Exception:
        logger.exception("Could not read whether %s on your own model server can use tools", route.model)
        return False
    return row is not None and getattr(row, "supports_functions", None) is False


async def tools_the_route_takes(tools: Tools, db: Any, route: Any) -> Tools:
    """``tools``, or None when the route's model cannot use tools. The row is read off the event loop,
    and only for a call to your own server that carries tools."""
    if not tools or db is None or not _on_own_server(route):
        return tools
    return None if await asyncio.to_thread(tools_switched_off, db, route) else tools


def _switched_off_in_own_session(route: Any) -> bool:
    try:
        db = own._open_session()
    except Exception:
        logger.exception("Could not open a session to read whether %s can use tools", route.model)
        return False
    try:
        return tools_switched_off(db, route)
    finally:
        db.close()


async def tools_for_the_call(llm_manager: Any, tools: Tools) -> Tools:
    """The tools ``llm_manager``'s next call sends: none when its model on your own server cannot use
    them, else ``tools`` unchanged. Any other provider is never looked up."""
    if not tools:
        return tools
    from core.llm.model_size import route_of

    route = route_of(llm_manager)
    if not _on_own_server(route):
        return tools
    if await asyncio.to_thread(_switched_off_in_own_session, route):
        logger.info("[PRD-285] %s on your own model server cannot use tools; none sent", route.model)
        return None
    return tools


__all__ = ["tools_for_the_call", "tools_switched_off", "tools_the_route_takes"]
