"""The two lines Auto's ticket tools start a ticket's later work with (PRD-299 wave 2).

A move to In progress launches the card's run at once (``api.board_tasks._launch_task_execution``,
a task that copies the marks of the code that starts it), and a card that lands in Assigned wakes
the board's dispatcher, which claims and runs it in its own loop (``notify_task_available``).

On a server key's turn that work is the workspace's own, as it is when the key files a ticket through
``POST /api/v1/tasks`` (PRD-299 section 5.4, "Later work"): it is started with no mark
(``core.security.surface.as_the_workspaces_own``), so the run is the workspace's agents' and never
the key's visitor view. On any other turn each line runs as it did: a widget turn's later work keeps
its mark. Each helper looks its launcher up when it is called, so a test that stands in for the
launcher on its own module stands in for it here as well.
"""
from __future__ import annotations

from typing import Any


def start_ticket_run(**launch: Any) -> None:
    """``api.board_tasks._launch_task_execution(**launch)``, started as the workspace's own on a
    server key's turn (see the module)."""
    from api.board_tasks import _launch_task_execution
    from core.security.surface import as_the_workspaces_own

    with as_the_workspaces_own():
        _launch_task_execution(**launch)


def wake_the_dispatcher(db: Any, *, workspace_id: Any, task_id: int) -> None:
    """The board dispatcher's wake for a card that waits in Assigned, sent as the workspace's own
    on a server key's turn (see the module)."""
    from core.security.surface import as_the_workspaces_own
    from services.board_dispatcher import notify_task_available

    with as_the_workspaces_own():
        notify_task_available(db, workspace_id=workspace_id, task_id=task_id)


__all__ = ["start_ticket_run", "wake_the_dispatcher"]
