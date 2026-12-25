"""Which backend runs work for this install (``TASK_RUNNER_BACKEND``).

``get_task_runner().backend_name`` says whether the workspace worker is there (``queued``) or not (``local``), and
the queued runner holds the Redis client the worker's own queue is written with (``api.workspace_github``).
"""

from .factory import get_task_runner

__all__ = ["get_task_runner"]
