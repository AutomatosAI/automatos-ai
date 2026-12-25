"""The runner ``TASK_RUNNER_BACKEND`` names, one per process.

* ``local`` (the default): no workspace worker; work runs in this process.
* ``queued``: the workspace worker reads its queue from Redis.
* ``kubernetes``: named by the setting and never built; it runs as ``local``, with a warning.
"""

from __future__ import annotations

import logging
from typing import Optional, Union

from config import config

from .queued import QueuedTaskRunner

logger = logging.getLogger(__name__)


class LocalTaskRunner:
    """No workspace worker: the caller runs its work in this process."""

    backend_name = "local"


TaskRunner = Union[LocalTaskRunner, QueuedTaskRunner]

# Module-level singleton
_runner_instance: Optional[TaskRunner] = None


def get_task_runner() -> TaskRunner:
    """This process's runner, made on first use. ``ValueError`` when ``TASK_RUNNER_BACKEND`` names none."""
    global _runner_instance

    if _runner_instance is None:
        _runner_instance = _runner_for((config.TASK_RUNNER_BACKEND or "local").lower().strip())
        logger.info("Task runner: %s", _runner_instance.backend_name)
    return _runner_instance


def _runner_for(backend: str) -> TaskRunner:
    if backend == "queued":
        return QueuedTaskRunner()
    if backend == "kubernetes":
        logger.warning("TASK_RUNNER_BACKEND=kubernetes is not available; work runs in this process")
    elif backend != "local":
        raise ValueError(f"Unknown TASK_RUNNER_BACKEND: '{backend}'. Valid options: local, queued, kubernetes")
    return LocalTaskRunner()
