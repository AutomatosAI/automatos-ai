"""
Workspace Worker — ARQ Consumer
================================
PRD-56 Phase 2: Physical Workspace Worker Service

Pulls tasks from Redis priority queues and executes them in isolated
workspace directories on the persistent volume. Each workspace gets
its own filesystem with cached repos, artifacts, and ephemeral task dirs.

Startup:
    python -m worker.main

Configuration (env vars):
    REDIS_URL              - Redis connection string (required)
    DATABASE_URL           - PostgreSQL connection string (required)
    WORKSPACE_VOLUME_PATH  - Workspace mount root (default: /workspaces; read only
                             via worker_config.workspace_root — PRD-233 S1)
    WORKSPACE_DEFAULT_QUOTA_GB - Default storage per workspace (default: 5)
    WORKER_CONCURRENCY     - Max concurrent tasks (default: 3)
    WORKER_HEALTH_PORT     - Health check HTTP port (default: 8081)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Set

# Add orchestrator to path so we can import shared code
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "orchestrator"))

from automatos_logging import setup_logging
setup_logging(service="workspace-worker")
logger = logging.getLogger("workspace-worker")

from git_step_outcome import git_failure, recordable
from task_executions_db import fail_tasks_left_running, record_task_status
from worker_config import database_tls_params, database_url, workspace_root

# Redis key patterns (must match queued.py)
QUEUE_NAMES = [
    "workspace:tasks:critical",
    "workspace:tasks:high",
    "workspace:tasks:normal",
    "workspace:tasks:low",
]
TASK_STATUS_KEY = "workspace:task:{task_id}:status"
TASK_RESULT_KEY = "workspace:task:{task_id}:result"
TASK_EVENTS_CHANNEL = "workspace:task:{task_id}:events"
WS_ACTIVE_TASKS_KEY = "workspace:ws:{workspace_id}:active_tasks"

# How long one wait on the queues lasts when nothing is waiting: a shutdown is seen within it.
QUEUE_WAIT_SECONDS = 2
# Between looks while every slot is taken, and after Redis failed to answer.
BUSY_WAIT_SECONDS = 0.5
RESULT_TTL_SECONDS = 3600
STATUS_TTL_SECONDS = 7200


class WorkspaceWorker:
    """ARQ-style worker that consumes tasks from Redis queues.

    Instead of using the ARQ library directly (which adds complexity),
    this implements a simple, reliable queue consumer with:
    - Priority queue polling (critical > high > normal > low)
    - Concurrent task execution (configurable)
    - Heartbeat reporting
    - Graceful shutdown
    """

    def __init__(self) -> None:
        self.redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
        self.concurrency = int(os.environ.get("WORKER_CONCURRENCY", "3"))
        self.health_port = int(os.environ.get("WORKER_HEALTH_PORT", "8081"))
        self._redis = None
        self._running = True
        self._active_tasks: Dict[str, asyncio.Task] = {}
        # F178: the tasks running now, per workspace; the last one out clears the
        # workspace's shared deploy key and git identity. The count lives in this
        # process, which assumes ONE worker process per workspace volume: Railway
        # runs agent-workspace-worker as a single instance with the
        # agent-workspace-data volume (infrastructure/railway-manifest.json,
        # "replicas": 1), and compose runs one container. Two replicas on one
        # volume would each count only their own tasks, and one could clear the
        # key while the other still pushes. Keep the worker at one replica.
        self._running_in_workspace: Dict[str, Set[str]] = {}
        self._semaphore = asyncio.Semaphore(self.concurrency)
        self._worker_id = f"worker-{os.getpid()}-{int(time.time())}"
        # PRD-278 W3: read and checked once, so a bad DATABASE_SSLMODE stops the worker at
        # start rather than failing each task's status write.
        self._database_tls = database_tls_params()

    async def start(self) -> None:
        """Start the worker — runs until SIGTERM/SIGINT."""
        logger.info(
            "Workspace Worker starting (id=%s, concurrency=%d, volume=%s)",
            self._worker_id, self.concurrency, workspace_root(),
        )

        import redis.asyncio as aioredis
        import redis.exceptions
        from worker_redis import redis_address_and_tls
        # PRD-278: a rediss:// address is TLS with the certificate checked, whatever its
        # query string says; any other address is passed as given, with nothing added.
        redis_address, redis_tls = redis_address_and_tls(self.redis_url)
        self._redis = aioredis.from_url(
            redis_address,
            decode_responses=True,
            retry_on_error=[redis.exceptions.BusyLoadingError],
            **redis_tls,
        )

        # Wait for Redis to be ready (handles BusyLoadingError on startup)
        for attempt in range(1, 16):
            try:
                await self._redis.ping()
                logger.info("Redis connection established")
                break
            except (redis.exceptions.BusyLoadingError, ConnectionError, OSError) as e:
                logger.warning("Redis not ready (attempt %d/15): %s", attempt, e)
                if attempt == 15:
                    raise RuntimeError("Redis not available after 15 attempts") from e
                await asyncio.sleep(2)

        # Register signal handlers
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, self._handle_shutdown)

        # Start health check server in background
        health_task = asyncio.create_task(self._health_server())

        # Start heartbeat reporter
        heartbeat_task = asyncio.create_task(self._heartbeat_loop())

        # Main consumer loop
        try:
            await self._consume_loop()
        except asyncio.CancelledError:
            pass
        finally:
            await self._finish(health_task, heartbeat_task)

    async def _finish(self, health_task: asyncio.Task, heartbeat_task: asyncio.Task) -> None:
        """Let the tasks and the HTTP requests that run now end, then close Redis."""
        self._running = False  # the consumer loop may have ended by an error, and the HTTP server stops on this
        logger.info("Shutting down worker %s...", self._worker_id)
        # Wait for active tasks to finish
        if self._active_tasks:
            logger.info("Waiting for %d active tasks...", len(self._active_tasks))
            await asyncio.gather(*self._active_tasks.values(), return_exceptions=True)

        # The HTTP server stops itself once _running is False, after the requests it is still answering.
        (served,) = await asyncio.gather(health_task, return_exceptions=True)
        if isinstance(served, Exception):
            logger.error("The HTTP server had failed", exc_info=served)
        heartbeat_task.cancel()

        if self._redis:
            await self._redis.aclose()

        logger.info("Worker %s shutdown complete", self._worker_id)

    def _handle_shutdown(self) -> None:
        """Signal handler for graceful shutdown."""
        logger.info("Shutdown signal received")
        self._running = False

    async def _fail_tasks_left_running(self) -> None:
        """Before the first task is taken: what a worker that was killed left ``running`` is failed."""
        url = database_url()
        if not url:
            return
        failed = await asyncio.to_thread(fail_tasks_left_running, url, tls=self._database_tls)
        if failed:
            logger.warning("%d task(s) were left running by a worker that stopped: failed", failed)

    async def _consume_loop(self) -> None:
        """Main loop: take tasks from the Redis queues as they arrive."""
        await self._fail_tasks_left_running()
        while self._running:
            # Try to acquire semaphore (limits concurrency)
            if self._semaphore._value == 0:
                await asyncio.sleep(BUSY_WAIT_SECONDS)
                continue

            task_payload = await self._dequeue_task()
            if task_payload is None:
                continue

            # Got a task — execute it
            task_id = task_payload["task_id"]
            await self._semaphore.acquire()

            async_task = asyncio.create_task(
                self._execute_task_wrapper(task_payload),
                name=f"task-{task_id[:8]}",
            )
            self._active_tasks[task_id] = async_task

            # Clean up completed tasks from tracking dict
            done = [tid for tid, t in self._active_tasks.items() if t.done()]
            for tid in done:
                del self._active_tasks[tid]

    async def _dequeue_task(self) -> Optional[Dict[str, Any]]:
        """The highest-priority task waiting, or the first to arrive within ``QUEUE_WAIT_SECONDS``.

        BRPOP looks at the queues in the order given: critical → high → normal → low.
        Returns None when nothing arrived, the payload is unreadable, or Redis is unavailable
        for now (after a pause, so an outage is not a busy loop). A task that arrives once the
        worker is stopping goes back to the front of its queue, for another worker; if it cannot,
        it is run here, because stopping waits for the tasks that run.
        """
        try:
            popped = await self._redis.brpop(QUEUE_NAMES, timeout=QUEUE_WAIT_SECONDS)
        except Exception as e:
            logger.warning("Redis dequeue error (will retry): %s", e)
            await asyncio.sleep(BUSY_WAIT_SECONDS)
            return None
        if popped is None:
            return None
        queue_name, body = popped
        if not self._running and await self._handed_back(queue_name, body):
            return None
        try:
            payload = json.loads(body)
            logger.info(
                "Dequeued task %s from %s (workspace=%s)",
                payload["task_id"][:8], queue_name, payload["workspace_id"][:8],
            )
            return payload
        except (json.JSONDecodeError, KeyError, TypeError) as e:  # TypeError: JSON, but no task's fields
            logger.error("Invalid task payload from %s: %s", queue_name, e)
            return None

    async def _handed_back(self, queue_name: str, body: str) -> bool:
        """Puts a task back at the front of its queue. False when Redis would not take it."""
        try:
            await self._redis.rpush(queue_name, body)
            return True
        except Exception:  # logged; the caller runs the task rather than lose it
            logger.exception("A task could not go back to %s; running it before stopping", queue_name)
            return False

    async def _execute_task_wrapper(self, payload: Dict[str, Any]) -> None:
        """Wrapper that handles task execution lifecycle + cleanup."""
        task_id = payload["task_id"]
        workspace_id = payload["workspace_id"]

        try:
            await self._execute_task(payload)
        except Exception as e:
            logger.error("Task %s failed with unhandled error: %s", task_id[:8], e, exc_info=True)
            await self._write_result(task_id, workspace_id, {
                "status": "failed",
                "error": f"Worker error: {str(e)}",
            })
            await self._update_status(task_id, "failed", error=str(e))
        finally:
            # Release semaphore
            self._semaphore.release()

            # Remove from workspace active tracking
            ws_key = WS_ACTIVE_TASKS_KEY.format(workspace_id=workspace_id)
            await self._redis.srem(ws_key, task_id)

    async def _execute_task(self, payload: Dict[str, Any]) -> None:
        """Execute a single workspace task."""
        from workspace_manager import WorkspaceManager, is_workspace_id
        from executor import WorkspaceToolExecutor

        task_id = payload["task_id"]
        workspace_id = payload["workspace_id"]
        start_time = time.monotonic()

        # F173: a queued task names its workspace directory too, so it meets the
        # same rule as the HTTP routes before anything is made on the volume.
        if not is_workspace_id(workspace_id):
            error_msg = "Invalid workspace id"
            logger.warning("Task %s refused: workspace id is not a canonical UUID", task_id[:8])
            await self._write_result(task_id, workspace_id, {"status": "failed", "error": error_msg})
            await self._update_status(task_id, "failed", error=error_msg)
            await self._publish_event(task_id, "error", {"error": error_msg})
            return

        # Check if task was cancelled while queued
        status_key = TASK_STATUS_KEY.format(task_id=task_id)
        current_status = await self._redis.hget(status_key, "status")
        if current_status == "cancelled":
            logger.info("Task %s was cancelled while queued, skipping", task_id[:8])
            return

        # Transition: QUEUED → RUNNING
        await self._update_status(task_id, "running")
        await self._publish_event(task_id, "status_changed", {"status": "running"})

        # 1. Provision workspace
        ws_manager = WorkspaceManager(workspace_id)
        ws_manager.ensure_workspace_exists()

        # 2. Check storage quota
        if not ws_manager.check_quota():
            error_msg = (
                f"Workspace storage exceeds quota "
                f"({ws_manager.usage_human} / {ws_manager.quota_human}). "
                f"Free space by removing old repos or upgrade your plan."
            )
            await self._write_result(task_id, workspace_id, {
                "status": "failed",
                "error": error_msg,
            })
            await self._update_status(task_id, "failed", error=error_msg)
            await self._publish_event(task_id, "error", {"error": error_msg})
            return

        # F178: from here the task is counted as running in its workspace, before
        # any credential is written, and the finally below always runs: a task
        # that fails part-way through its injection strands no key.
        results = []
        failure: Optional[str] = None
        running_here = self._running_in_workspace.setdefault(workspace_id, set())
        running_here.add(task_id)
        try:
            # 3. Create ephemeral task dir
            ws_manager.create_task_dir(task_id)

            # 4. Inject credentials
            credentials = payload.get("credentials", {})
            if credentials:
                ws_manager.inject_credentials(task_id, credentials)

            # 5. Execute task steps
            executor = WorkspaceToolExecutor(ws_manager)
            steps = payload.get("steps", [])

            for i, step in enumerate(steps):
                # Check for cancellation between steps
                current_status = await self._redis.hget(status_key, "status")
                if current_status == "cancelled":
                    logger.info("Task %s cancelled mid-execution at step %d", task_id[:8], i)
                    await self._publish_event(task_id, "status_changed", {"status": "cancelled"})
                    return

                # Publish progress
                step_desc = step.get("description", f"Step {i+1}: {step.get('action', 'unknown')}")
                await self._publish_event(task_id, "progress_update", {
                    "step": i + 1,
                    "total_steps": len(steps),
                    "description": step_desc,
                })

                # Execute step
                action = step.get("action")
                result = recordable(action, await executor.execute_step(step))
                results.append({"step": i + 1, "action": action, "result": result})

                # A failed step is reported and the next one still runs (the agent decides what
                # to do), but a clone or pull that failed fails the task: the repository is not there.
                step_failure = git_failure(action, result)
                failure = failure or step_failure
                if result.get("error") or step_failure:
                    await self._publish_event(task_id, "error", {
                        "step": i + 1,
                        "error": result.get("error") or step_failure,
                    })

            # 6. Every step has run
            elapsed_ms = int((time.monotonic() - start_time) * 1000)
            await self._record_finished(task_id, workspace_id, {
                "steps": results,
                "workspace_id": workspace_id,
                "repos_cached": ws_manager.list_repos(),
            }, elapsed_ms, failure)
            if failure is None:
                ws_manager.increment_task_count()

        except Exception as e:
            elapsed_ms = int((time.monotonic() - start_time) * 1000)
            logger.error("Task %s execution error: %s", task_id[:8], e, exc_info=True)
            await self._write_result(task_id, workspace_id, {
                "status": "failed",
                "error": str(e),
                "result": {"steps": results},
                "execution_time_ms": elapsed_ms,
            })
            await self._update_status(task_id, "failed", error=str(e))
            await self._publish_event(task_id, "error", {"error": str(e)})
            await self._publish_event(task_id, "status_changed", {"status": "failed"})

        finally:
            # 7. Cleanup ephemeral task dir (workspace persists). F178: the last
            # task running in this workspace takes the injected deploy key and git
            # identity with it; while another still runs (it may yet push), they stay.
            running_here.discard(task_id)
            if not running_here:
                self._running_in_workspace.pop(workspace_id, None)
            ws_manager.cleanup_task(task_id, clear_credentials=not running_here)

    # =========================================================================
    # Redis helpers
    # =========================================================================

    async def _record_finished(
        self, task_id: str, workspace_id: str, result: Dict[str, Any], elapsed_ms: int, failure: Optional[str],
    ) -> None:
        """Record a task whose steps have all run: completed, or failed because of ``failure``."""
        status = "completed" if failure is None else "failed"
        await self._write_result(task_id, workspace_id, {
            "status": status,
            **({"error": failure} if failure is not None else {}),
            "result": result,
            "execution_time_ms": elapsed_ms,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        })
        await self._update_status(task_id, status, error=failure)
        await self._publish_event(task_id, "status_changed", {"status": status, "execution_time_ms": elapsed_ms})
        logger.info("Task %s %s in %dms", task_id[:8], status, elapsed_ms)

    async def _update_status(self, task_id: str, status: str, error: str = None) -> None:
        """Update task status in Redis hash AND Postgres task_executions."""
        status_key = TASK_STATUS_KEY.format(task_id=task_id)
        mapping = {"status": status, "worker_id": self._worker_id}
        if status == "running":
            mapping["started_at"] = datetime.now(timezone.utc).isoformat()
        if error:
            mapping["error"] = error
        await self._redis.hset(status_key, mapping=mapping)
        await self._redis.expire(status_key, STATUS_TTL_SECONDS)

        # Persist to Postgres in lockstep
        await self._update_db_execution(task_id, status, error=error)

    async def _update_db_execution(self, task_id: str, status: str, error: str = None) -> None:
        """Persist task lifecycle state to Postgres task_executions, in a thread.

        psycopg2's blocking write never runs on this event loop, which also serves
        the health, canvas and file routes (PRD-262 US-044).
        """
        url = database_url()
        if not url:
            logger.warning("DATABASE_URL not set — skipping DB update for task %s", task_id[:8])
            return
        await asyncio.to_thread(record_task_status, url, task_id, status, self._worker_id, error,
                                tls=self._database_tls)

    async def _write_result(self, task_id: str, workspace_id: str, result: Dict[str, Any]) -> None:
        """Write task result to Redis (for API polling)."""
        result_key = TASK_RESULT_KEY.format(task_id=task_id)
        await self._redis.set(result_key, json.dumps(result), ex=RESULT_TTL_SECONDS)

    async def _publish_event(self, task_id: str, event_type: str, data: Dict[str, Any]) -> None:
        """Publish task event via Redis pub/sub."""
        channel = TASK_EVENTS_CHANNEL.format(task_id=task_id)
        event = {
            "event_type": event_type,
            "task_id": task_id,
            "data": data,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        try:
            await self._redis.publish(channel, json.dumps(event))
        except Exception as e:
            logger.warning("Failed to publish event for task %s: %s", task_id[:8], e)

    # =========================================================================
    # Health & heartbeat
    # =========================================================================

    async def _heartbeat_loop(self) -> None:
        """Report worker health to Redis every 30s."""
        heartbeat_key = f"workspace:worker:{self._worker_id}:heartbeat"
        tasks_key = f"workspace:worker:{self._worker_id}:tasks"

        while self._running:
            try:
                await self._redis.set(heartbeat_key, str(int(time.time())), ex=60)
                # Report active task IDs
                active_ids = list(self._active_tasks.keys())
                if active_ids:
                    await self._redis.delete(tasks_key)
                    await self._redis.sadd(tasks_key, *active_ids)
                    await self._redis.expire(tasks_key, 60)
                else:
                    await self._redis.delete(tasks_key)
            except Exception as e:
                logger.warning("Heartbeat failed: %s", e)

            await asyncio.sleep(30)

    async def _health_server(self) -> None:
        """HTTP server for health checks, file browsing, tools and the canvas (worker_http.py)."""
        from worker_http import serve

        await serve(self)


# =============================================================================
# Entry point
# =============================================================================

async def main():
    worker = WorkspaceWorker()
    await worker.start()


if __name__ == "__main__":
    asyncio.run(main())
