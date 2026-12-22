"""ModelCatalogScheduler: the daily refresh of the model lists and the check of workspaces' keys
(PRD-287 R3 and R4, US-103).

Mirrors ``ComposioSyncScheduler``: a daily platform schedule on the shared scheduler queues a
``models.catalog_refresh`` job (catch-up ``latest``: one refresh after downtime brings every list up to
date), and a worker runs it:

* every syncable provider the install can call is refreshed (``core.services.catalog_refresh``);
* then every workspace key not checked for ``MODEL_KEY_RECHECK_AFTER_HOURS`` is checked once and its
  state written (``core.llm.key_daily_check``).

Both are blocking network work, so both run off the event loop. Each provider and each key is guarded
on its own: one that fails is logged and the rest still run, so a failed refresh is not retried here
(the next day's slot refreshes it). Switched on by ``MODEL_CATALOG_REFRESH_ENABLED``; the hour is
``MODEL_CATALOG_REFRESH_HOUR_UTC``.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import timezone
from typing import Any, Dict, Optional

from core.jobs.registry import job_handler

MODEL_CATALOG_KIND = "models.catalog_refresh"

logger = logging.getLogger(__name__)


class ModelCatalogScheduler:
    """Declares the daily model-list refresh on the shared scheduler."""

    def __init__(self) -> None:
        self._scheduler: Any = None

    async def start(self, scheduler: Any) -> None:
        """Declare the daily platform schedule (PRD-276 Wave 2c's pattern)."""
        from apscheduler.triggers.cron import CronTrigger

        from config import config as app_config
        from core.jobs.schedules import PLATFORM, schedule

        self._scheduler = scheduler
        hour = int(app_config.MODEL_CATALOG_REFRESH_HOUR_UTC)
        schedule(scheduler, MODEL_CATALOG_KIND, PLATFORM, CronTrigger(hour=hour, minute=0, timezone=timezone.utc))
        logger.info("[ModelCatalog] Scheduled the daily model-list refresh at %02d:00 UTC", hour)

    async def _run(self) -> Dict[str, Any]:
        """Refresh the lists, then check the keys; both off the event loop."""
        from core.llm.key_daily_check import check_workspace_keys
        from core.services.catalog_refresh import refresh_install_catalogs

        lists = await asyncio.to_thread(refresh_install_catalogs)
        keys = await asyncio.to_thread(check_workspace_keys)
        return {"lists": lists, "keys": keys}


_instance: Optional[ModelCatalogScheduler] = None


def get_model_catalog_scheduler() -> ModelCatalogScheduler:
    global _instance
    if _instance is None:
        _instance = ModelCatalogScheduler()
    return _instance


@job_handler(MODEL_CATALOG_KIND, concurrency=1, workspace_concurrency=1)
async def run_model_catalog_refresh(job: Any) -> None:
    """A daily slot."""
    await get_model_catalog_scheduler()._run()
