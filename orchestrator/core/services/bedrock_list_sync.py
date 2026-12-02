"""Bedrock's built-in list on an install with no lock (PRD-287 R8, US-203, D13).

Bedrock has no list read with a key here: its list is the one in the repository, ``core.llm.bedrock_catalog``,
the list a Bedrock install lock already seeds from (``sync_locked_bedrock_catalog``, PRD-284 US-104). On an
install with no lock it is one more list the catalogue refresh reads, with no network call:

- every chat model of the list, for the install's region (``AWS_REGION``): as that region's geographic
  inference profile (``eu.…`` in an ``eu-*`` region), as written in a region no geography names
  (``bedrock_catalog.builtin_chat_model_ids``);
- each becomes a route served by Bedrock with the list's facts (``builtin_route_values``). The refresh
  adds rows: a row the catalogue already holds keeps its state, so nothing is retired, deactivated or
  brought back, and no row the list does not name is touched.

Under any install lock the refresh does nothing at all: the lock's own seeding keeps the catalogue exactly
as it does today (a Bedrock lock's allowed models and nothing else; a lock on another provider lists no
Bedrock model). It runs where the other refreshes run: a Save of a Bedrock key that passes, the daily job
when the install can call Bedrock (an environment key that counts for chat, or the pod's own role), and a
system admin's Sync.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict

from sqlalchemy.orm import Session

from core.llm.bedrock_catalog import SERVING_PROVIDER, builtin_chat_model_ids, builtin_route_values
from core.models.openrouter_cache import OpenRouterSyncJob
from core.services.anthropic_catalog_sync import record_failure, record_success

logger = logging.getLogger(__name__)

BEDROCK = SERVING_PROVIDER
BEDROCK_JOB_TYPE = "bedrock_sync"
SKIPPED_UNDER_LOCK = "the install's model lock keeps its own catalogue; the built-in Bedrock list is not added"


def install_region() -> str:
    """The region the install's Bedrock calls go to: ``AWS_REGION``, else the Bedrock client's default."""
    from config import config
    from core.llm.clients.bedrock_client import DEFAULT_REGION

    return (config.AWS_REGION or "").strip() or DEFAULT_REGION


def run_bedrock_sync(catalog: Any) -> Dict[str, Any]:
    """Add the built-in Bedrock list, for the install's region, to ``llm_models`` and record the job.

    ``catalog`` is the ``ProviderCatalogSync`` whose session and route upsert are used. Skipped under any
    install lock. A failure is recorded as a failed job, logged and raised; nothing is written then.
    """
    from core.llm.model_policy_install import current_install_policy

    if current_install_policy() is not None:
        logger.info("[CatalogSync] Bedrock built-in list skipped: %s", SKIPPED_UNDER_LOCK)
        return {"provider": BEDROCK, "status": "skipped", "models_synced": 0, "listed": 0, "deprecated": 0,
                "reason": SKIPPED_UNDER_LOCK}
    db: Session = catalog.db
    started = datetime.utcnow()
    job = OpenRouterSyncJob(job_type=BEDROCK_JOB_TYPE, status="running", started_at=started)
    db.add(job)
    db.commit()
    try:
        region = install_region()
        model_ids = builtin_chat_model_ids(region)
        for model_id in model_ids:
            values, insert_only = builtin_route_values(model_id, started)
            catalog._upsert_route(BEDROCK, model_id, values, insert_only=insert_only)
    except Exception as exc:
        db.rollback()
        record_failure(db, job, exc)
        logger.exception("[CatalogSync] the built-in Bedrock list could not be added")
        raise
    result = {"provider": BEDROCK, "status": "completed", "models_synced": len(model_ids),
              "listed": len(model_ids), "deprecated": 0, "region": region}
    record_success(db, job, started, result)
    logger.info("[CatalogSync] Bedrock: %d routes from the built-in list for %s", len(model_ids), region)
    return result


__all__ = ["BEDROCK", "BEDROCK_JOB_TYPE", "SKIPPED_UNDER_LOCK", "install_region", "run_bedrock_sync"]
