"""Bedrock refreshes from its own list, read with the install's own AWS credentials (PRD-287 R8, US-203, D27).

On an install with no lock, the catalogue refresh reads what the install's account can call for chat in
its region (``AWS_REGION``): its system-defined inference profiles and its on-demand text models
(``core.services.bedrock_model_list``, through ``bedrock_client.list_client``). A workspace's Bedrock key
is never used: a Save of one still starts this refresh, which reads with the install's credentials when the
install can (``bedrock_client.install_reads_list``) and is skipped otherwise.

- **Facts.** For an id the built-in table matches (``bedrock_catalog.table_metadata``: after the profile
  prefix, the key itself or the key with only a date, version or revision suffix), the table's name, size,
  price, tools, vision and streaming. For any other id, the name Bedrock gives and nothing else: its size
  stays empty (0), and its price, tools and vision stay unknown (NULL). The table's defaults for an unlisted id are never stored.
- **R9.** The list is read with the install's credentials, so a listed route is set active and the
  install's Bedrock routes the list no longer names are retired (``_deprecate_unlisted``). A route that
  belongs to a workspace is never touched.
- **Where the edition bills,** an id the table does not price is not added until its price is known
  (``core.services.priced_routes``); an existing row of it keeps its state, and its id still protects it
  from retirement.
- **R10.** A failure (no credentials, access denied, a timeout, a cap reached, an answer not in the form
  expected) changes no row: it is recorded as a failed job with a plain reason and logged. An empty list
  retires nothing.

Under any install lock the refresh does nothing at all: the lock's own seeding keeps the catalogue exactly
as it does today.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, Tuple

from sqlalchemy.orm import Session

from core.llm.bedrock_catalog import (
    ACTIVE_STATUS,
    SERVING_PROVIDER,
    VENDOR_PROVIDER_LABEL,
    BedrockModelMetadata,
    table_metadata,
)
from core.models.openrouter_cache import OpenRouterSyncJob
from core.services.anthropic_catalog_sync import record_failure, record_success
from core.services import priced_routes
from core.services.bedrock_model_list import BedrockListedModel, read_bedrock_list

logger = logging.getLogger(__name__)

BEDROCK = SERVING_PROVIDER
BEDROCK_JOB_TYPE = "bedrock_sync"
SOURCING_DIRECT = "direct"
SKIPPED_UNDER_LOCK = "the install's model lock keeps its own catalogue; Bedrock's own list is not read"
SKIPPED_NO_INSTALL_CREDENTIALS = (
    "Bedrock's list is read only with the install's own AWS credentials, and this install may use none "
    "(AWS_USE_WORKLOAD_IDENTITY and BEDROCK_USES_ENVIRONMENT_CREDENTIALS are off)"
)
NEW_ROW_DESCRIPTION = "{name}, served by AWS Bedrock."


def install_region() -> str:
    """The region the install's Bedrock calls go to: ``AWS_REGION``, else the Bedrock client's default."""
    from config import config
    from core.llm.clients.bedrock_client import DEFAULT_REGION

    return (config.AWS_REGION or "").strip() or DEFAULT_REGION


def _skipped(reason: str) -> Dict[str, Any]:
    return {"provider": BEDROCK, "status": "skipped", "models_synced": 0, "listed": 0, "deprecated": 0,
            "reason": reason}


def run_bedrock_sync(catalog: Any) -> Dict[str, Any]:
    """Read Bedrock's own list for the install's region into ``llm_models`` and record the job.

    ``catalog`` is the ``ProviderCatalogSync`` whose session, route upsert and retirement are used. Skipped
    under any install lock, and where the install has no credentials of its own it may use. A failure is
    recorded as a failed job, logged and raised; nothing is written then.
    """
    from core.llm.clients.bedrock_client import install_reads_list
    from core.llm.model_policy_install import current_install_policy

    if current_install_policy() is not None:
        logger.info("[CatalogSync] Bedrock's list skipped: %s", SKIPPED_UNDER_LOCK)
        return _skipped(SKIPPED_UNDER_LOCK)
    if not install_reads_list():
        logger.info("[CatalogSync] Bedrock's list skipped: %s", SKIPPED_NO_INSTALL_CREDENTIALS)
        return _skipped(SKIPPED_NO_INSTALL_CREDENTIALS)
    db: Session = catalog.db
    started = datetime.utcnow()
    job = OpenRouterSyncJob(job_type=BEDROCK_JOB_TYPE, status="running", started_at=started)
    db.add(job)
    db.commit()
    region = install_region()
    try:
        result = sync_bedrock_list(catalog, region, started)
    except Exception as exc:
        db.rollback()
        record_failure(db, job, exc)
        logger.exception("[CatalogSync] Bedrock's own list could not be read for %s", region)
        raise
    record_success(db, job, started, result)
    logger.info("[CatalogSync] Bedrock: %d routes from its list for %s (%d left out for want of a price, "
                "%d deprecated)", result["models_synced"], region, result["left_out_unpriced"], result["deprecated"])
    return result


def sync_bedrock_list(catalog: Any, region: str, now: datetime) -> Dict[str, Any]:
    """Upsert every id Bedrock lists for chat in ``region``, then retire the install's Bedrock routes it no
    longer names (never a workspace's). Nothing is written until the whole list has been read.

    Where the edition bills, an id with no price to store is not added (``priced_routes``): it is not counted
    as stored, so a list with nothing stored retires nothing, and its id still protects a route from
    retirement."""
    listed = read_bedrock_list(region)
    bills = priced_routes.edition_bills()
    kept: List[str] = []
    for model in listed:
        values, insert_only = bedrock_route_values(model, now)
        if priced_routes.store_listed_route(catalog, BEDROCK, model.model_id, values, insert_only, bills):
            kept.append(model.model_id)
    protected = [model.model_id for model in listed]
    deprecated = catalog._deprecate_unlisted(BEDROCK, protected) if kept else 0
    return {"provider": BEDROCK, "status": "completed", "models_synced": len(kept), "listed": len(listed),
            "left_out_unpriced": len(listed) - len(kept), "deprecated": int(deprecated or 0), "region": region}


def bedrock_route_values(model: BedrockListedModel, now: datetime) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(what every refresh writes, what only a new row gets) for one listed id: the table's facts where it
    matches the id, else Bedrock's name alone. Status is written: the list is the install's (R9)."""
    meta = table_metadata(model.model_id)
    listed = dict(provider=VENDOR_PROVIDER_LABEL, status=ACTIVE_STATUS, sourcing=SOURCING_DIRECT,
                  external_id=model.model_id)
    if meta is None:
        return dict(listed, display_name=model.display_name), unknown_row_defaults(model)
    return dict(listed, **table_values(meta), pricing_updated_at=now), table_row_defaults(meta)


def table_values(meta: BedrockModelMetadata) -> Dict[str, Any]:
    """The table's facts every refresh writes. Reasoning only where the table says it is true, so an
    unknown stays empty. No ratings and no "recommended for" (PRD-287 D7)."""
    return dict(
        display_name=meta.display_name,
        context_window=meta.context_window,
        max_output_tokens=meta.max_output_tokens,
        input_cost_per_1k_tokens=meta.input_cost_per_1k_tokens,
        output_cost_per_1k_tokens=meta.output_cost_per_1k_tokens,
        supports_functions=meta.supports_functions,
        supports_vision=meta.supports_vision,
        supports_streaming=meta.supports_streaming,
        **({"supports_reasoning": True} if meta.supports_reasoning else {}),
    )


def table_row_defaults(meta: BedrockModelMetadata) -> Dict[str, Any]:
    """What a new row the table matches starts with; an existing row keeps its own."""
    return dict(model_family=meta.model_family, category=meta.category, description=meta.description,
                tags=[SERVING_PROVIDER], capabilities={}, recommended_for=[])


def unknown_row_defaults(model: BedrockListedModel) -> Dict[str, Any]:
    """What a new row the table does not match starts with: size 0 ("not published"), no price, tools and
    vision not known (NULL), never guessed; an existing row keeps what it holds."""
    return dict(
        description=NEW_ROW_DESCRIPTION.format(name=model.display_name),
        model_family=SERVING_PROVIDER,
        context_window=0,
        max_output_tokens=0,
        input_cost_per_1k_tokens=None,
        output_cost_per_1k_tokens=None,
        supports_functions=None,
        supports_vision=None,
        supports_streaming=True,
        category=None,
        tags=[SERVING_PROVIDER],
        capabilities={},
        recommended_for=[],
    )


__all__ = [
    "BEDROCK", "BEDROCK_JOB_TYPE", "SKIPPED_NO_INSTALL_CREDENTIALS", "SKIPPED_UNDER_LOCK", "bedrock_route_values",
    "install_region", "run_bedrock_sync", "sync_bedrock_list", "table_row_defaults", "table_values",
    "unknown_row_defaults",
]
