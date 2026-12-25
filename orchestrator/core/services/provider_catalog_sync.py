"""
Provider catalogue sync (PRD-236 W1 S1.2)
=========================================

Fills ``llm_models`` with one row per ROUTE — ``(serving_provider, model_id)``.

- ``openrouter``: runs the existing cache sync (``OpenRouterSyncService``,
  OpenRouter → ``openrouter_models_cache``) and then PROJECTS the cache into
  ``llm_models`` rows served by OpenRouter, priced at OpenRouter's prices.
- ``nvidia``: reads build.nvidia.com's public model list
  (``GET {NVIDIA_BASE_URL}/models`` — ids only, no pricing or capability
  fields) and writes rows served by NVIDIA at price 0, borrowing context
  window, output cap, tool/vision flags, description and display name from
  the OpenRouter cache row of the same vendor id when one exists.
  Non-chat ids (embeddings, rerankers, reward models, OCR/parsers, safety
  classifiers) are skipped — this is the chat catalogue.

- ``anthropic`` (#829): reads Anthropic's Models API with the workspace's own
  Anthropic key and writes rows served by Anthropic
  (``core.services.anthropic_catalog_sync``).
- ``openai``, ``google``, ``deepseek``, ``grok`` (PRD-287 US-201): each reads the
  provider's own models list with the key the workspace's calls use, borrowing
  size, price and abilities from OpenRouter's row for the same model
  (``core.services.keyed_catalog_sync``).
- ``bedrock`` (PRD-287 US-203): Bedrock's own list (its system-defined inference
  profiles and on-demand text models) for the install's region, read with the
  install's own AWS credentials on an install with no lock, with facts from the
  table in ``core.llm.bedrock_catalog`` where it matches
  (``core.services.bedrock_list_sync``). A locked install keeps its own seeding.

Azure and HuggingFace have no list here: Azure's deployments are named by the
workspace (D13), HuggingFace keeps its hand-written rows.

Job history rides on ``openrouter_sync_jobs`` (``job_type`` distinguishes the
provider) — no new table (CLAUDE.md §4).
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
from sqlalchemy import case
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from core.llm import providers as registry
from core.llm.model_notice import tell_models_retired
from core.llm.suggested_models import suggest_after_refresh
from core.models.core import LLMModel
from core.models.openrouter_cache import OpenRouterModelCache, OpenRouterSyncJob
from core.services.bedrock_list_sync import BEDROCK, BEDROCK_JOB_TYPE
from core.services.keyed_catalog_sync import KEYED_JOB_TYPES
from core.services.keyed_model_lists import KEYED_LIST_PROVIDERS
from core.services.model_facts import facts_from_cache
from core.services.openrouter_sync_service import OpenRouterSyncService
from core.services.priced_routes import INPUT_PRICE, NO_PRICE, OUTPUT_PRICE, stored_price_is_usable

logger = logging.getLogger(__name__)

# OpenRouter first: the lists after it borrow their facts from its cache.
SYNCABLE_PROVIDERS = ("openrouter", "nvidia", "anthropic") + KEYED_LIST_PROVIDERS + (BEDROCK,)
JOB_TYPES = {"openrouter": "full_sync", "nvidia": "nvidia_sync", "anthropic": "anthropic_sync",
             **KEYED_JOB_TYPES, BEDROCK: BEDROCK_JOB_TYPE}

# NVIDIA lists embeddings, rerankers, reward models, OCR/parsers and safety
# classifiers next to chat models. None of them answer chat completions.
_NON_CHAT_ID = re.compile(
    r"(embed|reward|rerank|parse|ocr|deplot|kosmos|fuyu|safety|guard|diffusion|detector|nvclip|calibration)",
    re.I,
)
# NVIDIA vendor slug → OpenRouter vendor slug, for metadata borrowing.
_VENDOR_ALIASES = {"deepseek-ai": "deepseek", "meta": "meta-llama"}

NVIDIA_FETCH_TIMEOUT_S = 30


def prices_per_1k(cached: OpenRouterModelCache) -> Dict[str, Optional[float]]:
    """The cache row's prices (per token) per 1k tokens. Both are empty, which reads as "price not
    known", when either is missing or negative: OpenRouter's router models have no price of their own."""
    prices = (cached.prompt_cost, cached.completion_cost)
    if any(price is None or price < 0 for price in prices):
        return dict(NO_PRICE)
    return {INPUT_PRICE: float(prices[0]) * 1000, OUTPUT_PRICE: float(prices[1]) * 1000}


class ProviderCatalogSync:
    """One entry point per provider; every route lands in ``llm_models``."""

    def __init__(self, db: Session):
        self.db = db
        # The routes this sync retired, as (serving provider, model id): what ``_deprecate_unlisted`` changed.
        self._retired: Tuple[Tuple[str, str], ...] = ()

    # ------------------------------------------------------------------ #
    # Dispatch
    # ------------------------------------------------------------------ #

    def sync(self, provider: str, api_key: Optional[str] = None, workspace_id: Any = None) -> Dict[str, Any]:
        """Refresh ``provider``'s list, then apply this release's suggested model for it (PRD-287 R12), then tell
        each workspace with an agent on a model the refresh retired (PRD-287 US-406).

        Every refresh (the sync route, a key's Save and the daily job) comes through here, so the release's
        name lands when its row first arrives, and the owners are told of a retirement once the refresh has
        committed it. Only a refresh that brought models applies the name; a failure while applying it, or while
        telling the owners, is logged and the refresh's answer is returned as it was. The refresh writes the
        catalogue's reasoning marks, so this process's cached answers about them are forgotten after it (PRD-293
        US-204, ``reasoning_request.forget``)."""
        from core.llm import reasoning_request

        slug = registry.normalize_slug(provider)
        self._retired = ()
        result = self._refresh(slug, provider, api_key=api_key, workspace_id=workspace_id)
        reasoning_request.forget()
        suggest_after_refresh(self.db, slug, result)
        tell_models_retired(self.db, self._retired)
        return result

    def _refresh(self, slug: str, provider: str, api_key: Optional[str] = None,
                 workspace_id: Any = None) -> Dict[str, Any]:
        if slug == "openrouter":
            return self.sync_openrouter()
        if slug == "nvidia":
            return self.sync_nvidia(api_key=api_key)
        if slug == "anthropic":
            return self.sync_anthropic(workspace_id=workspace_id)
        if slug in KEYED_LIST_PROVIDERS:
            return self.sync_keyed(slug, workspace_id=workspace_id)
        if slug == BEDROCK:
            return self.sync_bedrock()
        raise ValueError(f"Provider '{provider}' has no catalogue sync (syncable: {', '.join(SYNCABLE_PROVIDERS)})")

    def last_synced(self) -> Dict[str, Optional[str]]:
        """Latest completed sync per syncable provider, ISO timestamps."""
        out: Dict[str, Optional[str]] = {}
        for slug, job_type in JOB_TYPES.items():
            job = (
                self.db.query(OpenRouterSyncJob)
                .filter(OpenRouterSyncJob.job_type == job_type, OpenRouterSyncJob.status == "completed")
                .order_by(OpenRouterSyncJob.completed_at.desc().nullslast())
                .first()
            )
            # Naive UTC in the DB → explicit UTC on the wire, or the browser reads it as local time.
            out[slug] = (
                job.completed_at.replace(tzinfo=timezone.utc).isoformat() if job and job.completed_at else None
            )
        return out

    # ------------------------------------------------------------------ #
    # OpenRouter: cache sync + projection
    # ------------------------------------------------------------------ #

    def sync_openrouter(self) -> Dict[str, Any]:
        result = OpenRouterSyncService(self.db).run_full_sync()
        # PRD-287 R9: a skipped, failed or empty fetch changes no model's state (the projection would
        # put back a route deprecated since, from a cache the fetch did not refresh).
        if result.get("status") != "completed" or not result.get("models_synced"):
            return result
        result["projection"] = self.project_openrouter_cache()
        return result

    def project_openrouter_cache(self) -> Dict[str, Any]:
        """Every active cache row becomes an OpenRouter-served catalogue row.

        PRD-239 S5: routes OpenRouter no longer lists stop being offered — marked
        ``deprecated`` (installs keep their row), exactly as the NVIDIA sync does.
        An empty cache (a failed fetch) deprecates nothing.
        """
        rows = (
            self.db.query(OpenRouterModelCache)
            .filter(OpenRouterModelCache.status == "active")
            .all()
        )
        kept = []
        for cached in rows:
            self._upsert_route("openrouter", cached.model_id, self._values_from_cache(cached))
            kept.append(cached.model_id)
        deprecated = self._deprecate_unlisted("openrouter", kept)
        self.db.commit()
        logger.info(
            "[CatalogSync] projected %d OpenRouter rows into llm_models (%d deprecated)",
            len(rows), int(deprecated or 0),
        )
        return {"provider": "openrouter", "rows": len(rows), "deprecated": int(deprecated or 0)}

    @staticmethod
    def _values_from_cache(cached: OpenRouterModelCache) -> Dict[str, Any]:
        return dict(
            provider=cached.provider,
            display_name=cached.display_name,
            description=cached.description,
            model_family=cached.provider,
            context_window=int(cached.context_length or 0),
            max_output_tokens=int(cached.max_completion_tokens or 0),
            **prices_per_1k(cached),
            supports_functions=bool(cached.supports_tools),
            supports_vision=bool(cached.supports_vision),
            supports_streaming=True if cached.supports_streaming is None else bool(cached.supports_streaming),
            status="active",
            sourcing="aggregator",
            category=cached.category,
            tags=list(cached.tags or []),
            capabilities={},
            recommended_for=[],
            external_id=cached.model_id,
            pricing_updated_at=datetime.utcnow(),
            **facts_from_cache(cached),  # PRD-287 US-104: what it takes in, JSON, reasoning
        )

    # ------------------------------------------------------------------ #
    # Anthropic: the Models API, with the workspace's own key (#829)
    # ------------------------------------------------------------------ #

    def sync_anthropic(self, workspace_id: Any = None) -> Dict[str, Any]:
        """Anthropic's model list, read with the key that pays for the workspace's Anthropic calls."""
        from core.services.anthropic_catalog_sync import run_anthropic_sync

        return run_anthropic_sync(self, workspace_id=workspace_id)

    def sync_keyed(self, provider: str, workspace_id: Any = None) -> Dict[str, Any]:
        """OpenAI's, Google's, DeepSeek's or xAI's own model list, read with the key that pays for the
        workspace's calls to it (PRD-287 US-201)."""
        from core.services.keyed_catalog_sync import run_keyed_sync

        return run_keyed_sync(self, provider, workspace_id=workspace_id)

    def sync_bedrock(self) -> Dict[str, Any]:
        """Bedrock's own model list, read with the install's own credentials (never a workspace's key), on
        an install with no lock (PRD-287 US-203)."""
        from core.services.bedrock_list_sync import run_bedrock_sync

        return run_bedrock_sync(self)

    # ------------------------------------------------------------------ #
    # NVIDIA: public list + borrowed metadata
    # ------------------------------------------------------------------ #

    def sync_nvidia(self, api_key: Optional[str] = None) -> Dict[str, Any]:
        from core.llm.model_policy_install import check_install_provider

        allowed, reason = check_install_provider("nvidia")
        if not allowed:
            logger.info("[CatalogSync] NVIDIA sync skipped under active install model policy: %s", reason)
            return {"provider": "nvidia", "status": "skipped", "models_synced": 0, "reason": reason}
        started = datetime.utcnow()
        job = OpenRouterSyncJob(job_type=JOB_TYPES["nvidia"], status="running", started_at=started)
        self.db.add(job)
        self.db.commit()

        try:
            ids = self._fetch_nvidia_ids(api_key)
            synced = borrowed = skipped = 0
            kept: List[str] = []
            for model_id in ids:
                if _NON_CHAT_ID.search(model_id):
                    skipped += 1
                    continue
                cached = self._borrow(model_id)
                if cached is not None:
                    borrowed += 1
                self._upsert_route("nvidia", model_id, self._values_for_nvidia(model_id, cached))
                kept.append(model_id)
                synced += 1
            # Routes NVIDIA no longer lists (or that the chat filter now excludes)
            # stop being offered; installs keep their row, marked deprecated.
            deprecated = self._deprecate_unlisted("nvidia", kept)

            finished = datetime.utcnow()
            job.status = "completed"
            job.models_synced = synced
            job.models_updated = synced
            job.completed_at = finished
            job.duration_ms = int((finished - started).total_seconds() * 1000)
            job.job_metadata = {
                "skipped_non_chat": skipped, "borrowed_metadata": borrowed,
                "listed": len(ids), "deprecated": int(deprecated or 0),
            }
            self.db.commit()
            logger.info(
                "[CatalogSync] NVIDIA: %d routes (%d with borrowed metadata, %d non-chat skipped, %d deprecated)",
                synced, borrowed, skipped, int(deprecated or 0),
            )
            return {
                "provider": "nvidia", "status": "completed", "models_synced": synced,
                "borrowed_metadata": borrowed, "skipped_non_chat": skipped, "listed": len(ids),
                "deprecated": int(deprecated or 0),
            }
        except Exception as exc:
            self.db.rollback()
            job.status = "failed"
            job.errors_count = 1
            job.error_details = {"error": str(exc)[:500]}
            job.completed_at = datetime.utcnow()
            self.db.add(job)
            self.db.commit()
            logger.error("[CatalogSync] NVIDIA sync failed: %s", exc)
            raise

    def _deprecate_unlisted(self, serving_provider: str, kept: List[str],
                            spare: Optional[Callable[[str, List[str]], bool]] = None) -> int:
        """Active routes of the install (no workspace) served by ``serving_provider`` and missing from
        ``kept`` are marked deprecated, except those ``spare`` keeps (Anthropic: an alias of a listed id).
        A route that belongs to a workspace is never touched: a list says nothing about what a workspace
        named for itself. An empty ``kept`` (an empty answer, or one with no chat model) deprecates nothing
        (PRD-287 R9).

        The routes are locked before they are retired (``_unlisted``), and only those are retired, so the
        routes noted for the owners' notice (``sync``) are exactly the ones this refresh changed: a refresh
        running at the same moment waits for the lock, then finds them retired and retires, and tells,
        nothing (PRD-287 US-406)."""
        if not kept:
            return 0
        retiring = [model_id for model_id in self._unlisted(serving_provider, kept)
                    if spare is None or not spare(model_id, kept)]
        if not retiring:
            return 0
        deprecated = (
            self.db.query(LLMModel)
            .filter(
                LLMModel.serving_provider == serving_provider,
                LLMModel.workspace_id.is_(None),
                LLMModel.status == "active",
                ~LLMModel.model_id.in_(kept),
                LLMModel.model_id.in_(retiring),
            )
            .update({"status": "deprecated"}, synchronize_session=False)
        )
        self._retired = (*self._retired, *((serving_provider, model_id) for model_id in retiring))
        return int(deprecated or 0)

    def _unlisted(self, serving_provider: str, kept: List[str]) -> List[str]:
        """The install's active routes of ``serving_provider`` missing from ``kept``, locked until the refresh
        commits (``FOR UPDATE``). A route another refresh retires meanwhile is read once that one commits, and
        is then no longer active, so it is not returned."""
        rows = (
            self.db.query(LLMModel.model_id)
            .filter(
                LLMModel.serving_provider == serving_provider,
                LLMModel.workspace_id.is_(None),
                LLMModel.status == "active",
                ~LLMModel.model_id.in_(kept),
            )
            .with_for_update()
            .all()
        )
        return [row.model_id for row in rows]

    @staticmethod
    def _fetch_nvidia_ids(api_key: Optional[str]) -> List[str]:
        base = registry.base_url_for("nvidia")
        if not base:
            raise RuntimeError("NVIDIA base URL is not configured (NVIDIA_BASE_URL)")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        with httpx.Client(timeout=NVIDIA_FETCH_TIMEOUT_S) as client:
            resp = client.get(f"{base.rstrip('/')}/models", headers=headers)
            resp.raise_for_status()
            data = resp.json()
        return sorted({m["id"] for m in data.get("data", []) if isinstance(m, dict) and m.get("id")})

    def _borrow(self, model_id: str) -> Optional[OpenRouterModelCache]:
        """The OpenRouter cache row for the same vendor id, if any."""
        q = self.db.query(OpenRouterModelCache)
        exact = q.filter(OpenRouterModelCache.model_id == model_id).first()
        if exact is not None:
            return exact
        vendor, _, name = model_id.partition("/")
        alias = _VENDOR_ALIASES.get(vendor)
        if alias and name:
            aliased = q.filter(OpenRouterModelCache.model_id == f"{alias}/{name}").first()
            if aliased is not None:
                return aliased
        if name:
            return q.filter(OpenRouterModelCache.model_id.endswith(f"/{name}")).first()
        return None

    def _values_for_nvidia(self, model_id: str, cached: Optional[OpenRouterModelCache]) -> Dict[str, Any]:
        vendor, _, name = model_id.partition("/")
        if cached is not None:
            values = self._values_from_cache(cached)
        else:
            values = dict(
                display_name=self._display_name(name or model_id),
                description="Hosted by NVIDIA (build.nvidia.com). Context window not published by NVIDIA's catalogue.",
                model_family=vendor,
                context_window=0,
                max_output_tokens=0,
                supports_functions=False,
                supports_vision=False,
                supports_streaming=True,
                status="active",
                category="free",
                tags=[],
                capabilities={},
                recommended_for=[],
                pricing_updated_at=datetime.utcnow(),
            )
        values.update(
            provider=vendor or "nvidia",
            input_cost_per_1k_tokens=0.0,
            output_cost_per_1k_tokens=0.0,
            sourcing="hosted_open",
            category=values.get("category") or "free",
            tags=sorted(set(list(values.get("tags") or []) + ["free", "nvidia"])),
            external_id=model_id,
        )
        return values

    @staticmethod
    def _display_name(name: str) -> str:
        return " ".join(part[:1].upper() + part[1:] for part in name.replace("_", "-").split("-") if part)

    # ------------------------------------------------------------------ #
    # Upsert
    # ------------------------------------------------------------------ #

    def _upsert_route(
        self, serving_provider: str, model_id: str, values: Dict[str, Any],
        insert_only: Optional[Dict[str, Any]] = None,
    ) -> None:
        """INSERT … ON CONFLICT (serving_provider, model_id, no workspace) DO UPDATE: the route's row
        for the install (``uq_llm_models_provider_model``, NULLS NOT DISTINCT since PRD-285 W4).

        Workspace-facing state (install_count, featured/default flags,
        workspace_id, created_at) is never overwritten by a sync, and neither
        is anything in ``insert_only`` (#829: what a new row starts with but an
        existing row keeps, e.g. the price the Anthropic API does not publish).
        """
        now = datetime.utcnow()
        update = dict(values, serving_provider=serving_provider, model_id=model_id, updated_at=now)
        insert = dict(
            insert_only or {},
            **update,
            created_at=now,
            install_count=0,
            popularity_score=0,
            is_featured=False,
            is_default=False,
            default_temperature=0.7,
            min_temperature=0.0,
            max_temperature=2.0,
        )
        stmt = (
            pg_insert(LLMModel.__table__)
            .values(**insert)
            .on_conflict_do_update(constraint="uq_llm_models_provider_model", set_=update)
        )
        self.db.execute(stmt)

    def _refresh_existing_route(self, serving_provider: str, model_id: str, values: Dict[str, Any]) -> int:
        """UPDATE the install's row of this route (no workspace) when there is one; never INSERT. A listed
        model with no price to store, where the edition bills (``core.services.priced_routes``): its facts
        are refreshed, and ``status``, when given, is written only where the row holds a usable price
        (``stored_price_is_usable``), so a row with none keeps its state (never activated, never deactivated)."""
        update: Dict[str, Any] = {name: value for name, value in values.items() if name != "status"}
        if "status" in values:
            holds_price = stored_price_is_usable(LLMModel)
            update = {**update, "status": case((holds_price, values["status"]), else_=LLMModel.status)}
        changed = (
            self.db.query(LLMModel)
            .filter(
                LLMModel.serving_provider == serving_provider,
                LLMModel.model_id == model_id,
                LLMModel.workspace_id.is_(None),
            )
            .update({**update, "updated_at": datetime.utcnow()}, synchronize_session=False)
        )
        return int(changed or 0)
