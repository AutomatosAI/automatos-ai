"""
OpenRouterSyncService - Sync OpenRouter model catalog to local cache.

Fetches ALL models from https://openrouter.ai/api/v1/models and upserts
them into the openrouter_models_cache table. Pattern mirrors
MetadataSyncService (Composio) but is completely independent.

Usage:
    service = OpenRouterSyncService(db_session)
    result = service.run_full_sync()
"""

import logging
import httpx
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session
from sqlalchemy import func
from sqlalchemy.dialects.postgresql import insert as pg_insert

from config import config
from core.models.openrouter_cache import OpenRouterModelCache, OpenRouterSyncJob

logger = logging.getLogger(__name__)

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"


class OpenRouterSyncService:
    """Sync OpenRouter model catalog to local DB cache."""

    def __init__(self, db_session: Session):
        self.db = db_session
        self._sync_job: Optional[OpenRouterSyncJob] = None

    # =========================================================================
    # Main sync
    # =========================================================================

    def run_full_sync(self) -> Dict[str, Any]:
        """Fetch all models from OpenRouter and upsert into cache.

        Returns:
            Dict with sync statistics.
        """
        from core.llm.model_policy_install import check_install_provider

        allowed, reason = check_install_provider("openrouter")
        if not allowed:
            logger.info("OpenRouter sync skipped under active install model policy: %s", reason)
            return {
                "status": "skipped",
                "models_synced": 0,
                "models_added": 0,
                "models_updated": 0,
                "models_delisted": 0,
                "delisting_held": False,
                "errors_count": 0,
                "reason": reason,
            }
        logger.info("Starting full OpenRouter model sync")
        start_time = datetime.utcnow()

        self._sync_job = OpenRouterSyncJob(
            job_type="full_sync",
            status="running",
            started_at=start_time,
        )
        self.db.add(self._sync_job)
        self.db.commit()

        errors: List[str] = []
        models_added = 0
        models_updated = 0
        models_delisted = 0
        delisting_held = False

        try:
            # Fetch from OpenRouter (public endpoint, no auth required)
            raw_models = self._fetch_models()
            logger.info(f"Fetched {len(raw_models)} models from OpenRouter")
            listed_before = self._listed_count()

            for model_data in raw_models:
                try:
                    # A savepoint each: a row Postgres refuses would otherwise abort the whole
                    # transaction, and every other model of this fetch with it.
                    with self.db.begin_nested():
                        was_new = self._upsert_model(model_data)
                    if was_new:
                        models_added += 1
                    else:
                        models_updated += 1
                except Exception as e:  # noqa: BLE001 — the model is reported; the others are kept
                    mid = model_data.get("id", "unknown")
                    logger.exception("Failed to sync model %s", mid)
                    errors.append(f"Failed to sync model {mid}: {str(e)}")

            models_delisted, delisting_held = self._delist_missing(raw_models, listed_before)
            self.db.commit()

            self._sync_job.status = "completed"
            self._sync_job.models_synced = models_added + models_updated
            self._sync_job.models_added = models_added
            self._sync_job.models_updated = models_updated
            self._sync_job.errors_count = len(errors)
            self._sync_job.error_details = {"errors": errors} if errors else None

        except Exception as e:  # noqa: BLE001 — the job row and the answer say it failed
            logger.exception("OpenRouter sync failed")
            # The failed transaction can write nothing more: without this the job stays "running".
            self.db.rollback()
            models_added = models_updated = models_delisted = 0
            self._sync_job.status = "failed"
            self._sync_job.error_details = {"fatal_error": str(e)}
            errors.append(str(e))

        finally:
            end_time = datetime.utcnow()
            self._sync_job.completed_at = end_time
            self._sync_job.duration_ms = int((end_time - start_time).total_seconds() * 1000)
            self.db.commit()

        result = {
            "job_id": self._sync_job.id,
            "status": self._sync_job.status,
            "models_synced": models_added + models_updated,
            "models_added": models_added,
            "models_updated": models_updated,
            "models_delisted": models_delisted,
            "delisting_held": delisting_held,
            "errors_count": len(errors),
            "duration_ms": self._sync_job.duration_ms,
        }
        logger.info(f"OpenRouter sync completed: {result}")
        return result

    # =========================================================================
    # Delisting (F141)
    # =========================================================================

    def _listed_count(self) -> int:
        return (
            self.db.query(func.count(OpenRouterModelCache.id))
            .filter(OpenRouterModelCache.status == "active")
            .scalar()
            or 0
        )

    def _delist_missing(self, raw_models: List[Dict[str, Any]], listed_before: int) -> Tuple[int, bool]:
        """F141: the models OpenRouter no longer lists go ``inactive``, so PRD-239
        S5's projection (it reads active rows only) deprecates their routes. This
        sync only ever upserted, so a retired model stayed active in the cache and
        the projection deprecated nothing. An empty fetch touches nothing; a fetch
        smaller than OPENROUTER_DELIST_MIN_FETCH_RATIO of the models listed before
        is a partial answer: it retires nothing and logs what it would have.

        Returns (rows made inactive, whether the partial-answer guard held).
        """
        fetched = {m.get("id") for m in raw_models if m.get("id")}
        if not fetched:
            return 0, False
        missing = self.db.query(OpenRouterModelCache).filter(
            OpenRouterModelCache.status == "active",
            ~OpenRouterModelCache.model_id.in_(fetched),
        )
        if listed_before and len(fetched) < config.OPENROUTER_DELIST_MIN_FETCH_RATIO * listed_before:
            would = [row.model_id for row in missing.order_by(OpenRouterModelCache.model_id)]
            logger.warning(
                "[OpenRouterSync] fetched %d models where %d were listed: a partial answer retires "
                "nothing (it would have made %d inactive: %s)",
                len(fetched), listed_before, len(would), ", ".join(would),
            )
            return 0, True
        delisted = missing.update(
            {"status": "inactive", "updated_at": datetime.utcnow()}, synchronize_session=False,
        )
        if delisted:
            logger.info("[OpenRouterSync] %d models no longer listed by OpenRouter made inactive", delisted)
        return int(delisted or 0), False

    # =========================================================================
    # API fetching
    # =========================================================================

    def _fetch_models(self) -> List[Dict[str, Any]]:
        """Fetch all models from the OpenRouter public API."""
        with httpx.Client(timeout=60) as client:
            resp = client.get(OPENROUTER_MODELS_URL)
            resp.raise_for_status()
            data = resp.json()
        return data.get("data", [])

    # =========================================================================
    # Upsert logic
    # =========================================================================

    def _upsert_model(self, data: Dict[str, Any]) -> bool:
        """Upsert a single model into the cache.

        Returns True if model was newly created, False if updated.
        """
        model_id = data.get("id", "")
        if not model_id:
            return False

        # Derive provider from model_id (e.g. "anthropic/claude-3.5-sonnet" -> "anthropic")
        provider = model_id.split("/")[0] if "/" in model_id else "unknown"

        # Parse pricing
        pricing = data.get("pricing", {}) or {}
        prompt_cost = self._price(pricing.get("prompt"))
        completion_cost = self._price(pricing.get("completion"))
        image_cost = self._price(pricing.get("image"))
        request_cost = self._price(pricing.get("request"))
        cache_read_cost = self._price(pricing.get("input_cache_read"))
        cache_write_cost = self._price(pricing.get("input_cache_write"))

        # Parse architecture
        arch = data.get("architecture", {}) or {}
        modality = arch.get("modality", "")
        input_modalities = arch.get("input_modalities", []) or []
        output_modalities = arch.get("output_modalities", []) or []
        tokenizer = arch.get("tokenizer", "")

        # Parse top provider
        top_prov = data.get("top_provider", {}) or {}
        top_ctx = top_prov.get("context_length") or 0
        top_max = top_prov.get("max_completion_tokens") or 0
        is_mod = top_prov.get("is_moderated", False)

        # Capabilities from supported_parameters and modality
        supported_params = data.get("supported_parameters", []) or []
        default_params = data.get("default_parameters", {}) or {}
        supports_tools = "tools" in supported_params
        supports_vision = "image" in input_modalities
        supports_streaming = True  # OpenRouter supports streaming for all
        supports_json_mode = "response_format" in supported_params
        supports_reasoning = "reasoning" in supported_params or "reasoning" in str(data.get("name", "")).lower()

        # Categorize
        category = self._categorize_model(data, supports_vision, supports_reasoning, prompt_cost)
        tier = self._tier_model(prompt_cost)
        tags = self._generate_tags(data, supports_tools, supports_vision, supports_reasoning)

        # Context length
        context_length = data.get("context_length") or 0
        max_completion = top_max or (context_length // 4 if context_length else 0)

        # Atomic upsert — avoids UniqueViolation from concurrent syncs
        now = datetime.utcnow()
        values = dict(
            model_id=model_id,
            slug=data.get("canonical_slug"),
            display_name=data.get("name", model_id),
            description=data.get("description"),
            provider=provider,
            prompt_cost=prompt_cost,
            completion_cost=completion_cost,
            image_cost=image_cost,
            request_cost=request_cost,
            cache_read_cost=cache_read_cost,
            cache_write_cost=cache_write_cost,
            context_length=context_length,
            max_completion_tokens=max_completion,
            modality=modality,
            input_modalities=input_modalities,
            output_modalities=output_modalities,
            tokenizer=tokenizer,
            supports_tools=supports_tools,
            supports_vision=supports_vision,
            supports_streaming=supports_streaming,
            supports_json_mode=supports_json_mode,
            supports_reasoning=supports_reasoning,
            supported_parameters=supported_params,
            top_provider_context=top_ctx,
            top_provider_max_tokens=top_max,
            is_moderated=is_mod,
            category=category,
            tier=tier,
            tags=tags,
            created_timestamp=data.get("created"),
            # DB column is "metadata", ORM attribute is "raw_data"
            metadata=data,
            # F141: listed again, active again (a delisting made it inactive).
            status="active",
            last_synced_at=now,
            updated_at=now,
        )

        # ON CONFLICT (model_id) DO UPDATE — all fields except model_id
        update_values = {k: v for k, v in values.items() if k != "model_id"}
        stmt = (
            pg_insert(OpenRouterModelCache.__table__)
            .values(**values)
            .on_conflict_do_update(
                index_elements=["model_id"],
                set_=update_values,
            )
        )
        self.db.execute(stmt)

        # Can't reliably distinguish insert vs update from ON CONFLICT;
        # caller uses this for stats only — default to "updated".
        return False

    # =========================================================================
    # Helpers
    # =========================================================================

    @staticmethod
    def _price(val) -> Optional[float]:
        """A listed price; None when it is not known. OpenRouter lists its router models
        (``openrouter/auto``) at -1: the price is that of the model it picks for the call."""
        try:
            price = float(val or 0)
        except (ValueError, TypeError):
            return 0.0
        return price if price >= 0 else None

    @staticmethod
    def _categorize_model(data: Dict, supports_vision: bool, supports_reasoning: bool,
                          prompt_cost: Optional[float]) -> str:
        """Categorize model by use-case."""
        name = (data.get("name") or "").lower()
        model_id = (data.get("id") or "").lower()

        if supports_reasoning or "reasoning" in name or "o1" in model_id or "o3" in model_id or "r1" in model_id:
            return "reasoning"
        if supports_vision and "vision" in name:
            return "vision"
        if any(kw in name for kw in ["code", "codex", "starcoder", "deepseek-coder", "codestral"]):
            return "coding"
        if prompt_cost is None:
            return "balanced"
        if prompt_cost == 0:
            return "free"
        if prompt_cost > 0.00001:  # >$10/1M tokens
            return "premium"
        if prompt_cost > 0.000001:  # >$1/1M tokens
            return "balanced"
        return "fast"

    @staticmethod
    def _tier_model(prompt_cost: Optional[float]) -> Optional[str]:
        """Assign a pricing tier; None when the price is not known."""
        if prompt_cost is None:
            return None
        if prompt_cost == 0:
            return "free"
        if prompt_cost <= 0.0000005:  # <= $0.50/1M tokens
            return "budget"
        if prompt_cost <= 0.000003:  # <= $3/1M tokens
            return "mid"
        return "premium"

    @staticmethod
    def _generate_tags(data: Dict, supports_tools: bool, supports_vision: bool, supports_reasoning: bool) -> List[str]:
        """Generate searchable tags."""
        tags = []
        name = (data.get("name") or "").lower()
        model_id = (data.get("id") or "").lower()

        if supports_tools:
            tags.append("function-calling")
        if supports_vision:
            tags.append("vision")
        if supports_reasoning:
            tags.append("reasoning")
        if "instruct" in name or "instruct" in model_id:
            tags.append("instruct")
        if "chat" in name:
            tags.append("chat")
        if "free" in name or (data.get("pricing", {}) or {}).get("prompt") == "0":
            tags.append("free")

        return tags

    # =========================================================================
    # Utility
    # =========================================================================

    def get_last_sync_time(self) -> Optional[datetime]:
        last_job = (
            self.db.query(OpenRouterSyncJob)
            .filter_by(status="completed")
            .order_by(OpenRouterSyncJob.completed_at.desc())
            .first()
        )
        return last_job.completed_at if last_job else None
