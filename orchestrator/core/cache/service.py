"""
Caching Service - Redis-based caching for expensive operations
===============================================================

Reduces API costs and rate limits by caching:
- Embeddings (OpenAI API)
- Cloud file listings (Composio API)
"""

import hashlib
import json
import logging
from typing import Any, Optional, List, Dict
from datetime import timedelta

import redis
from redis import Redis

from config import config

logger = logging.getLogger(__name__)


class CacheService:
    """Redis-based caching service with workspace isolation"""

    # Cache TTLs (Time To Live). An embedding's is config.EMBEDDING_CACHE_TTL_SECONDS.
    TTL_CLOUD_LISTINGS = 300  # 5 minutes (cloud files don't change often)
    TTL_DOCUMENT_METADATA = 1800  # 30 minutes

    def __init__(self, redis_client: Redis):
        self.redis = redis_client
        logger.info("✅ CacheService initialized")

    def _key(self, namespace: str, key: str, workspace_id: Optional[str] = None) -> str:
        """Generate cache key with workspace isolation"""
        if workspace_id:
            return f"cache:{namespace}:{workspace_id}:{key}"
        return f"cache:{namespace}:{key}"

    def _hash(self, data: Any) -> str:
        """Generate hash for cache key"""
        if isinstance(data, str):
            content = data
        elif isinstance(data, (list, dict)):
            content = json.dumps(data, sort_keys=True)
        else:
            content = str(data)
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    # =========================================================================
    # EMBEDDING CACHE (Most important - OpenAI API costs)
    # =========================================================================

    def get_embedding(
        self,
        text: str,
        model: str = "default",
        workspace_id: Optional[str] = None,
    ) -> Optional[List[float]]:
        """Get cached embedding by text hash (scoped to ``workspace_id`` when provided)."""
        text_hash = self._hash(text)
        key = self._key("embedding", f"{model}:{text_hash}", workspace_id=workspace_id)

        try:
            cached = self.redis.get(key)
            if cached:
                logger.debug(f"✅ Cache hit: embedding for text hash {text_hash}")
                return json.loads(cached)
            return None
        except Exception as e:
            logger.warning(f"Cache get error: {e}")
            return None

    def set_embedding(
        self,
        text: str,
        embedding: List[float],
        model: str = "default",
        workspace_id: Optional[str] = None,
    ) -> None:
        """Cache embedding for ``EMBEDDING_CACHE_TTL_SECONDS`` (scoped to ``workspace_id`` when provided)."""
        text_hash = self._hash(text)
        key = self._key("embedding", f"{model}:{text_hash}", workspace_id=workspace_id)

        try:
            self.redis.set(key, json.dumps(embedding), ex=config.EMBEDDING_CACHE_TTL_SECONDS)
            logger.debug(f"💾 Cached embedding for text hash {text_hash}")
        except Exception as e:
            logger.warning(f"Cache set error: {e}")

    def get_embeddings_batch(
        self,
        texts: List[str],
        model: str = "default",
        workspace_id: Optional[str] = None,
    ) -> Dict[str, Optional[List[float]]]:
        """Get multiple embeddings at once (scoped to ``workspace_id`` when provided)."""
        if not texts:
            return {}
        result = {}
        keys = []

        for text in texts:
            text_hash = self._hash(text)
            keys.append(self._key("embedding", f"{model}:{text_hash}", workspace_id=workspace_id))

        try:
            cached_values = self.redis.mget(keys)
            for i, (text, cached) in enumerate(zip(texts, cached_values)):
                if cached:
                    result[text] = json.loads(cached)
                    logger.debug(f"✅ Cache hit: embedding {i+1}/{len(texts)}")
                else:
                    result[text] = None

            hit_rate = sum(1 for v in result.values() if v is not None) / len(texts) * 100
            logger.info(f"📊 Embedding cache hit rate: {hit_rate:.1f}% ({len(texts)} texts)")
            return result
        except Exception as e:
            logger.warning(f"Cache batch get error: {e}")
            return {text: None for text in texts}

    def set_embeddings_batch(
        self,
        embeddings: Dict[str, List[float]],
        model: str = "default",
        workspace_id: Optional[str] = None,
    ) -> None:
        """Cache multiple embeddings at once, each for ``EMBEDDING_CACHE_TTL_SECONDS``."""
        try:
            pipeline = self.redis.pipeline()
            for text, embedding in embeddings.items():
                text_hash = self._hash(text)
                key = self._key("embedding", f"{model}:{text_hash}", workspace_id=workspace_id)
                pipeline.set(key, json.dumps(embedding), ex=config.EMBEDDING_CACHE_TTL_SECONDS)
            pipeline.execute()
            logger.info(f"💾 Cached {len(embeddings)} embeddings")
        except Exception as e:
            logger.warning(f"Cache batch set error: {e}")

    # =========================================================================
    # CLOUD FILE LISTINGS CACHE (Composio API savings)
    # =========================================================================

    def get_cloud_listing(
        self,
        connection_id: int,
        path: str,
        list_type: str = "files"
    ) -> Optional[List[Dict]]:
        """Get cached cloud file/folder listing"""
        listing_key = f"{connection_id}:{path}:{list_type}"
        key = self._key("cloud_listing", listing_key)

        try:
            cached = self.redis.get(key)
            if cached:
                logger.info(f"✅ Cache hit: {list_type} listing for {path}")
                return json.loads(cached)
            return None
        except Exception as e:
            logger.warning(f"Cache get error: {e}")
            return None

    def set_cloud_listing(
        self,
        connection_id: int,
        path: str,
        listing: List[Dict],
        list_type: str = "files"
    ) -> None:
        """Cache cloud file/folder listing (5 min TTL)"""
        listing_key = f"{connection_id}:{path}:{list_type}"
        key = self._key("cloud_listing", listing_key)

        try:
            self.redis.setex(
                key,
                self.TTL_CLOUD_LISTINGS,
                json.dumps(listing)
            )
            logger.info(f"💾 Cached {list_type} listing for {path} (TTL: {self.TTL_CLOUD_LISTINGS}s)")
        except Exception as e:
            logger.warning(f"Cache set error: {e}")

    def invalidate_cloud_listing(self, connection_id: int) -> None:
        """Invalidate all cached listings for a connection"""
        try:
            pattern = self._key("cloud_listing", f"{connection_id}:*")
            keys = self.redis.keys(pattern)
            if keys:
                self.redis.delete(*keys)
                logger.info(f"🗑️  Invalidated {len(keys)} cloud listings for connection {connection_id}")
        except Exception as e:
            logger.warning(f"Cache invalidation error: {e}")

    # =========================================================================
    # STATISTICS & MONITORING
    # =========================================================================

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        try:
            info = self.redis.info('stats')
            return {
                "total_keys": self.redis.dbsize(),
                "hits": info.get('keyspace_hits', 0),
                "misses": info.get('keyspace_misses', 0),
                "hit_rate": info.get('keyspace_hits', 0) / max(info.get('keyspace_hits', 0) + info.get('keyspace_misses', 0), 1) * 100
            }
        except Exception as e:
            logger.error(f"Failed to get cache stats: {e}")
            return {}

    @staticmethod
    def _workspace_key_owned(raw_key: Any, ws: str) -> bool:
        key_str = raw_key.decode("utf-8", errors="ignore") if isinstance(raw_key, bytes) else str(raw_key)
        parts = key_str.split(":", 3)
        return len(parts) >= 4 and parts[0] == "cache" and parts[2] == ws

    def _delete_matching_workspace_keys(self, pattern: str, ws: str) -> int:
        deleted = 0
        if not hasattr(self.redis, "scan_iter"):
            keys = [k for k in self.redis.keys(pattern) if self._workspace_key_owned(k, ws)]
            return int(self.redis.delete(*keys) or 0) if keys else 0
        batch: List[Any] = []
        for key in self.redis.scan_iter(match=pattern, count=500):
            if not self._workspace_key_owned(key, ws):
                continue
            batch.append(key)
            if len(batch) >= 500:
                deleted += int(self.redis.delete(*batch) or 0)
                batch.clear()
        if batch:
            deleted += int(self.redis.delete(*batch) or 0)
        return deleted

    def clear_workspace(self, workspace_id: str, *, raise_on_error: bool = False) -> int:
        """Delete all workspace-scoped cache keys (`cache:*:{workspace_id}:*`)."""
        ws = str(workspace_id or "").strip()
        if not ws or any(ch in ws for ch in "*?[]\\:"):
            logger.warning("Refusing clear_workspace for invalid workspace_id=%r", workspace_id)
            return 0
        try:
            deleted = self._delete_matching_workspace_keys(f"cache:*:{ws}:*", ws)
            if deleted:
                logger.info("Cleared %d cache key(s) for workspace %s", deleted, ws)
            return deleted
        except Exception as e:  # noqa: BLE001 — Redis client errors logged or re-raised on request
            logger.error("Failed to clear workspace cache for %s: %s", ws, e)
            if raise_on_error:
                raise
            return 0

    def clear_namespace(self, namespace: str, workspace_id: Optional[str] = None) -> int:
        """Clear all keys in a namespace"""
        try:
            pattern = self._key(namespace, "*", workspace_id)
            keys = self.redis.keys(pattern)
            if keys:
                self.redis.delete(*keys)
                logger.info(f"🗑️  Cleared {len(keys)} keys from namespace '{namespace}'")
                return len(keys)
            return 0
        except Exception as e:
            logger.error(f"Failed to clear namespace: {e}")
            return 0


# Global cache instance (initialized on first use)
_cache_service: Optional[CacheService] = None


def get_cache_service() -> CacheService:
    """Get or create global cache service instance"""
    global _cache_service

    if _cache_service is None:
        from core.redis.client import get_redis_client
        redis_wrapper = get_redis_client()
        if redis_wrapper is None:
            logger.warning("Redis not available — cache operations will be no-ops")
            # Return a no-op cache service with a fake redis
            _cache_service = CacheService(_NoOpRedis())
        else:
            # RedisClient is a pub/sub wrapper — get the actual redis.Redis instance
            _cache_service = CacheService(redis_wrapper.get_redis())

    return _cache_service


class _NoOpRedis:
    """Stub that silently ignores all cache operations when Redis is unavailable"""
    def get(self, *a, **kw): return None
    def set(self, *a, **kw): pass
    def setex(self, *a, **kw): pass
    def mget(self, *a, **kw): return [None] * len(a[0]) if a else []
    def keys(self, *a, **kw): return []
    def scan_iter(self, *a, **kw): return iter(())
    def delete(self, *a, **kw): pass
    def dbsize(self, *a, **kw): return 0
    def info(self, *a, **kw): return {}
    def pipeline(self): return _NoOpPipeline()


class _NoOpPipeline:
    """Stub pipeline for no-op Redis"""
    def set(self, *a, **kw): return self
    def execute(self): return []
