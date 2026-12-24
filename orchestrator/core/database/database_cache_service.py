"""
Database Knowledge Cache Statistics
===================================
PRD-21: reads the cache counters kept in Redis for a workspace's database sources.

Nothing caches a schema or a query result, so nothing adds to the counters. The statistics route
still answers with them, so its fields stay the same.
"""

import logging
from typing import Dict, Any
from redis.exceptions import RedisError

logger = logging.getLogger(__name__)


class DatabaseCacheService:
    """
    Reads the database knowledge cache counters from Redis.
    """
    
    def __init__(self, redis_client = None):
        """Initialize Redis connection using centralized client."""
        if redis_client:
            self.redis_client = redis_client
        else:
            # Use centralized Redis client
            from core.redis.client import get_redis_client
            redis_from_central = get_redis_client()
            if redis_from_central:
                self.redis_client = redis_from_central.get_redis()
                logger.info("Using centralized Redis client for database cache")
            else:
                raise ValueError("Redis client not initialized")
        self.STATS_PREFIX = "db:stats:"
        
        logger.info("Database cache service initialized with Redis")
    
    # ========================================================================
    # Statistics and Monitoring
    # ========================================================================
    
    def get_cache_stats(self, tenant_id: int) -> Dict[str, Any]:
        """
        Get cache statistics for monitoring.
        """
        try:
            stats = {
                'schema_cache_hits': self._get_stat(f"schema_cache_hits:{tenant_id}"),
                'schema_cache_misses': self._get_stat(f"schema_cache_misses:{tenant_id}"),
                'query_cache_hits': self._get_stat(f"query_cache_hits:{tenant_id}"),
                'query_cache_misses': self._get_stat(f"query_cache_misses:{tenant_id}"),
                'query_cache_writes': self._get_stat(f"query_cache_writes:{tenant_id}")
            }
            
            # Calculate hit rates
            schema_total = stats['schema_cache_hits'] + stats['schema_cache_misses']
            query_total = stats['query_cache_hits'] + stats['query_cache_misses']
            
            stats['schema_hit_rate'] = (
                (stats['schema_cache_hits'] / schema_total * 100) 
                if schema_total > 0 else 0
            )
            stats['query_hit_rate'] = (
                (stats['query_cache_hits'] / query_total * 100)
                if query_total > 0 else 0
            )
            
            return stats
            
        except RedisError as e:
            logger.error(f"Failed to get cache stats: {e}")
            return {}
    
    # ========================================================================
    # Helper Methods
    # ========================================================================
    
    def _get_stat(self, stat_key: str) -> int:
        """Get a statistics value."""
        try:
            key = f"{self.STATS_PREFIX}{stat_key}"
            value = self.redis_client.get(key)
            return int(value) if value else 0
        except (RedisError, ValueError):
            return 0


# Singleton instance
_cache_service = None

def get_database_cache_service(redis_client = None) -> DatabaseCacheService:
    """Get or create the database cache service singleton using centralized client."""
    global _cache_service
    if _cache_service is None:
        _cache_service = DatabaseCacheService(redis_client=redis_client)
    return _cache_service
