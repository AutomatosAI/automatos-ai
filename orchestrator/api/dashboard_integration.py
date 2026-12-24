"""
PRD-06: Dashboard Integration Helpers
Integration functions to connect analytics with existing systems

NOTE: WebSocket removed - using AI SDK SSE streaming instead
"""

import asyncio
import logging
from fastapi import FastAPI

from core.services.analytics_engine import AnalyticsEngine

logger = logging.getLogger(__name__)

# Global instances
analytics_engine = None
redis_client = None

async def startup_dashboard(app: FastAPI):
    """Initialize dashboard services on startup"""
    global analytics_engine, redis_client
    
    try:
        # Initialize analytics engine
        analytics_engine = AnalyticsEngine()
        
        # Use centralized Redis client for real-time updates
        from core.redis.client import get_redis_client
        redis_client = get_redis_client()
        if redis_client:
            analytics_engine.redis_client = redis_client
            logger.info("Redis connection established for real-time updates")
        else:
            logger.warning("Redis client not initialized for real-time updates")
        
        logger.info("Dashboard services initialized successfully")
        
    except Exception as e:
        logger.error(f"Error initializing dashboard services: {e}")

async def shutdown_dashboard(app: FastAPI):
    """Cleanup dashboard services on shutdown"""
    try:
        # Close Redis connection
        if redis_client:
            try:
                redis_client.close()
            except AttributeError:
                pass  # Redis client may not have close method
        
        logger.info("Dashboard services shutdown complete")
        
    except Exception as e:
        logger.error(f"Error shutting down dashboard services: {e}")

def register_dashboard_routes(app: FastAPI):
    """Register dashboard API routes"""
    from api.analytics_api import router as analytics_router
    
    app.include_router(analytics_router)
    # WebSocket router removed - using AI SDK SSE streaming
    
    logger.info("Dashboard API routes registered")
