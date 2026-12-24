"""
PRD-06: Analytics Engine
Real-time analytics and metrics calculation for the dashboard
"""

import json
import logging
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Any, Dict, Iterator, Optional

import psutil
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from core.models import Agent, Workflow, WorkflowExecution
from core.models.orchestration import OrchestrationRun, OrchestrationTask

logger = logging.getLogger(__name__)

# What the context section answers when nothing was optimized, or when it cannot be read.
NO_CONTEXT_METRICS = {"tokensSaved": 0, "avgCompressionRatio": 1.0, "totalOptimizations": 0, "efficiency": 0.0}
# The learning section's keys. No table stores these figures, so each one is zero.
NO_LEARNING_METRICS = {
    "totalMemoryItems": 0, "recentMemoryItems": 0, "knowledgeNodes": 0, "activeCollaborations": 0,
    "totalCollaborations": 0, "knowledgeGrowth": 0, "memoryConsolidations": 0, "avgImprovement": 0.0,
}


class AnalyticsEngine:
    """
    Calculates and aggregates analytics data for the dashboard.

    Given a session (``db``), the engine reads through it and rolls it back when a read fails, so the caller can go
    on using it. Given none, each read opens a session of its own and closes it: one engine serves a whole process,
    and a read that fails must not leave the next one an aborted transaction.
    """

    def __init__(self, db: Optional[Session] = None):
        # Use centralized Redis client
        from core.redis.client import get_redis_client
        self.redis_client = get_redis_client()
        if not self.redis_client:
            logger.warning("Redis client not initialized")
        self.db = db

    @contextmanager
    def _session(self) -> Iterator[Session]:
        """The session one read uses (see the class)."""
        if self.db is not None:
            try:
                yield self.db
            except Exception:
                self.db.rollback()
                raise
            return
        from core.database.database import SessionLocal

        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    async def get_dashboard_overview(self) -> Dict[str, Any]:
        """
        Get comprehensive dashboard overview data
        """
        try:
            # Get system health metrics
            system_health = await self._get_system_health()
            
            # Get agent metrics
            agent_metrics = await self._get_agent_metrics()
            
            # Get workflow metrics
            workflow_metrics = await self._get_workflow_metrics()
            
            # Get context optimization metrics
            context_metrics = await self._get_context_metrics()
            
            # Get learning metrics
            learning_metrics = await self._get_learning_metrics()
            
            return {
                "systemHealth": system_health,
                "agentMetrics": agent_metrics,
                "workflowMetrics": workflow_metrics,
                "contextMetrics": context_metrics,
                "learningMetrics": learning_metrics,
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error getting dashboard overview: {e}", exc_info=True)
            return {"error": str(e)}
    
    async def _get_system_health(self) -> Dict[str, Any]:
        """Get real-time system health metrics"""
        try:
            # CPU and Memory usage
            cpu_percent = psutil.cpu_percent(interval=None)
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage('/')
            
            # Database connection health
            db_health = await self._check_database_health()
            
            # Redis health
            redis_health = await self._check_redis_health()
            
            return {
                "cpuUsage": cpu_percent,
                "memoryUsage": memory.percent,
                "diskUsage": disk.percent,
                "databaseStatus": "healthy" if db_health else "unhealthy",
                "redisStatus": "healthy" if redis_health else "unhealthy",
                "uptime": self._get_system_uptime()
            }
            
        except Exception as e:
            logger.error(f"Error getting system health: {e}", exc_info=True)
            return {"error": str(e)}
    
    async def _get_agent_metrics(self) -> Dict[str, Any]:
        """Get agent performance metrics"""
        try:
            # Active agents count
            with self._session() as db:
                active_agents = db.query(Agent).filter(Agent.status == 'active').count()
                total_agents = db.query(Agent).count()
            
            # Real counts only — agent success/exec/tokens are omitted until a real source exists (mission success rate lives in _get_workflow_metrics), not faked
            return {
                "activeAgents": active_agents,
                "totalAgents": total_agents,
            }
            
        except Exception as e:
            logger.error(f"Error getting agent metrics: {e}", exc_info=True)
            return {"error": str(e)}
    
    async def _get_workflow_metrics(self) -> Dict[str, Any]:
        """Get workflow execution metrics"""
        try:
            with self._session() as db:
                return self._workflow_figures(db)
        except Exception as e:
            logger.error(f"Error getting workflow metrics: {e}", exc_info=True)
            return {"error": str(e)}

    @staticmethod
    def _workflow_figures(db: Session) -> Dict[str, Any]:
        """The counts of legacy workflows and of Missions, and the two together."""
        total_workflows = db.query(Workflow).count()
        completed_workflows = db.query(Workflow).filter(Workflow.status == 'completed').count()
        pending_workflows = db.query(Workflow).filter(Workflow.status == 'pending').count()

        total_executions = db.query(WorkflowExecution).count()
        successful_executions = db.query(WorkflowExecution).filter(WorkflowExecution.status == 'completed').count()

        # Recent activity (last hour)
        since = datetime.now() - timedelta(hours=1)
        recent_workflows = db.query(Workflow).filter(Workflow.created_at >= since).count()

        # Include orchestration missions (PRD-82A) — missions bypass WorkflowExecution
        total_missions = db.query(OrchestrationRun).count()
        completed_missions = db.query(OrchestrationRun).filter(OrchestrationRun.state == "completed").count()
        total_mission_tasks = db.query(OrchestrationTask).count()
        verified_mission_tasks = db.query(OrchestrationTask).filter(OrchestrationTask.state == "verified").count()

        # Combined across legacy workflows + orchestration missions
        combined_workflows = total_workflows + total_missions
        combined_completed = completed_workflows + completed_missions
        combined_total = total_executions + total_mission_tasks
        combined_success = successful_executions + verified_mission_tasks

        return {
            "totalWorkflows": combined_workflows,
            "completedWorkflows": combined_completed,
            "pendingWorkflows": pending_workflows,
            "completionRate": round((combined_completed / combined_workflows * 100) if combined_workflows > 0 else 0, 2),
            "totalExecutions": combined_total,
            "successfulExecutions": combined_success,
            "successRate": round((combined_success / combined_total * 100) if combined_total > 0 else 0, 2),
            "recentWorkflows": recent_workflows,
            "totalMissions": total_missions,
            "completedMissions": completed_missions,
            "totalMissionTasks": total_mission_tasks,
            "verifiedMissionTasks": verified_mission_tasks,
        }
    
    async def _get_context_metrics(self) -> Dict[str, Any]:
        """Get context optimization metrics from the database; zeros where the table does not exist."""
        try:
            with self._session() as db:
                return self._context_figures(db)
        except Exception:
            logger.exception("Error getting context metrics")
            return dict(NO_CONTEXT_METRICS)

    @staticmethod
    def _context_figures(db: Session) -> Dict[str, Any]:
        """The totals of ``context_optimization_metrics``."""
        table_exists = db.execute(text("""
            SELECT COUNT(*)
            FROM information_schema.tables
            WHERE table_name = 'context_optimization_metrics'
        """)).scalar()
        if not table_exists:
            return dict(NO_CONTEXT_METRICS)

        tokens_saved, total_optimizations, avg_compression = db.execute(text("""
            SELECT COALESCE(SUM(tokens_saved), 0), COUNT(*), COALESCE(AVG(compression_ratio), 1.0)
            FROM context_optimization_metrics
        """)).one()
        efficiency = 0.0
        if total_optimizations > 0:
            efficiency = min(((tokens_saved / total_optimizations) * avg_compression) / 1000, 1.0) * 100
        return {
            "tokensSaved": tokens_saved,
            "avgCompressionRatio": avg_compression or 1.0,
            "totalOptimizations": total_optimizations,
            "efficiency": efficiency,
        }

    async def _get_learning_metrics(self) -> Dict[str, Any]:
        """The learning and memory section, every figure zero (see ``NO_LEARNING_METRICS``)."""
        return dict(NO_LEARNING_METRICS)

    async def _check_database_health(self) -> bool:
        """Check if database is healthy"""
        try:
            with self._session() as db:
                db.execute(select(1))
            return True
        except Exception:
            logger.exception("The database health check failed")
            return False

    async def _check_redis_health(self) -> bool:
        """Check if Redis is healthy"""
        return bool(self.redis_client) and self.redis_client.test_connection()
    
    def _get_system_uptime(self) -> str:
        """Get system uptime"""
        try:
            uptime_seconds = psutil.boot_time()
            uptime = datetime.now() - datetime.fromtimestamp(uptime_seconds)
            return str(uptime).split('.')[0]  # Remove microseconds
        except Exception:
            return "Unknown"
    
    async def get_agent_analytics(self, agent_id: int, period: str = "7d") -> Dict[str, Any]:
        """Get detailed analytics for a specific agent.

        Per-agent execution metrics (success rate, avg time, tokens) have no
        persisted source yet — track_agent_execution only logs/publishes to
        Redis — so they are omitted rather than faked. Mission-level success
        rate lives in _get_workflow_metrics.
        """
        try:
            return {
                "agentId": agent_id,
                "period": period,
            }

        except Exception as e:
            logger.error(f"Error getting agent analytics: {e}", exc_info=True)
            return {"error": str(e)}
    
    async def track_agent_execution(
        self,
        agent_id: int,
        workflow_id: int,
        execution_time: float,
        tokens_used: int = 0,
        success: bool = True,
        error_message: str = None,
        context_optimization_applied: bool = False,
        memory_items_created: int = 0,
        collaboration_sessions: int = 0
    ):
        """Track agent execution for analytics"""
        try:
            # For now, just log the tracking
            logger.info(f"Agent {agent_id} executed workflow {workflow_id} in {execution_time}s")
            
            # Publish update to Redis for real-time dashboard
            if self.redis_client:
                update = {
                    "type": "agent_execution",
                    "agent_id": agent_id,
                    "workflow_id": workflow_id,
                    "execution_time": execution_time,
                    "success": success,
                    "timestamp": datetime.now().isoformat()
                }
                self.redis_client.publish("dashboard_updates", json.dumps(update))
            
        except Exception as e:
            logger.error(f"Error tracking agent execution: {e}", exc_info=True)
    
    async def track_context_optimization(
        self,
        original_tokens: int,
        optimized_tokens: int,
        optimization_type: str,
        pattern_used: str = None,
        execution_time: float = None
    ):
        """Track context optimization for analytics"""
        try:
            # For now, just log the tracking
            logger.info(f"Context optimization: {original_tokens} -> {optimized_tokens} tokens")
            
            # Publish update to Redis
            if self.redis_client:
                update = {
                    "type": "context_optimization",
                    "tokens_saved": original_tokens - optimized_tokens,
                    "compression_ratio": optimized_tokens / original_tokens,
                    "timestamp": datetime.now().isoformat()
                }
                self.redis_client.publish("dashboard_updates", json.dumps(update))
            
        except Exception as e:
            logger.error(f"Error tracking context optimization: {e}", exc_info=True)
    
    async def track_learning_progress(
        self,
        agent_id: int,
        knowledge_items: int = 0,
        memory_consolidations: int = 0,
        performance_improvement: float = 0.0,
        knowledge_transfers: int = 0
    ):
        """Track learning progress for analytics"""
        try:
            # For now, just log the tracking
            logger.info(f"Learning progress for agent {agent_id}: {knowledge_items} items")
            
            # Publish update to Redis
            if self.redis_client:
                update = {
                    "type": "learning_progress",
                    "agent_id": agent_id,
                    "knowledge_items": knowledge_items,
                    "performance_improvement": performance_improvement,
                    "timestamp": datetime.now().isoformat()
                }
                self.redis_client.publish("dashboard_updates", json.dumps(update))
            
        except Exception as e:
            logger.error(f"Error tracking learning progress: {e}", exc_info=True)
    
    async def get_real_time_metrics(self) -> Dict[str, Any]:
        """Get real-time metrics for WebSocket updates"""
        try:
            # Get current system metrics
            system_health = await self._get_system_health()
            
            return {
                "systemHealth": system_health,
                "recentExecutions": 0,
                "recentOptimizations": 0,
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error getting real-time metrics: {e}", exc_info=True)
            return {"error": str(e)}