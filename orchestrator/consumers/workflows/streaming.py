"""
Workflow Execution Stream Manager
=================================

Holds the in-memory event queues and recent-event history of workflow executions,
and broadcasts an execution's events to the queues subscribed to it.
"""

from typing import Dict, Any, Optional, List
from datetime import datetime
import asyncio
import logging

logger = logging.getLogger(__name__)


class WorkflowStreamManager:
    """
    Manages SSE streams for workflow executions.
    
    Features:
    - Multiple concurrent streams per workflow execution
    - In-memory event queues (no Redis dependency)
    - Automatic cleanup on client disconnect
    - Heartbeat to keep connections alive
    - Zero polling required
    - EVENT REPLAY: Stores recent events for late-connecting clients
    """
    
    def __init__(self):
        # {execution_id: [queue1, queue2, ...]}
        self._streams: Dict[int, List[asyncio.Queue]] = {}
        # {execution_id: [event1, event2, ...]} - Recent events for replay
        self._event_history: Dict[int, List[Dict[str, Any]]] = {}
        self._lock = asyncio.Lock()
        self._max_history = 100  # Keep last 100 events per execution
    
    async def create_stream(self, execution_id: int) -> asyncio.Queue:
        """Create a new SSE stream for an execution with event replay"""
        async with self._lock:
            queue = asyncio.Queue(maxsize=1000)  # Large queue for busy workflows
            
            if execution_id not in self._streams:
                self._streams[execution_id] = []
            
            self._streams[execution_id].append(queue)
            
            # REPLAY: Send any missed events to the new subscriber
            if execution_id in self._event_history:
                for event in self._event_history[execution_id]:
                    try:
                        queue.put_nowait(event)
                    except asyncio.QueueFull:
                        logger.warning(f"⚠️ Queue full during replay for execution {execution_id}")
                        break
                logger.info(f"📡 SSE stream created for execution {execution_id} - replayed {len(self._event_history[execution_id])} events")
            else:
                logger.info(f"📡 SSE stream created for execution {execution_id} (total streams: {len(self._streams[execution_id])})")
            
            return queue
    
    async def remove_stream(self, execution_id: int, queue: asyncio.Queue):
        """Remove a stream when client disconnects"""
        async with self._lock:
            if execution_id in self._streams:
                try:
                    self._streams[execution_id].remove(queue)
                    remaining = len(self._streams[execution_id])
                    
                    if remaining == 0:
                        del self._streams[execution_id]
                        logger.info(f"📡 Last SSE stream removed for execution {execution_id}")
                    else:
                        logger.info(f"📡 SSE stream removed for execution {execution_id} ({remaining} remaining)")
                except ValueError:
                    pass
    
    async def cleanup_execution(self, execution_id: int):
        """Clean up all data for a completed execution"""
        async with self._lock:
            if execution_id in self._event_history:
                del self._event_history[execution_id]
                logger.debug(f"🧹 Cleaned up event history for execution {execution_id}")
            if execution_id in self._streams:
                del self._streams[execution_id]
                logger.debug(f"🧹 Cleaned up streams for execution {execution_id}")
    
    async def broadcast_event(
        self,
        execution_id: int,
        event_type: str,
        data: Dict[str, Any]
    ):
        """
        Broadcast event to all streams for this execution.
        Non-blocking - drops events if queue is full.
        ALSO stores events for replay to late-connecting clients.
        """
        async with self._lock:
            event = {
                "type": event_type,
                "data": data,
                "timestamp": datetime.now().isoformat()
            }
            
            # ALWAYS store event for replay, even if no streams yet
            if execution_id not in self._event_history:
                self._event_history[execution_id] = []
            self._event_history[execution_id].append(event)
            
            # Trim history if too long
            if len(self._event_history[execution_id]) > self._max_history:
                self._event_history[execution_id] = self._event_history[execution_id][-self._max_history:]
            
            if execution_id not in self._streams:
                # No active streams yet, but event is stored for replay
                logger.debug(f"📦 Stored {event_type} event for execution {execution_id} (no active streams yet)")
                return
            
            # Send to all active streams
            dead_queues = []
            success_count = 0
            
            for queue in self._streams[execution_id]:
                try:
                    # Non-blocking put - if queue full, skip this client
                    queue.put_nowait(event)
                    success_count += 1
                except asyncio.QueueFull:
                    logger.warning(f"⚠️ Queue full for execution {execution_id}, dropping event")
                    dead_queues.append(queue)
                except Exception as e:
                    logger.error(f"❌ Error broadcasting to queue: {e}")
                    dead_queues.append(queue)
            
            # Clean up dead queues
            for queue in dead_queues:
                try:
                    self._streams[execution_id].remove(queue)
                except ValueError:
                    pass
            
            if success_count > 0:
                logger.debug(f"📤 Broadcast {event_type} to {success_count} stream(s) for execution {execution_id}")
    
    def has_active_streams(self, execution_id: int) -> bool:
        """Check if execution has any active streams"""
        return execution_id in self._streams and len(self._streams[execution_id]) > 0
    
    def get_active_stream_count(self, execution_id: int) -> int:
        """Get number of active streams for execution"""
        return len(self._streams.get(execution_id, []))
    
    async def broadcast_log(
        self,
        execution_id: int,
        level: str,
        message: str,
        details: Optional[Dict[str, Any]] = None
    ):
        """
        Broadcast a structured log event.

        Args:
            execution_id: Workflow execution ID
            level: Log level (INFO, DEBUG, WARNING, ERROR)
            message: Short summary message
            details: Full details dictionary (not truncated)
        """
        await self.broadcast_event(
            execution_id=execution_id,
            event_type="execution_log",
            data={
                "level": level,
                "message": message,
                "details": details or {},
                "truncated": False  # Never truncate!
            }
        )

    async def broadcast_workflow_update(
        self,
        execution_id: int,
        workflow_id: str,
        status: str,
        current_step: Optional[str] = None,
        progress: Optional[float] = None,
    ):
        """
        Broadcast a workflow-update event (US-015).

        Args:
            execution_id: Workflow execution ID (for stream routing)
            workflow_id: Workflow definition or execution ID string
            status: Current status (running, completed, failed, paused)
            current_step: Name of the currently executing step
            progress: Completion ratio 0.0 - 1.0
        """
        payload: Dict[str, Any] = {
            "workflowId": workflow_id,
            "status": status,
        }
        if current_step is not None:
            payload["currentStep"] = current_step
        if progress is not None:
            payload["progress"] = progress
        await self.broadcast_event(
            execution_id=execution_id,
            event_type="workflow-update",
            data=payload,
        )


# Global singleton instance
_stream_manager: Optional[WorkflowStreamManager] = None


def get_stream_manager() -> WorkflowStreamManager:
    """Get or create global stream manager singleton"""
    global _stream_manager
    if _stream_manager is None:
        _stream_manager = WorkflowStreamManager()
    return _stream_manager


def format_execution_log(
    level: str,
    message: str,
    details: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Format execution log with full details for SSE streaming.
    
    Frontend can show summary in UI and expand for full details.
    NO TRUNCATION - everything is preserved.
    
    Args:
        level: Log level (INFO, DEBUG, WARNING, ERROR)
        message: Short summary message for UI
        details: Full details dictionary
        
    Returns:
        Formatted log event
    """
    return {
        "timestamp": datetime.now().isoformat(),
        "level": level,
        "message": message,
        "details": details or {},
        "truncated": False
    }

