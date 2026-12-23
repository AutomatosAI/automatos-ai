"""
Workflows Consumer
==================

The in-memory stream manager of workflow executions.

PRD-125 Phase 3: Removed WorkflowAnalyticsService and ModelUsageTracker (dead code).
"""

from consumers.workflows.streaming import (
    get_stream_manager,
    WorkflowStreamManager,
)

__all__ = [
    'get_stream_manager',
    'WorkflowStreamManager',
]
