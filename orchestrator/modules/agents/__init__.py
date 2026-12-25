"""
Agents Module
=============

Agent lifecycle and factory.

Usage:
    from modules.agents import AgentFactory
    
    factory = AgentFactory(db_session)

Sellable as: automatos-agents
"""

# Factory exports
from .factory import (
    AgentFactory,
    AgentRuntime,
    AgentMetadata,
    AgentLifecycle,
    ModelConfiguration,
)

__all__ = [
    # Factory
    "AgentFactory",
    "AgentRuntime",
    "AgentMetadata",
    "AgentLifecycle",
    "ModelConfiguration",
]
