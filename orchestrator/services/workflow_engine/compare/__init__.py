"""PRD-320 US-202: what a new version of a workflow changes, and US-205: the way that a made-up case takes through one."""
from services.workflow_engine.compare.cases import follow
from services.workflow_engine.compare.differ import compare

__all__ = ["compare", "follow"]
