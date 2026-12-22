"""PRD-299 wave 4, part sites-a: the handlers of the actions this part adds, by action name.

The platform executor merges this table into ``PLATFORM_HANDLERS``. Each handler runs as it is: none of these
answers holds anything a server key reads differently from any other caller (counts and sums of the workspace's
model calls and of its knowledge-base ratings; agents named by id only).
"""
from typing import Callable, Dict

from modules.tools.discovery.handlers_llm_spend import (
    get_cost_projections,
    get_cost_recommendations,
    get_llm_summary,
    get_model_comparison,
)
from modules.tools.discovery.handlers_rag_feedback import get_rag_feedback_stats

HANDLERS: Dict[str, Callable] = {
    "platform_get_llm_summary": get_llm_summary,
    "platform_get_model_comparison": get_model_comparison,
    "platform_get_cost_projections": get_cost_projections,
    "platform_get_cost_recommendations": get_cost_recommendations,
    "platform_get_rag_feedback_stats": get_rag_feedback_stats,
}

__all__ = ["HANDLERS"]
