"""The model calls of one API agent's Playbook step (``api.recipe_executor._execute_step``).

Each call first gives the run's database connection back (``release_if_read_only``), so that a run holds none while
the model thinks, and its tokens are counted. A step makes many calls (one per turn of its tools, the retries of an
empty answer, the fallback model), and the run's cost ceiling adds them all up.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from config import config
from core.database.read_release import release_if_read_only
from services.budgets.errors import is_spending_stop

logger = logging.getLogger(__name__)

FIRST_BACKOFF_SECONDS = 0.5
MAX_BACKOFF_SECONDS = 4.0


def tokens_of(response: Any) -> int:
    """The tokens one model call used, as its provider reported them."""
    usage = getattr(response, "usage", None)
    return int(usage.get("total_tokens") or 0) if isinstance(usage, dict) else 0


def is_empty(response: Any) -> bool:
    """An answer with no words and no tool call: the provider returned nothing, the model did not finish."""
    return bool(response) and not response.tool_calls and not (response.content or "").strip()


class StepModelCalls:
    """The model calls of one attempt at a step. ``tokens_spent`` is the caller's list, one entry per call: the
    caller still has it when the attempt times out or raises."""

    def __init__(self, db: Session, llm: Any, *, tokens_spent: List[int], step_order: int,
                 execution_id: Optional[str]) -> None:
        self.db = db
        self.llm = llm
        self.tokens_spent = tokens_spent
        self.step_order = step_order
        self.execution_id = execution_id
        self.gives_connection_back = config.CHATBOT_RELEASE_DB_BETWEEN_MODEL_CALLS

    async def _call(self, llm: Any, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Any:
        if self.gives_connection_back:
            release_if_read_only(self.db)
        response = await llm.generate_response(messages=messages, tools=tools)
        self.tokens_spent.append(tokens_of(response))
        return response

    async def answer(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Any:
        """The model's answer. An empty one is asked for again, then put to the fallback model: taken as it is, the
        step would end there without its last tool call."""
        response = await self._call(self.llm, messages, tools)
        if not is_empty(response):
            return response
        response = await self._asked_again(response, messages, tools)
        return await self._from_the_fallback(response, messages, tools) if is_empty(response) else response

    async def _asked_again(self, response: Any, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Any:
        budget = config.RECIPE_EMPTY_COMPLETION_RETRY_BUDGET
        for retry in range(budget):
            backoff = min(FIRST_BACKOFF_SECONDS * (2 ** retry), MAX_BACKOFF_SECONDS)
            logger.warning("[recipe_direct] Empty completion at step %s (retry %d/%d, backoff=%.1fs): no content and "
                           "no tool calls, retrying", self.step_order, retry + 1, budget, backoff)
            await asyncio.sleep(backoff)
            response = await self._call(self.llm, messages, tools)
            if response and not is_empty(response):
                break
        return response

    async def _from_the_fallback(self, empty: Any, messages: List[Dict[str, Any]],
                                 tools: List[Dict[str, Any]]) -> Any:
        """The fallback model's answer; ``empty`` when there is no such model or it fails too."""
        model = config.RECIPE_EMPTY_COMPLETION_FALLBACK_MODEL
        if not model:
            return empty
        logger.warning("[recipe_direct] Step %s is still answered with nothing: swapping to fallback model %s",
                       self.step_order, model)
        try:
            from core.llm.manager import create_llm_manager

            fallback = create_llm_manager(service_name="orchestrator", model=model, request_type="recipe_fallback")
            if self.execution_id and hasattr(fallback, "_tracking_ctx"):
                fallback._tracking_ctx["execution_id"] = self.execution_id
            return await self._call(fallback, messages, tools)
        except Exception as exc:
            if is_spending_stop(exc):
                raise
            logger.exception("[recipe_direct] Fallback model %s also failed at step %s", model, self.step_order)
            return empty


__all__ = ["StepModelCalls", "is_empty", "tokens_of"]
