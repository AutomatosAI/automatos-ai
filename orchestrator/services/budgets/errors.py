"""The two ways a spending limit stops a model call (PRD-307 §10.3).

Both are stops, not failures: a caller ends the work with the sentence, holds it where it can come back, and never
retries it, compacts it or folds it into a reply (``services.credits.routing.is_credit_stop`` counts them).
"""
from __future__ import annotations

from typing import Any, Mapping

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

BUDGET_EXCEEDED_CODE = "budget_exceeded"
BUDGET_UNAVAILABLE_CODE = "budget_check_unavailable"
SPENDING_STOP_CODES = frozenset({BUDGET_EXCEEDED_CODE, BUDGET_UNAVAILABLE_CODE})
WHERE_TO_CHANGE = "Settings → Limits"
# For someone who is not of the workspace (a channel's or a website's visitor): no figures, nothing to change.
VISITOR_MESSAGE = "I can't answer right now. Please try again later."
UNAVAILABLE_MESSAGE = ("This workspace has a spending limit and it could not be checked just now, so the model was "
                       "not called. Try again in a minute. An owner or admin can change the limit in "
                       f"{WHERE_TO_CHANGE}.")


class SpendingStop(Exception):
    """A model call the workspace's spending limit stopped before it was made."""

    error_code = BUDGET_EXCEEDED_CODE
    status_code = 402

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class BudgetExceededError(SpendingStop):
    """The workspace's spend, with what its calls under way may cost, is at its limit."""


class BudgetCheckUnavailableError(SpendingStop):
    """The limit could not be read, and the workspace (or the install) chose to stop then."""

    error_code = BUDGET_UNAVAILABLE_CODE
    status_code = 503

    def __init__(self, message: str = UNAVAILABLE_MESSAGE) -> None:
        super().__init__(message)


def is_spending_stop(exc: Any) -> bool:
    """Whether ``exc`` is a stop of the workspace's spending limit."""
    return getattr(exc, "error_code", None) in SPENDING_STOP_CODES


def stopped_by_limit(result: Any) -> bool:
    """Whether a run's result (``execute_with_prompt``'s dict) says a spending limit stopped it."""
    return (isinstance(result, Mapping) and result.get("status") != "success"
            and result.get("error_code") in SPENDING_STOP_CODES)


def _answer(_request: Request, exc: Exception) -> JSONResponse:
    stop = exc if isinstance(exc, SpendingStop) else BudgetCheckUnavailableError()
    return JSONResponse(status_code=stop.status_code,
                        content={"detail": {"code": stop.error_code, "message": stop.message}})


def install_spending_stop_handler(app: FastAPI) -> None:
    """A stop that reaches a route answers 402 or 503 with its code and sentence, never a 500."""
    app.add_exception_handler(SpendingStop, _answer)
