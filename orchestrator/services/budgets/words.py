"""What people are told about a workspace's spending limit (PRD-307 §10.1)."""
from __future__ import annotations

from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Tuple

from services.budgets.errors import WHERE_TO_CHANGE
from services.budgets.periods import DAY
from services.budgets.store import PeriodSpend, Standing

CENT = Decimal("0.01")
REACHED = 100


def usd(amount: Decimal) -> str:
    return f"${amount.quantize(CENT, rounding=ROUND_HALF_UP):,.2f}"


def _when(at: datetime) -> str:
    return f"{at.day} {at:%b %Y at %H:%M} UTC"


def _name(spend: PeriodSpend) -> str:
    return "daily" if spend.period.kind == DAY else "monthly"


def _spent_in(spend: PeriodSpend) -> str:
    return f"{usd(spend.spent_usd)} is spent {'today' if spend.period.kind == DAY else 'this month'}"


def stop_sentence(standing: Standing) -> str:
    """Why a call was refused: which limit, how much is spent, when it resets and where to change it."""
    spend = standing.stopped_by
    if spend is None or spend.limit_usd is None:
        raise ValueError("no limit stops this workspace")
    limit = f"This workspace's {_name(spend)} spending limit of {usd(spend.limit_usd)}"
    if spend.reached():
        state = f"{limit} is reached: {_spent_in(spend)}."
    else:
        state = f"{limit} is nearly used: {_spent_in(spend)} and calls already running may use the rest."
    return (f"{state} It resets on {_when(spend.period.end)}. "
            f"An owner or admin can change it in {WHERE_TO_CHANGE}.")


def notice(spend: PeriodSpend, percent: int, *, stops: bool) -> Tuple[str, str]:
    """The title and the message for a limit whose spend reached ``percent`` of it."""
    limit = usd(spend.limit_usd or CENT)
    resets = f"It resets on {_when(spend.period.end)}."
    figures = f"{_spent_in(spend)}, of a limit of {limit}."
    if percent < REACHED:
        then = "At the limit, work that uses a model stops." if stops else "This limit only warns: work goes on."
        return f"{percent}% of the {_name(spend)} spending limit is used", f"{figures} {then} {resets}"
    then = (f"Work that uses a model has stopped. It starts again when the limit resets, or when an owner or admin "
            f"raises it in {WHERE_TO_CHANGE}." if stops else "This limit only warns: work goes on.")
    return f"The {_name(spend)} spending limit is reached", f"{figures} {then} {resets}"
