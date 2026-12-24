"""What a person adds to a Mission's budget when they resume it (``POST /api/missions/{mission_id}/resume``)."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

# From this share of the ceiling on, the dispatcher holds steps back (``services.budget_ceiling``'s CRITICAL band).
HELD_BACK_AT = 0.8


class RaiseTooSmall(ValueError):
    """Resume refused: with the amount given, the Mission would pause at its budget again."""

    def __init__(self, ceiling: float, spent: float):
        enough = (math.floor(spent / HELD_BACK_AT * 100) + 1) / 100  # the first whole cent above it
        add = math.ceil(round((enough - ceiling) * 100, 6)) / 100
        super().__init__(f"This mission has spent ${spent:,.2f} of its ${ceiling:,.2f} budget, so that amount would "
                         f"pause it again. Add at least ${add:,.2f}.")


def raised_budget(budget: Optional[Dict[str, Any]], tokens: Any, cost: Any) -> Dict[str, Any]:
    """``budget`` with the extra tokens and dollars added, as a new object: the database column is only saved when it
    is given one, so adding to the old object in place was lost."""
    old = budget or {}
    return {
        **old,
        **({"max_tokens": (old.get("max_tokens") or 0) + int(tokens)} if tokens else {}),
        **({"max_cost": (old.get("max_cost") or 0) + float(cost)} if cost else {}),
    }


def raised_ceiling(ceiling: float, spent: float, added: float = 0.0) -> Optional[float]:
    """The dollar ceiling a Mission resumes with, or None when it keeps the one it has (0 is no ceiling).

    With ``added`` it goes up by just that much, because the owner said how far it may go; ``RaiseTooSmall`` when the
    Mission would pause again all the same. Without it, a Mission that would pause again gets twice what it spent."""
    if ceiling <= 0:
        return None
    if added <= 0:
        return round(2.0 * spent, 2) if spent >= ceiling * HELD_BACK_AT else None
    raised = round(ceiling + added, 2)
    if spent >= raised * HELD_BACK_AT:
        raise RaiseTooSmall(ceiling, spent)
    return raised


__all__ = ["RaiseTooSmall", "raised_budget", "raised_ceiling"]
