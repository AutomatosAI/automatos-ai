"""A failed Mission step's result says whether its run had already changed something.

The dispatcher queues a failed step again, from its beginning, only when the run before it changed nothing: it reads
``stopped_part_way`` on the result. The agent factory sets it on the results it gives itself. A run that its time
limit stops, or that ends with an error the factory lets through, gives no such result, so what it had called is read
here from the calls it made (``services.budgets.stopped_work``), the one under way included.
"""
from __future__ import annotations

from typing import Any, Awaitable, Dict, List

PART_WAY = "stopped_part_way"


async def says_if_it_acted(work: Awaitable[Dict[str, Any]]) -> Dict[str, Any]:
    """``work``'s result; a failed one that does not say whether the run had acted now does, and when it had, its
    error names what was already done."""
    from services.budgets.stopped_work import noting_calls

    with noting_calls() as calls:
        result = await work
    if result.get("status") != "error" or PART_WAY in result:
        return result
    return _marked(result, calls)


def _marked(result: Dict[str, Any], calls: List[Dict[str, Any]]) -> Dict[str, Any]:
    """``result`` with the mark. A run that money stopped keeps its own sentence: its Mission is paused with it."""
    from modules.agents.factory.run_calls import RunRestarts
    from modules.coordination.credit_pause import ran_out_of_credit
    from services.budgets.errors import stopped_by_limit

    made = RunRestarts(1)
    for call in calls:
        if call.get("success") is not False:  # a call that failed changed nothing; one with no answer may have
            made.note_call(call["action"], {})
    marked = {**result, PART_WAY: made.acted}
    if not made.acted or stopped_by_limit(result) or ran_out_of_credit(result):
        return marked
    return {**marked, "error": made.failure_text(str(result.get("error") or "no reason was given"))}


__all__ = ["says_if_it_acted"]
