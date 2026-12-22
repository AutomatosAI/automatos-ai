"""#2102: a step no agent fits fails at once, unless the scores it was matched on were incomplete.

An agent's capability card counts towards its score, and reading it needs an embedding call that can time out or
be refused. Without it an agent that fits can score too low. That passes, so the step waits for the next ticks,
for ``SCORES_WAIT`` at most, before "no agent" is taken as the answer."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional, Sequence

from modules.coordination.match_signals import SemanticSignals

SCORES_WAIT = timedelta(minutes=5)
WAITING_SINCE_KEY = "no_match_since"  # on the step's input_context, only while it waits
WAITING_FOR_SCORES = "waiting_for_match_scores"


def _context(task: Any) -> Dict[str, Any]:
    return task.input_context if isinstance(task.input_context, dict) else {}


def waits_for_scores(task: Any, agents: Sequence[Any], signals: Optional[SemanticSignals]) -> bool:
    """Whether a step no agent matched is left for a later tick: the agents have capability cards, none could be
    compared, and it has not waited ``SCORES_WAIT`` yet. Notes on the step when the wait began (no commit)."""
    compared = signals is not None and bool(signals.similarity_by_agent)
    if compared or not any(getattr(agent, "semantic_embedding", None) for agent in agents):
        return False
    now = datetime.now(timezone.utc)
    since = _context(task).get(WAITING_SINCE_KEY)
    if since is None:
        task.input_context = {**_context(task), WAITING_SINCE_KEY: now.isoformat()}
        return True
    return now - datetime.fromisoformat(since) < SCORES_WAIT


def stop_waiting(task: Any) -> None:
    """The step was matched, or failed: a later attempt waits its own time."""
    if WAITING_SINCE_KEY in _context(task):
        task.input_context = {k: v for k, v in _context(task).items() if k != WAITING_SINCE_KEY}
