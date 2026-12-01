"""A request that cannot fit is never sent, and tools left out are said out loud (PRD-285 §5.5, B10, D-5).

The context guard (``core.context_guard.ContextGuard.check_and_compact``) used to drop the tools when
they alone were more than 60% of the model's window, said so only in a log line, and never checked
whether the whole request fitted before it was sent. On a call to your own model server whose window
is under ``FIT_CHECKED_BELOW`` (:func:`checks_the_fit`) it now measures, after compaction, against the
fit limit:

    limit = context window - the call's output budget - the margin

(``fit_settings.room_to_read``: the same room ``model_size.fitted_threshold`` compacts to). Then:

- the messages and the tools within the limit: nothing changes;
- over it with the tools, within it without them: the tools do not fit and are left out;
- over it even without the tools: the request cannot fit, and :class:`RequestDoesNotFit` stops it
  before the call, with :func:`cannot_fit_sentence`.

The guard keeps the outcome as a :class:`FitRecord` on ``ContextGuard.last_fit`` for the call it just
sized. A chat turn whose tools were left out carries :func:`tools_left_out_notice` under its reply;
a run is stopped with :func:`run_stopped_sentence` (D-5: a run without its tools gives an answer that
looks finished and is wrong). Any other call (another provider at any window, or your own server at
``FIT_CHECKED_BELOW`` or more) is guarded as before, and no record is made.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from core.llm.fit_settings import room_to_read

# The 128K the prompt builder's budgets are sized for (``modules.context.window_fit.base_budget``):
# a window this size or larger is guarded exactly as before.
FIT_CHECKED_BELOW = 128_000

TOOLS_LEFT_OUT_NOTICE = (
    "This reply was written without its tools: their definitions take {tools:,} tokens, and {model} "
    "reads {window:,}, too few for them and this conversation."
)
RUN_STOPPED_SENTENCE = (
    "This run was stopped before it started: its tools take {tools:,} tokens, and {model} reads {window:,}, "
    "too few for them and the task. A run without its tools would only look finished. "
    "Give the agent a model that reads more."
)
CANNOT_FIT_SENTENCE = (
    "{model} reads {window:,} tokens, and this request needs {needed:,} with room for its answer, so it was "
    "not sent. Shorten the request or use a model that reads more."
)


@dataclass(frozen=True)
class FitRecord:
    """How one call's request measured against its model's window (a window under ``FIT_CHECKED_BELOW``).

    ``limit`` is the window less the call's output budget and the margin. ``message_tokens`` are the
    messages after compaction; ``tool_tokens`` the tool definitions offered (0 when none were).
    ``tools_left_out``: the tools did not fit beside the messages and are not sent.
    """

    model: str
    context_window: int
    limit: int
    message_tokens: int
    tool_tokens: int
    tools_left_out: bool

    @property
    def fits_without_tools(self) -> bool:
        """Do the messages alone fit the limit?"""
        return self.message_tokens <= self.limit

    @property
    def needed(self) -> int:
        """What the request takes with room for its answer and the margin, without its tools."""
        return self.message_tokens + (self.context_window - self.limit)


class RequestDoesNotFit(ValueError):
    """The request is larger than its model reads even without its tools; it was not sent.

    The message is the person's sentence (:func:`cannot_fit_sentence`); ``record`` holds the numbers.
    """

    def __init__(self, record: FitRecord) -> None:
        super().__init__(cannot_fit_sentence(record))
        self.record = record


def checks_the_fit(context_window: int, route: Any) -> bool:
    """Is this call held to the size rules of PRD-285 §5.5: the lowered compaction threshold, the
    prompt's set-asides, the measure before the call, the tools left out and said, the run stopped and
    the request not sent?

    Only a call on your own model server (``route``: a ``core.llm.model_size.CallRoute``) whose window
    is under ``FIT_CHECKED_BELOW``. Every other provider at any window, and your own server at
    ``FIT_CHECKED_BELOW`` or more, is sized exactly as before. The one gate every reader asks."""
    from core.llm.model_size import is_own_server

    return (is_own_server(getattr(route, "provider", None)) and isinstance(context_window, int)
            and not isinstance(context_window, bool) and 0 < context_window < FIT_CHECKED_BELOW)


def fit_limit(context_window: int, output_budget: Optional[int]) -> int:
    """The most a request may take: the window less the output budget (0 when unknown) and the margin."""
    budget = output_budget if isinstance(output_budget, int) and not isinstance(output_budget, bool) else 0
    return room_to_read(context_window, max(0, budget))


def measure(model: str, context_window: int, output_budget: Optional[int], message_tokens: int,
            tool_tokens: int) -> FitRecord:
    """The record for a request of ``message_tokens`` with ``tool_tokens`` of tool definitions."""
    limit = fit_limit(context_window, output_budget)
    left_out = tool_tokens > 0 and message_tokens <= limit < message_tokens + tool_tokens
    return FitRecord(model=model or "This model", context_window=context_window, limit=limit,
                     message_tokens=message_tokens, tool_tokens=tool_tokens, tools_left_out=left_out)


def tools_left_out_notice(record: FitRecord) -> str:
    """The line under a chat reply whose tools were left out: both numbers and the model."""
    return TOOLS_LEFT_OUT_NOTICE.format(tools=record.tool_tokens, model=record.model, window=record.context_window)


def run_stopped_sentence(record: FitRecord) -> str:
    """Why a run whose tools were left out was stopped (D-5): both numbers and the model."""
    return RUN_STOPPED_SENTENCE.format(tools=record.tool_tokens, model=record.model, window=record.context_window)


def cannot_fit_sentence(record: FitRecord) -> str:
    """Why a request that does not fit even without its tools was not sent."""
    return CANNOT_FIT_SENTENCE.format(model=record.model, window=record.context_window, needed=record.needed)


__all__ = [
    "CANNOT_FIT_SENTENCE", "FIT_CHECKED_BELOW", "FitRecord", "RUN_STOPPED_SENTENCE", "RequestDoesNotFit",
    "TOOLS_LEFT_OUT_NOTICE", "cannot_fit_sentence", "checks_the_fit", "fit_limit", "measure",
    "run_stopped_sentence", "tools_left_out_notice",
]
