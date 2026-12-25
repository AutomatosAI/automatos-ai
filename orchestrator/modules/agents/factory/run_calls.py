"""What an agent run's tool calls mean for the run: whether each worked, and whether the run may start again.

``AgentFactory`` starts a run again when a model call fails. The new start sends the original request with an empty
history, so it knows nothing of the tools the first one ran: a run that had sent an email or filed a ticket before
the model failed would do it a second time. ``RunRestarts`` lets a run start again only while every tool it called
is known to only read or to write the work's own notes, or was refused before it ran, and never after an error that a
second try cannot change (a refused key, a removed model).

``own_tool_result`` is the platform's own tools' answer as the tool loop reads it: a result that says it failed is a
failed call, so the run's record never lists it as done. Unless the call only reads or was refused before it ran, the
failure may have come after some of its work (a command that exits with an error, a request that times out).

The tools and the services are imported where they are used: both load the agents module themselves.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Optional

DISPATCHER = "platform_execute"
MEMORY = "memory"
READ_LEVEL = "read"
# The tools outside the action registry that only read. Any other tool the registry does not mark as a read counts
# as one that may have changed something: an app's action is never taken for a read on the strength of its name.
READ_TOOLS = frozenset({
    "search_knowledge", "semantic_search", "search_codebase", "search_multimodal", "search_tables", "search_images",
    "search_formulas", "query_database", "smart_query_database", "read_file", "list_directory", "memory_view",
})
# Registered as writes, but only of a Mission's own notes and its questions to Auto, which a second run may write again.
# A Mission step is told to query the shared field before it starts.
OWN_NOTES = frozenset({"platform_field_query", "platform_field_inject", "platform_ask_orchestrator"})
# What a failed result says when the call was stopped before its tool ran.
NEVER_RAN = ("requires_confirmation", "requires_approval", "permission_denied", "rate_limited")
# Answers a provider gives again however often it is asked: the key, the credit, the permission, the model.
REFUSED_STATUSES = frozenset({401, 402, 403, 404})
CAUSES_READ = 5
CALLS_NAMED = 10

STOPPED_PART_WAY = ("The run stopped part-way and was not started again, because that could repeat what it had "
                    "already done ({calls}): {failure}")
FAILED_AFTER = "Task execution failed after {tried} attempt{s}: {failure}"


def _says_it_failed(answer: Mapping[str, Any]) -> bool:
    return answer.get("success") is False or answer.get("successful") is False


def _refused_before_it_ran(answer: Mapping[str, Any]) -> bool:
    """Whether a failed result is a refusal: one of ``NEVER_RAN``, or a reason for the owner that is not a failure
    inside the tool."""
    from modules.tools.execution.owner_reasons import DATA_FAILED, OWNER_REASON, PLATFORM_FAILED

    reason = answer.get(OWNER_REASON)
    return any(answer.get(key) for key in NEVER_RAN) or bool(reason and reason not in (DATA_FAILED, PLATFORM_FAILED))


def call_outcome(name: str, args: Any, answer: Mapping[str, Any], worked: bool) -> Dict[str, Any]:
    """Whether a call worked, for the tool loop. A failed one is marked ``OUTCOME_UNKNOWN`` unless it surely changed
    nothing, because the call only reads or was refused before it ran."""
    from services.budgets.stopped_work import OUTCOME_UNKNOWN

    if worked or only_reads(_action_of(name, args)) or _refused_before_it_ran(answer):
        return {"success": worked}
    return {"success": False, OUTCOME_UNKNOWN: True}


def own_tool_result(name: str, args: Any, raw: Any) -> Dict[str, Any]:
    """A platform tool's result for the tool loop: failed when it says so (``call_outcome``)."""
    answer = raw if isinstance(raw, dict) else {}
    return {**call_outcome(name, args, answer, not _says_it_failed(answer)), "llm_context": json.dumps(raw),
            "raw_result": raw}


def _action_of(name: str, args: Any) -> str:
    """The action a call runs: the dispatchers' inner action, the memory tool's command, else the tool's name."""
    from modules.tools.execution.composio_action import action_that_ran

    given = args if isinstance(args, Mapping) else {}
    if name == DISPATCHER:
        return str(given.get("action") or name).strip()
    if name == MEMORY:
        return f"{MEMORY}_{given.get('command') or 'call'}"
    return action_that_ran(name, args) or name


def only_reads(action: str) -> bool:
    """Whether ``action`` is known to change nothing: on ``READ_TOOLS``, or registered at the read level."""
    if action in READ_TOOLS:
        return True
    from modules.tools.discovery.action_registry import get_action_registry

    definition = get_action_registry().get(action)
    return definition is not None and definition.permission_level == READ_LEVEL


def may_change_something(action: str) -> bool:
    """Whether doing ``action`` twice could repeat a change: neither a known read nor one of the work's own notes."""
    return action not in OWN_NOTES and not only_reads(action)


def _status_of(error: BaseException) -> Optional[int]:
    """The HTTP status a provider refused with: the error's own, or the one its message gives."""
    from core.llm.credit import provider_status

    own = getattr(error, "status_code", None)
    if isinstance(own, int):
        return own
    said = provider_status(error)
    return int(said) if said else None


def refused_for_good(error: Optional[BaseException]) -> bool:
    """Whether ``error``, or what caused it, is an answer a second try would get again."""
    from core.llm.clients.openai_compatible_client import ProviderModelUnavailableError

    for _ in range(CAUSES_READ):
        if error is None:
            return False
        if isinstance(error, ProviderModelUnavailableError) or _status_of(error) in REFUSED_STATUSES:
            return True
        error = error.__cause__
    return False


class RunRestarts:
    """One agent run's failed attempts, and whether it may start again from its beginning."""

    def __init__(self, attempts: int) -> None:
        self.allowed = max(1, attempts)
        self.tried = 0
        self._changes: List[str] = []
        self._refused = False

    def note_call(self, name: str, args: Any) -> None:
        """A tool call about to run. Noted before it does: one that raises or times out may have done its work."""
        action = _action_of(name, args)
        if may_change_something(action):
            self._changes.append(action)

    def note_answer(self, name: str, args: Any, raw: Any) -> None:
        """What a noted call answered. One that was refused before its tool ran changed nothing, so it no longer counts;
        another call of the same action still does."""
        action, answer = _action_of(name, args), raw if isinstance(raw, dict) else {}
        if action in self._changes and _says_it_failed(answer) and _refused_before_it_ran(answer):
            self._changes.remove(action)

    def failed(self, error: Optional[BaseException] = None) -> None:
        """An attempt gave no answer: ``error`` is what stopped it, None when the answer came back empty."""
        self.tried += 1
        self._refused = refused_for_good(error)

    @property
    def acted(self) -> bool:
        """Whether a tool the run called may have changed something, so running the work again could repeat it."""
        return bool(self._changes)

    def may_start_again(self) -> bool:
        return self.tried < self.allowed and not self.acted and not self._refused

    def failure_text(self, failure: str) -> str:
        """What the person reads when the run is given up: what it had done, or how often it was tried."""
        if self.acted:
            calls = ", ".join(list(dict.fromkeys(self._changes))[:CALLS_NAMED])
            return STOPPED_PART_WAY.format(calls=calls, failure=failure)
        return FAILED_AFTER.format(tried=self.tried, s="" if self.tried == 1 else "s", failure=failure)


__all__ = ["RunRestarts", "call_outcome", "may_change_something", "only_reads", "own_tool_result", "refused_for_good"]
