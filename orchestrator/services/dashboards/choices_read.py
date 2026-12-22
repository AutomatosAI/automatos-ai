"""PRD-300 §5.9 (22 Dec 2026): a parameter's choices read from the app, for whoever makes a dashboard.

``read_choices`` runs a source's listing action (``feeds.choices``) once, in the caller's workspace, and keeps only
its things' ids and names. It is admitted as a trial is (``trial.admit_trial``): a manager only, the workspace's
trials of the hour, the read rule, the connection and the deny list, and the "feed tried" audit row naming the app
and the action, never what it answered. So a listing counts as one trial, and nothing is stored.

It never raises: a refusal or a failed call is ``{"param", "error"}`` with the sentence, and the listing answers on
without the choices.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from services.dashboards import feed_run
from services.dashboards.feed_run import DbWork, call_action, tool_call_of
from services.dashboards.feeds.choices import CHOICES_KEY, ChoiceSource, choices_in, listing_definition
from services.dashboards.trial import admit_trial
from services.module_host.module_pages import PageCaller, PageProblem

logger = logging.getLogger(__name__)

PARAM_KEY, ERROR_KEY = "param", "error"
NOT_READ = "The choices for {param} could not be read just now: give its value, or try again in a moment."
REFUSED = "The choices for {param} could not be read: {why}"


def _refused(source: ChoiceSource, why: str) -> Dict[str, Any]:
    """The failed read of ``source``'s choices, its sentence naming the parameter first: a refusal of the listing
    speaks of a feed the caller never wrote."""
    return {PARAM_KEY: source.param, ERROR_KEY: REFUSED.format(param=source.param, why=why)}


async def read_choices(caller: PageCaller, source: ChoiceSource, *, db_work: DbWork,
                       executor: Optional[Any] = None) -> Dict[str, Any]:
    """``{"param", "choices"}`` for ``source`` in the caller's workspace, or ``{"param", "error"}`` (module
    docstring). ``db_work`` runs a piece of database work off the event loop and commits it."""
    try:
        feed = await db_work(admit_trial, caller, listing_definition(source))
        call = await db_work(tool_call_of, caller.workspace_id, feed)
        if call.problem is not None:
            return _refused(source, call.problem.message)
        called = await call_action(source.app, source.action, feed.source["params"], caller.workspace_id, call.label,
                                   executor or feed_run.default_executor(), f"the choices of {source.param}")
    except PageProblem as problem:
        return _refused(source, problem.message)
    except Exception:  # a failed listing never fails the sources answer; the detail goes to the log
        logger.exception("[dashboards] the choices of %s in workspace %s could not be read", source.param,
                         caller.workspace_id)
        return {PARAM_KEY: source.param, ERROR_KEY: NOT_READ.format(param=source.param)}
    if called.failed is not None:
        return _refused(source, called.failed)
    return {PARAM_KEY: source.param, CHOICES_KEY: choices_in(called.answer, source)}


__all__ = ["ERROR_KEY", "NOT_READ", "PARAM_KEY", "REFUSED", "read_choices"]
