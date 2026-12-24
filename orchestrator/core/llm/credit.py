"""F197 (night 6): running out of model credit is said once, in plain words, and
a scheduled report that failed on it runs again when credit is back.

From 05:42Z the provider refused calls for credit (F196). The raw 402 went onto
the owner's surfaces, carrying the account's internal user id: the board
(tickets 1160, 1162-1165: "Task execution failed after 2 attempts: Error code:
402 - {'error': ..."), Reports, the bell (17 notices in 14 minutes) and Auto's
sentences. The failed Monday Stock Report never said so in plain words, and
never ran again when credit returned.

Now:
- A run that fails on credit says so in one sentence; the raw text stays in the
  log.
- The bell gets one notice per workspace per outage.
- A scheduled run that failed on credit is marked. The next successful model
  call for its workspace runs it again, once.

The outage is tracked in this process. The marks are in the database, so a
restart loses no run.

With F196, a small call (a digest, 1,024 tokens) fits under leftover credit
that an agent run (8,000) does not. So an outage records the most a refused call
reserved, and only a success that reserved as much ends it. Otherwise the bell
would ring again after every digest, and a marked report would run again too
early, fail, and lose its mark. With nothing recorded, after a restart, the bar
is an agent run's budget. A rerun that fails on credit again is marked again.

2 Oct (night 6 final, the persona's #1): "during the outage nothing told me, and
nothing said when it was back." So the end of an outage is said too: once, on
the bell, with how many stopped reports are running again (``credit_restored``).
The chat's own failure says it in plain words as well (consumers/chatbot/turn_errors).
"""
from __future__ import annotations

import asyncio
import logging
import re
import threading
from typing import Any, Dict, List, Optional, Set

from core.llm.provider_reasons import from_model_provider, rate_limit_run_failure, run_failure, sdk_status
from core.llm.provider_reasons import runtime_provider as runtime_provider  # the agent factory's, with the words

logger = logging.getLogger(__name__)

OUT_OF_CREDIT = "out_of_credit"
# A scheduled run, or the rerun of one (which is marked again if credit is still short).
SCHEDULED_TRIGGERS = frozenset({"cron_scheduler", "credit_back"})
MARK_KEY = "out_of_credit"          # recipe_executions.execution_metadata

# F244 (night 7): read as "the AI provider's account" (whose?), Auto told the owner a café
# had gone over its credit limit and to call the café. The sentence says whose credit it is.
_WHOSE = ("Your AI credit ran out: the AI provider account that pays for the agents' model calls has no credit "
          "left, so this stopped before it finished. It is not a customer's or a supplier's credit. ")
OUT_OF_CREDIT_TEXT = _WHOSE + "Top up the AI provider account, then run it again."
OUT_OF_CREDIT_SCHEDULED_TEXT = _WHOSE + "It runs again by itself once the credit is topped up."
OUTAGE_TITLE = "Out of AI credit"
OUTAGE_NOTICE = ("Your AI credit ran out: the AI provider account that pays for the agents' model calls has no "
                 "credit left, so tasks and playbooks stop until it is topped up. This is the only notice until "
                 "credit is back. Scheduled reports that stopped run again by themselves then.")
CREDIT_BACK_EVENT = "credit_restored"
CREDIT_BACK_TITLE = "AI credit is back"
CREDIT_BACK_NOTICE = "The AI provider's account has credit again: Auto, tasks and playbooks work again."
CREDIT_BACK_ONE_RERUN = " One scheduled report that stopped is running again."
CREDIT_BACK_RERUNS = " {count} scheduled reports that stopped are running again."

# The providers' own refusals (OpenRouter's 402 bodies, Anthropic's and OpenAI's
# quota errors) and our own sentence above. Nothing a business report might say
# ("two orders bounced for insufficient funds") counts.
_CREDIT = re.compile(r"Error code: 402\b|\b402 Payment Required\b|requires more credits|exceed your available "
                     r"credits|credit balance is too low|exceeded your current quota|insufficient_quota"
                     r"|The AI provider's account ran out of credit|Your AI credit ran out", re.I)
_PROVIDER_STATUS = re.compile(r"Error code: (\d{3}) - \{")
_ACCOUNT_ID = re.compile(r"\buser_[A-Za-z0-9]{8,}\b")
# The bell events a credit failure reaches: a failed task or playbook, and the
# report filed for the failed task.
CREDIT_EVENTS = frozenset({"task_failed", "playbook_failed", "playbook_step_failed", "mission_failed",
                           "report_submitted"})

_lock = threading.Lock()
# workspace -> {"needs": the most a refused call reserved, "noticed": the bell has rung}
_outage: Dict[str, Dict[str, Any]] = {}
_seen_since_start: Set[str] = set()
# Workspaces whose outage just ended: the bell says so once (F197, 2 Oct).
_back_to_tell: Set[str] = set()
_running: Set["asyncio.Task[None]"] = set()


def is_out_of_credit(error: Any) -> bool:
    return bool(_CREDIT.search(str(error or "")))


def provider_status(error: Any) -> Optional[str]:
    """The HTTP status a provider refused ``error``'s request with, as its SDK's
    message gives it ("Error code: 401 - {…}"), or None when it names none."""
    refused = _PROVIDER_STATUS.search(str(error or ""))
    return refused.group(1) if refused else None


def plain_failure(error: Any, *, scheduled: bool = False, provider: Any = None) -> str:
    """What the owner reads for a run that failed on ``error``. A credit failure
    is one sentence. Another provider refusal gives its reason, what to do and its
    status, not its payload. Anything else keeps its words, without an account id."""
    text = str(error or "")
    if is_out_of_credit(text):
        return OUT_OF_CREDIT_SCHEDULED_TEXT if scheduled else OUT_OF_CREDIT_TEXT
    status = sdk_status(error) or provider_status(text)
    provider = provider or getattr(error, "llm_provider", None)
    if status:
        return run_failure(int(status), provider=provider, text=text, known=from_model_provider(error))
    limited = rate_limit_run_failure(error)
    if limited:
        return limited
    return _ACCOUNT_ID.sub("user_…", text)


def _default_need() -> int:
    """An agent run's budget: the bar when no refusal was recorded (the table's
    value, read without the database)."""
    from core.llm.output_budget import AGENT_RUN, DEFAULT_BUDGETS

    return DEFAULT_BUDGETS[AGENT_RUN]


def note_refused(workspace_id: Any, reserved: Optional[int]) -> None:
    """A call for ``workspace_id`` reserving ``reserved`` tokens was refused for credit."""
    if not workspace_id:
        return
    with _lock:
        state = _outage.setdefault(str(workspace_id), {"needs": 0, "noticed": False})
        state["needs"] = max(state["needs"], int(reserved or 0))


def first_notice_of_outage(workspace_id: Any) -> bool:
    """True for the first credit failure a workspace's bell hears about."""
    with _lock:
        state = _outage.setdefault(str(workspace_id), {"needs": 0, "noticed": False})
        if state["noticed"]:
            return False
        state["noticed"] = True
        return True


def _credit_is_back(workspace_id: str, reserved: Optional[int]) -> bool:
    """True when this success, reserving ``reserved``, ends the outage: it
    reserved as much as the refused calls did, or as an agent run does when
    none was recorded. With no outage, it is also true for the workspace's first
    such success since the process started (marks from before a restart are
    looked for then)."""
    reserved = int(reserved or 0)
    with _lock:
        state = _outage.get(workspace_id)
        if state is not None:
            # Never above an agent run's budget: an agent whose own setting
            # reserves 65,535 must not keep the outage open for everyone. Its
            # rerun, if still short, is marked again.
            bar = min(state["needs"], _default_need()) if state["needs"] else _default_need()
            if reserved < bar:
                return False
            _outage.pop(workspace_id)
            _seen_since_start.add(workspace_id)
            _back_to_tell.add(workspace_id)     # an outage someone met ends: it is said
            return True
        if workspace_id in _seen_since_start or reserved < _default_need():
            return False
        _seen_since_start.add(workspace_id)
        return True


def mark_for_rerun(execution: Any) -> bool:
    """Mark a scheduled run that failed on credit; True when it was marked."""
    if getattr(execution, "triggered_by", None) not in SCHEDULED_TRIGGERS:
        return False
    execution.execution_metadata = {**(execution.execution_metadata or {}), MARK_KEY: True}
    return True


def _stage_reruns(workspace_id: str) -> List[Any]:
    """The marked runs of a workspace, each copied into a new execution (sync:
    call it off the loop). The marks are cleared, so each runs again once."""
    from sqlalchemy.orm.attributes import flag_modified

    from core.database.database import SessionLocal
    from core.models import RecipeExecution, WorkflowTemplate
    from services.watch_rerun import create_rerun_execution

    staged: List[Any] = []
    db = SessionLocal()
    try:
        # Claimed under a row lock: another process ending the same outage
        # skips these rows, and finds them unmarked once this commits.
        marked = (db.query(RecipeExecution)
                  .filter(RecipeExecution.workspace_id == workspace_id,
                          RecipeExecution.status == "failed",
                          RecipeExecution.execution_metadata[MARK_KEY].astext == "true")
                  .with_for_update(skip_locked=True)
                  .all())
        for original in marked:
            recipe = db.query(WorkflowTemplate).filter(WorkflowTemplate.id == original.recipe_id).first()
            if recipe is None:
                continue
            rerun = create_rerun_execution(db, recipe, original, triggered_by="credit_back")
            original.execution_metadata = {**(original.execution_metadata or {}), MARK_KEY: False,
                                           "rerun_on_credit": rerun.execution_id}
            flag_modified(original, "execution_metadata")
            staged.append(rerun)
        db.commit()
        for rerun in staged:
            db.refresh(rerun)
            db.expunge(rerun)
        return staged
    except Exception:
        db.rollback()
        logger.warning("[F197] could not stage the reruns for %s", workspace_id, exc_info=True)
        return []
    finally:
        db.close()


async def _rerun_marked(workspace_id: str) -> None:
    from services.watch_rerun import launch_execution

    reruns = await asyncio.to_thread(_stage_reruns, workspace_id)
    for rerun in reruns:
        logger.info(f"[F197] credit is back: {rerun.retry_of} runs again as {rerun.execution_id}")
        try:
            launch_execution(rerun)
        except Exception:
            logger.warning("[F197] could not launch rerun %s", rerun.execution_id, exc_info=True)
    await _tell_credit_back(workspace_id, len(reruns))


def credit_back_notice(reruns: int) -> str:
    """The bell's words when credit is back, with the reports running again."""
    if reruns == 1:
        return CREDIT_BACK_NOTICE + CREDIT_BACK_ONE_RERUN
    return CREDIT_BACK_NOTICE + (CREDIT_BACK_RERUNS.format(count=reruns) if reruns else "")


def _take_back_to_tell(workspace_id: str) -> bool:
    with _lock:
        if workspace_id not in _back_to_tell:
            return False
        _back_to_tell.discard(workspace_id)
        return True


async def _tell_credit_back(workspace_id: str, reruns: int) -> None:
    """The bell said credit ran out; it says when it is back, once per outage."""
    if not _take_back_to_tell(workspace_id):
        return
    from core.database.database import SessionLocal
    from core.services.notification_dispatcher import NotificationDispatcher

    db = SessionLocal()
    try:
        await NotificationDispatcher(db, workspace_id).dispatch(
            event_type=CREDIT_BACK_EVENT, title=CREDIT_BACK_TITLE, message=credit_back_notice(reruns),
        )
        db.commit()  # the dispatcher never commits: closing alone would roll the bell row back
    except Exception:
        logger.exception("[F197] could not say that credit is back for %s", workspace_id)
        db.rollback()
    finally:
        db.close()


def note_model_success(workspace_id: Any, reserved: Optional[int] = None) -> None:
    """A model call for ``workspace_id`` reserving ``reserved`` tokens just
    succeeded. When that ends an outage (or is the first big enough since start),
    the workspace's marked runs go again. Only dictionary work happens here; the
    database work runs off the loop. With no loop running nothing is consumed,
    so the next call on a loop still sees it."""
    if not workspace_id:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    key = str(workspace_id)
    if not _credit_is_back(key, reserved):
        return
    task = loop.create_task(_rerun_marked(key))
    _running.add(task)
    task.add_done_callback(_running.discard)


def reset() -> None:
    """Tests: forget every outage and every workspace seen."""
    with _lock:
        _outage.clear()
        _seen_since_start.clear()
        _back_to_tell.clear()
