"""PRD-320 US-109 and US-203: the workflow tools. None of them saves a version, starts a run or answers a card (rule 1).

A draft is written for the person whose turn it is, who has to be allowed to change a workflow here. The server says who that is
(``driver_aware_actions``). A file that is refused goes back to the model with the line and the reason, and the person sees none
of it."""
from __future__ import annotations

import asyncio
import re
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.workflow_definitions import WorkflowDefinition
from modules.policy.roles import workspace_has_permission
from modules.tools.discovery.handlers_module_pages import role_of_user
from modules.tools.execution.workflow_card import CARD_KEY, DRAFT, START
from services.workflow_engine import drafts, store, views, webhook_deliveries
from services.workflow_engine.checks import checks_here, checks_to_read
from services.workflow_engine.compare import compare
from services.workflow_engine.format import BadWorkflow, WrongType, parse
from services.workflow_engine.format.kinds import fit
from services.workflow_engine.guide import guide
from services.workflow_engine.origin import KeptElsewhere

Params = Dict[str, Any]
Answer = Dict[str, Any]
# Where the frontend draws them (frontend/lib/workflow-links.ts).
WORKFLOWS_LINK = "/assignments?tab=workflows"
HOW = ("A person saves a workflow, starts it and approves its steps, on the Workflows tab of Assignments or right under your "
       "reply. No tool does any of these. platform_draft_workflow writes one for them to save.")
MOST_RUNS, MOST_DRAFTS = 50, 10
# A chat turn keeps about 2,000 tokens of one answer.
MOST_CHARACTERS = 7_500
MOST_NOTE = 500
EDITS = '"edits": [{"old": "count: 1", "new": "count: 2"}]'
_FENCE = re.compile(r"^```\w*\n|\n```\s*$")


class Refused(ValueError):
    """Said to the model, which says it to the person or tries again."""


async def list_workflows(db: Session, workspace_id: UUID, params: Params) -> Answer:
    runs = views.runs(db, workspace_id, definition_id=None, is_open=True, limit=MOST_RUNS, offset=0)
    return {
        "success": True, "link": WORKFLOWS_LINK, "how": HOW,
        "workflows": [{"title": one["title"], "name": one["name"], "id": one["id"], "version": one["version"], "open_runs": one["open_runs"],
                       "link": f"{WORKFLOWS_LINK}&workflow={one['id']}"} for one in views.workflows(db, workspace_id, archived=False)],
        "open_runs": [{"title": run["title"], "about": run["about"], "state": run["state"], "link": f"{WORKFLOWS_LINK}&run={run['id']}",
                       "waits": [{name: wait[name] for name in ("title", "why", "since")} for wait in run["waits"]]} for run in runs],
        "open_drafts": [{"draft_id": str(one.id), "title": one.title, "note": one.note} for one in drafts.drafts(db, workspace_id)[:MOST_DRAFTS]],
    }


async def read_workflow(db: Session, workspace_id: UUID, params: Params) -> Answer:
    return await _said(_read, db, workspace_id, params)


async def draft_workflow(db: Session, workspace_id: UUID, params: Params) -> Answer:
    return await _said(_write, db, workspace_id, params)


async def try_workflow(db: Session, workspace_id: UUID, params: Params) -> Answer:
    return await _said(_follow, db, workspace_id, params)


async def offer_workflow_start(db: Session, workspace_id: UUID, params: Params) -> Answer:
    return await _said(_offer, db, workspace_id, params)


async def list_workflow_deliveries(db: Session, workspace_id: UUID, params: Params) -> Answer:
    return await _said(_deliveries, db, workspace_id, params)


def _who_may_manage(db: Session, workspace_id: UUID, params: Params) -> int:
    person = params.get("_driving_user_id")
    role = role_of_user(db, workspace_id, person, params.get("_driving_super_admin") is True)
    if person is None or role is None or not workspace_has_permission(role, "workspace:manage"):
        raise Refused("Only an owner or admin can inspect webhook deliveries. Ask a workspace admin.")
    return int(person)


async def _deliveries(db: Session, workspace_id: UUID, params: Params) -> Answer:
    _who_may_manage(db, workspace_id, params)
    workflow = _which(db, workspace_id, params.get("workflow_id"))
    limit = max(1, min(int(params.get("limit") or 20), webhook_deliveries.MAX_LIST_LIMIT))
    outcome = str(params["outcome"]).strip() if params.get("outcome") else None
    rows = webhook_deliveries.list_deliveries(db, workspace_id, workflow.id, limit=limit, outcome=outcome)
    return {"workflow_id": str(workflow.id), "title": workflow.title, "deliveries": rows}


async def _said(work: Callable[[Session, UUID, Params], Awaitable[Answer]], db: Session, workspace_id: UUID, params: Params) -> Answer:
    try:
        return {"success": True, **await work(db, workspace_id, params)}
    except (Refused, BadWorkflow, WrongType, LookupError, drafts.DraftClosed, drafts.NothingNew, store.NameTaken, store.OutOfDate, KeptElsewhere) as problem:
        return {"success": False, "error": str(problem)}


# --- which one ----------------------------------------------------------------------------------------------------------------

def _which(db: Session, workspace_id: UUID, said: Any) -> WorkflowDefinition:
    wanted = str(said or "").strip().lower()
    every = store.definitions(db, workspace_id)
    found = [one for one in every if wanted in (str(one.id), one.name, one.title.strip().lower())]
    if len(found) == 1:
        return found[0]
    here = ", ".join(f"{one.title} ({one.name})" for one in every) or "none yet"
    what = "Say which workflow, by its id or its name, in workflow_id" if not wanted else (
        f"{'More than one workflow is' if found else 'No workflow is'} called {said!r}")
    raise Refused(f"{what}. The workflows here: {here}.")


def _text_of(db: Session, workspace_id: UUID, params: Params) -> Tuple[str, Params]:
    """The file that is meant, and what a draft made from it has to know."""
    if params.get("draft_id"):
        try:
            found = drafts.draft(db, workspace_id, UUID(str(params["draft_id"])))
        except ValueError as problem:
            raise Refused("That is not the id of a draft.") from problem
        if (closed := drafts.why_closed(found)) is not None:
            raise Refused(f"{closed} Start from the workflow itself.")
        return found.source, {"replaces": found.id}
    workflow = _which(db, workspace_id, params.get("workflow_id"))
    saved = store.version(db, workflow)
    return saved.source, {"definition_id": workflow.id, "based_on": saved.version}


# --- each tool --------------------------------------------------------------------------------------------------------------------

async def _read(db: Session, workspace_id: UUID, params: Params) -> Answer:
    wants_guide = params.get("part") == "guide" or not any(params.get(name) for name in ("part", "workflow_id", "draft_id"))
    text = guide(db, workspace_id) if wants_guide else _text_of(db, workspace_id, params)[0]
    start = max(0, int(params.get("offset") or 0))
    piece = text[start:start + MOST_CHARACTERS]
    more = start + len(piece) < len(text)
    return {"text": piece, **({"go_on_at_offset": start + len(piece)} if more else {})}


async def _write(db: Session, workspace_id: UUID, params: Params) -> Answer:
    person = _who_may_change(db, workspace_id, params)
    if params.get("file"):
        text, about = _FENCE.sub("", str(params["file"])), {}
        if params.get("workflow_id") or params.get("draft_id"):
            raise Refused(f"Give file for a new workflow only. To change one, leave file out and give edits, so that the rest of it stays: {EDITS}")
    else:
        text, about = _text_of(db, workspace_id, params)
        text = _edited(text, params.get("edits"))
    note = str(params.get("note") or "").strip()[:MOST_NOTE] or None
    made = drafts.make(db, workspace_id, text, made_for=person, by_auto=True, note=note, **about)
    draft_id, is_new, both = str(made.id), made.definition_id is None, views.before_and_after(db, made)
    # The comparison can take a moment, so other turns go on meanwhile. The commit is first: a lock that is held here would hold
    # up the next draft on this same event loop, and then nothing could go on to let go of it.
    checks = checks_to_read(db, workspace_id, at_once=True)
    db.commit()
    shown = await asyncio.to_thread(compare, *both, checks)
    return {
        "draft_id": draft_id, "warnings": shown["warnings"],
        "changes": "It is a new workflow" if is_new else [_in_a_line(one) for one in shown["changes"]] or "Only comments or the layout of the file",
        "note": ("Nothing is saved yet. The card under your reply shows this, and the person saves it there. " + (
            "Say each warning plainly." if shown["warnings"] else "Say in a few words what will be different.")),
        "frontend_data": {CARD_KEY: {"kind": DRAFT, "id": draft_id}},
    }


def _who_may_change(db: Session, workspace_id: UUID, params: Params) -> int:
    person = params.get("_driving_user_id")
    role = role_of_user(db, workspace_id, person, params.get("_driving_super_admin") is True)
    if person is None or role is None or not all(workspace_has_permission(role, f"playbooks:{what}") for what in ("create", "update")):
        raise Refused("Only for a person who may change workflows here. Ask an editor or an admin.")
    return int(person)


def _edited(text: str, edits: Any) -> str:
    if not isinstance(edits, list) or not edits:
        raise Refused(f"Give edits, or file for a new workflow. Edits look like this: {EDITS}")
    for number, one in enumerate(edits, 1):
        old, new = (one.get("old"), one.get("new")) if isinstance(one, Mapping) else (None, None)
        if not isinstance(old, str) or not old or not isinstance(new, str):
            raise Refused(f"Edit {number} needs old and new, both text, like this: {EDITS}")
        if (times := text.count(old)) != 1:
            raise Refused(f"Edit {number}: its old text is in the file {times} times, and it has to be there once. Nothing was changed.")
        text = text.replace(old, new)
    return text


def _in_a_line(change: Mapping[str, Any]) -> str:
    was, now = "; ".join(change["was"]), "; ".join(change["now"])
    said = {"new": f"New step “{change['title']}”: {now}", "gone": f"Removed “{change['title']}”: {was}"}
    return said.get(change["what"]) or f"{change['title']}: was {was or 'nothing'}, now {now or 'nothing'}"


async def _follow(db: Session, workspace_id: UUID, params: Params) -> Answer:
    body = store.body_in(_text_of(db, workspace_id, params)[0])
    values = params.get("values") or {}
    if not isinstance(values, Mapping):
        raise Refused("values is a list of names and values, such as {\"review.risk\": \"high\"}.")
    way = await asyncio.to_thread(views.path, body, checks_to_read(db, workspace_id, at_once=True), values)
    titles: Dict[str, str] = {step["id"]: step["title"] for step in body["steps"]}
    asked = {one["path"] for one in way["questions"]}
    unknown: List[str] = [name for name in values if name not in asked]
    return {
        "runs": [titles[one] for one in way["ran"]], "skipped": [title for one, title in titles.items() if one not in way["ran"]],
        "the_way_depends_on": [{"path": one["path"], "taken": one["taken"], "could_be": [each["value"] for each in one["values"]]}
                               for one in way["questions"]],
        **({"no_rule_on_this_way_looks_at": unknown} if unknown else {}),
    }


async def _offer(db: Session, workspace_id: UUID, params: Params) -> Answer:
    workflow = _which(db, workspace_id, params.get("workflow_id"))
    if (version := store.may_run(db, workflow)) is None:
        raise Refused(f"{workflow.title} cannot run yet. It changes something outside, or takes the place of a version that does. Its page says who has to look at it first.")
    wanted = parse(version.source, checks_here(db, workspace_id)).body["facts"]
    given = params.get("facts") or {}
    if not isinstance(given, Mapping) or (unknown := [name for name in given if name not in wanted]):
        raise Refused(f"The facts of {workflow.title} are {', '.join(wanted) or 'none'}. It has no {', '.join(unknown)}."
                      if isinstance(given, Mapping) else "facts is a list of names and values.")
    facts = {name: fit(value, wanted[name], name) for name, value in given.items()}
    missing: Optional[List[str]] = [name for name in wanted if name not in facts] or None
    return {
        "note": "The form is under your reply. Nothing has started: the person starts it there.", "still_to_fill_in": missing,
        "frontend_data": {CARD_KEY: {"kind": START, "id": str(workflow.id), "facts": facts}},
    }


WORKFLOW_HANDLERS = {
    "platform_list_workflows": list_workflows, "platform_read_workflow": read_workflow, "platform_draft_workflow": draft_workflow,
    "platform_try_workflow": try_workflow, "platform_offer_workflow_start": offer_workflow_start,
    "platform_list_workflow_deliveries": list_workflow_deliveries,
}
