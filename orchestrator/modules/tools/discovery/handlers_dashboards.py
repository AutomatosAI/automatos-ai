"""Dashboard handlers for PlatformActionExecutor (PRD-300 §5.9, US-113; the draft, §5.13, US-206; the change tool;
the tile in the chat).

**A server key, and an agent on the workspace's own work** (the owner's decision of 15 Dec 2026, §5.9): the executor
says so in ``MAKER_PARAM`` (``dashboard_standing``), and the call is made as that key or agent
(``services.dashboards.makers``), never as a person. Their draft is a check and their change a save
(``dashboard_maker_tools``), because they have no screen to hand a draft to. The tools for the rest of what the routes
do (a title or audience, the history, going back, a refresh, a delete) live in ``handlers_dashboard_manage``.

All eight call the dashboards service (``services.dashboards``), which runs the same checks as the dashboard routes:
who may open, make and change a dashboard, the page check, the feeds' checks, the workspace's limits and approval.
The handlers add none of those rules and remove none. Who the call is made for comes from ``_driving_user_id`` (and
``_driving_super_admin``), which the executor sets from the server's context and never from anything the model
wrote (``role_of_user``, as the module-page tools); all eight are driver-aware. A read made for nobody reads as a
viewer with no person; the others are a manager's, so a call made for nobody is refused by the service.

While ``DASHBOARDS_ENABLED`` is off, every call is refused with a sentence before anything is read. A refusal is
``{"success": False, "error": sentence}``, never raised. The database work of a read or a save runs in one
synchronous function through ``run_in_threadpool``; a trial runs each piece of its work off the event loop and
commits it (``api.dashboards_common.committing_work``), so nothing is held open while the app answers.

**The read reaches the model whole** (12 Dec 2026): a chat turn keeps 2,000 tokens of one tool's answer, so the read
answers the dashboards with an index of the guide, and each part of the guide (``part``: page, rules, components,
charts, example) is its own answer; a list or a document too long for one answer is paged by ``offset``
(``dashboard_reads``).

**The change waiting on the screen** (12 Dec 2026): in a turn whose page sent the change waiting unsaved on a
dashboard, the read of that dashboard answers the waiting document, checked as a draft is and marked unsaved
(``dashboard_held_read``).

**No value from a connected app reaches the model (D7).** The trial tool answers the outline of the raw answer and
of the shaped data (``outline_of``: keys, types and lengths), core's own sentence when it failed, and nothing else
of what came back. An outline shows only keys core knows from outside the answer: of the raw answer, the names the
action's stored output schema declares (none when it names nothing, and the answer says so); of the shaped data,
the keys its shape writes (a telemetry feed's: core's own keys of its data, never a label's value). The sources tool
lives in ``handlers_dashboard_sources``.

**The draft** (``platform_draft_dashboard`` ``{document, title, described_as?, dashboard_id?}``) runs a draft's
checks (``services.dashboards.draft.check_draft``, with the title and the sentence checked as a new dashboard's are),
stores nothing and runs no feed. It answers ``frontend_data: {"dashboard_draft": {title, described_as, document,
dashboard_id}}`` (with ``base_version`` for a draft of an existing dashboard, as the compose and change tools'
drafts have too: the version the model read, else the one shown now; saving the draft names it, so a version saved
since is never overwritten), which the chat turn's ``tool-data`` frame carries
(``modules/tools/formatting/dashboard_draft.py``) and the model never reads back: the screen asks ``POST /api/dashboards/draft`` for the figures and draws it, and the
person saves it or asks for a change. The model reads one sentence that says so.

**The change tool** (``platform_change_dashboard`` ``{dashboard_id, tile, kind?, width?, label?, colour_each_bar?,
remove?, move_to?}``, 13 Dec 2026) makes a small change to a tile on the server, on the draft handed over earlier in
the turn, the change waiting on the screen or the saved version, and hands the result over as the draft is handed
over (``dashboard_change``): a small model never writes the whole document to change one word.

**The tile in the chat** (``platform_show_dashboard_tile`` ``{label, feed, kind?, target?, currency?, described_as?}``,
the owner's decision of 13 Dec 2026) lays one tile out on the server from the feed and the flat values, runs the
draft's checks, tries the feed once as the trial tool does, and hands the one-tile document over as the reply's card
(``dashboard_tile``); a feed that did not read is refused with core's sentence. The model reads what the tile is and
the outline of its shaped data, never the document or a figure.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Mapping, Optional
from uuid import UUID

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.actions_dashboards import dashboards_on
from modules.tools.discovery import dashboard_maker_tools as makers_tools
from modules.tools.discovery.dashboard_change import changed_draft
from modules.tools.discovery.dashboard_compose import (
    build_composed_draft,
    multi_series_from_trial,
    rebuild_composed_multi_series,
    telemetry_series_tiles,
    trial_feed_for_tile,
)
from modules.tools.discovery.dashboard_standing import MAKER_PARAM, caller_of_maker
from modules.tools.discovery.dashboard_tile import (
    SHOWN_STATUSES,
    built_tile,
    handed_over,
    rebuild_multi_series_tile,
)
from modules.tools.discovery.dashboard_held_read import held_of, held_or_saved
from modules.tools.discovery.dashboard_reads import (
    DOCUMENT_IS_DATA, UNKNOWN_PART, dashboard_answer, list_answer, part_answer,
)
from modules.tools.discovery.fitted_answers import BAD_OFFSET, fits, offset_of
from modules.tools.discovery.handlers_module_pages import role_of_user
from modules.policy.roles import WorkspaceRole
from services.dashboards.access import as_uuid
from services.dashboards.draft import check_draft, draft_base_version
from services.dashboards.makers import maker_of
from services.dashboards.reading import list_dashboards, read_dashboard
from services.dashboards.records import NewDashboard, checked_described_as, checked_title, make_dashboard
from services.dashboards.shapes.outline import OUTLINE_MAX_DEPTH, outline_of, to_depth
from services.dashboards.telemetry.shaped import feed_data_keys, source_kind_of
from services.dashboards.trial import try_feed
from services.dashboards.versions import save_dashboard_version
from services.module_host.module_pages import PageCaller, PageProblem

logger = logging.getLogger(__name__)

SWITCHED_OFF = "Dashboards are switched off on this install, so nothing was read, run or saved."
NOT_READ = "The dashboards could not be read just now. Try again in a moment."
NOT_SAVED = "The dashboard could not be saved just now, so nothing was changed. Try again in a moment."
NOT_TRIED = "The feed could not be tried just now. Try again in a moment."
# The role a read is made with when the call is made for nobody (no person drives it).
NOBODY_READS_AS = WorkspaceRole.VIEWER.value
OUTLINES_ONLY = ("These are outlines of what came back and of the shaped data: names, types and lengths, never a "
                 "value. The person sees the figures on the dashboard.")
KEYS_HIDDEN = ("answer_outline shows no key, because the app does not say what this action's fields are called: do not "
               "guess a field's name. Choose an action whose output lists its fields.")
OUTLINE_CUT = ("answer_outline is cut where it goes deeper, to fit in one answer: the sources list gives the paths of "
               "this action's fields.")
NOT_RUN_HERE = ("Core's reads are not run from a chat: answer_outline is the outline the read declares, and the read "
                "runs as the viewer when the dashboard is opened.")
MADE_SHOWN = "The dashboard is made and shown now."
MADE_WAITING = ("The dashboard is made, and its first version waits for another workspace owner or admin to approve "
                "it. Until then only owners and admins see it listed.")
SAVED_SHOWN = "The new version of the dashboard is saved and shown now."
SAVED_WAITING = ("The new version of the dashboard is saved and waits for another workspace owner or admin to "
                 "approve it. Until then everyone sees the dashboard as it was.")
STATUS_OK = "ok"
DRAFT_KEY = "dashboard_draft"
HANDED_OVER = ("The draft is on the person's screen now, drawn with its feeds' figures. Nothing is saved: the person "
               "saves it there, or tells you what to change and you hand over a new draft.")
NOT_DRAFTED = "The draft could not be checked just now, so nothing was handed over. Try again in a moment."
NOT_CHANGED = "The change could not be made just now, so nothing was handed over. Try again in a moment."
NOT_SHOWN = "The tile could not be shown just now. Try again in a moment."


def refusal(sentence: str) -> Dict[str, Any]:
    """A refusal as the executor's callers read it."""
    return {"success": False, "error": sentence}


def switched_off() -> Optional[Dict[str, Any]]:
    """The refusal while dashboards are switched off on this install, else None. Read at each call."""
    return None if dashboards_on() else refusal(SWITCHED_OFF)


def driving_caller(db: Session, workspace_id: UUID, params: Mapping[str, Any]) -> PageCaller:
    """The caller the server says the call is made for: the server key or the agent that makes it
    (``dashboard_standing``), else the driving person's id and their real role (None for nobody, which no manager's
    act accepts). When a server-verified calling agent id rides on ``_agent_id`` (``record_tool_agent``),
    returns ``AgentPageCaller`` so per-agent telemetry datasource grants are enforced (PRD-311 D1)."""
    if makers_tools.by_a_maker(params):
        return caller_of_maker(db, workspace_id, params[MAKER_PARAM])
    user_id = params.get("_driving_user_id")
    role = role_of_user(db, workspace_id, user_id, params.get("_driving_super_admin") is True)
    raw_agent_id = params.get("_agent_id")
    if isinstance(raw_agent_id, int) and not isinstance(raw_agent_id, bool) and raw_agent_id > 0:
        from services.dashboards.telemetry.agent_datasources import AgentPageCaller

        return AgentPageCaller(workspace_id=workspace_id, user_id=user_id, role=role, agent_id=raw_agent_id)
    return PageCaller(workspace_id=workspace_id, user_id=user_id, role=role)


def reading_caller(db: Session, workspace_id: UUID, params: Mapping[str, Any]) -> PageCaller:
    """The caller a read is made as: the key, agent or person the call is made by, or a viewer with no person when
    nobody makes it."""
    if makers_tools.by_a_maker(params):
        return driving_caller(db, workspace_id, params)
    if params.get("_driving_user_id") is None and params.get("_driving_super_admin") is not True:
        return PageCaller(workspace_id=workspace_id, user_id=None, role=NOBODY_READS_AS)
    return driving_caller(db, workspace_id, params)


def id_of(params: Mapping[str, Any]) -> Optional[Any]:
    """The dashboard id the call names, or None when it names none."""
    value = params.get("dashboard_id")
    if isinstance(value, str):
        return value.strip() or None
    return value


def _part_of(params: Mapping[str, Any]) -> Optional[str]:
    """The part of the guide the call asks for, or None when it asks for none."""
    value = params.get("part")
    if isinstance(value, str):
        return value.strip().lower() or None
    return None if value is None else str(value)


def _read(db: Session, workspace_id: UUID, params: Mapping[str, Any]) -> Dict[str, Any]:
    """The read, synchronously (``dashboard_reads``): a part of the guide, read from no database; else the list, or
    one dashboard with its document as data (the change waiting unsaved on the screen, when the turn carries one for
    it); each answer fitted to what the chat keeps, from ``offset``."""
    offset = offset_of(params)
    if offset is None:
        return refusal(BAD_OFFSET)
    part = _part_of(params)
    if part is not None:
        return part_answer(part, offset) or refusal(UNKNOWN_PART)
    caller = reading_caller(db, workspace_id, params)
    dashboard_id = id_of(params)
    if dashboard_id is None:
        return list_answer(list_dashboards(db, caller)["dashboards"], offset)
    if makers_tools.by_a_maker(params):
        return makers_tools.read_one(db, caller, dashboard_id, offset)
    read = read_dashboard(db, caller, dashboard_id)  # the saved read first: the dashboard is the caller's to open
    held = held_of(params, dashboard_id)
    return dashboard_answer(read, offset) if held is None else held_or_saved(db, caller, read, held, offset)


async def answered_off_loop(work: Callable[..., Dict[str, Any]], failed: str,
                            *args: Any) -> Dict[str, Any]:
    """``work(*args)`` off the event loop; a ``PageProblem`` is its sentence, anything else is logged and is
    ``failed``."""
    try:
        return await run_in_threadpool(work, *args)
    except PageProblem as problem:
        return refusal(problem.message)
    except Exception:
        logger.exception("[dashboards] Auto's dashboard tool failed")
        return refusal(failed)


async def read_dashboard_tool(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_read_dashboard: the dashboards the person may open, or one of them, with the guide's index; or one
    part of the guide."""
    return switched_off() or await answered_off_loop(_read, NOT_READ, db, workspace_id, params)


def note_of(params: Mapping[str, Any]) -> Optional[str]:
    note = params.get("note")
    return note if isinstance(note, str) else None


def base_version_of(params: Mapping[str, Any]) -> Optional[str]:
    """The shown version the change was made from (``base_version``), or None when it is left out or empty."""
    base = params.get("base_version")
    return base.strip() or None if isinstance(base, str) else None


def _stored(db: Session, caller: PageCaller, params: Mapping[str, Any]) -> Dict[str, Any]:
    """Make the dashboard (no id; marked as made by Auto when a person asked for it, else its key or agent is its
    maker) or save a version of it, through the service."""
    dashboard_id = id_of(params)
    if dashboard_id is None:
        new = NewDashboard(title=params.get("title"), document=params.get("document"),
                           described_as=params.get("described_as"), audience=params.get("audience"),
                           note=note_of(params), made_by_auto=maker_of(caller) is None)
        return make_dashboard(db, caller, new)
    return save_dashboard_version(db, caller, dashboard_id, params.get("document"), note_of(params),
                                  base_version_of(params))


def _saved_sentence(made: bool, waits: bool) -> str:
    """One plain sentence on what the save did: made or saved, shown now or waiting for another manager."""
    if made:
        return MADE_WAITING if waits else MADE_SHOWN
    return SAVED_WAITING if waits else SAVED_SHOWN


def kept(db: Session, work: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    """``work()`` committed once, or rolled back and raised again when the service refuses or fails."""
    try:
        answer = work()
        db.commit()
    except Exception:
        db.rollback()
        raise
    return answer


def _save(db: Session, workspace_id: UUID, params: Mapping[str, Any]) -> Dict[str, Any]:
    """The save, synchronously, committed once (``kept``)."""
    answer = kept(db, lambda: _stored(db, driving_caller(db, workspace_id, params), params))
    waits = answer.get("waiting") is not None
    return {"success": True, "dashboard": answer["dashboard"], "waiting": waits,
            "message": _saved_sentence(id_of(params) is None, waits)}


async def save_dashboard_tool(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_save_dashboard: make a dashboard or save a version, for the person the call is made for."""
    return switched_off() or await answered_off_loop(_save, NOT_SAVED, db, workspace_id, params)


def outlined(answer: Mapping[str, Any], shape: Any, source_kind: Optional[str] = None,
             about: str = OUTLINES_ONLY) -> Dict[str, Any]:
    """A trial's answer as Auto may read it: its status, core's sentence, what was said of the shape's fields
    (``note``, when anything was), how long it took (a key's or an agent's answer does not say) and the two outlines,
    with ``about`` to say what they are.
    The shaped data itself is left out, and nothing else of the answer is passed on. The shaped data's outline
    shows only the keys its ``shape`` writes (``shaped_keys``), or, for a telemetry feed (``source_kind``
    ``datasource``), core's own keys of its data (``feed_data_keys``): never a label's value or a metric's name."""
    data = answer.get("data")
    said = [about]
    if answer.get("status") == STATUS_OK and data is None:
        said.append(NOT_RUN_HERE)
    if answer.get("keys_hidden"):
        said.append(KEYS_HIDDEN)
    data_outline = outline_of(data, feed_data_keys(source_kind, shape)) if data is not None else None
    return {"success": True, "status": answer.get("status"), "error": answer.get("error"),
            **({"note": answer["note"]} if answer.get("note") else {}),
            "answer_outline": answer.get("outline"), "data_outline": data_outline,
            **({"took_ms": answer["took_ms"]} if "took_ms" in answer else {}), "about_outlines": " ".join(said)}


def fitted_trial(told: Dict[str, Any]) -> Dict[str, Any]:
    """A trial's answer as it reaches the model whole: the raw answer's outline cut to as many levels as fit what a
    chat turn keeps of one answer, with a sentence that says so; as it was when it fits."""
    if fits(told):
        return told
    cut = told
    for levels in range(OUTLINE_MAX_DEPTH * 2, 0, -1):     # a list is two levels: the list and its first item
        cut = {**told, "answer_outline": to_depth(told["answer_outline"], levels),
               "about_outlines": f"{told['about_outlines']} {OUTLINE_CUT}"}
        if fits(cut):
            break
    return cut


async def try_dashboard_feed_tool(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_try_dashboard_feed: one feed run once for a manager, with no request context, answered as
    outlines only (module docstring)."""
    off = switched_off()
    if off is not None:
        return off
    from api.dashboards_common import committing_work

    work = committing_work(db)
    try:
        caller = await work(driving_caller, workspace_id, params)
        answer = await try_feed(caller, params.get("feed"), db_work=work, ctx=None)
    except PageProblem as problem:
        return refusal(problem.message)
    except Exception:
        logger.exception("[dashboards] Auto's trial of a feed failed")
        return refusal(NOT_TRIED)
    feed = params.get("feed")
    shape = feed.get("shape") if isinstance(feed, Mapping) else None
    if not makers_tools.by_a_maker(params):
        return fitted_trial(outlined(answer, shape, source_kind_of(feed)))
    told = outlined(answer, shape, source_kind_of(feed), makers_tools.OUTLINES)
    return fitted_trial(makers_tools.tried(told, answer, feed))


def based(db: Session, caller: PageCaller, draft: Mapping[str, Any], params: Mapping[str, Any]) -> Dict[str, Any]:
    """``draft`` as it is handed over: for a dashboard that exists, with ``base_version``, the version the change was
    made from (the one the model read, else the one shown now), which saving the draft names (PRD-300 §5.13)."""
    dashboard_id = draft.get("dashboard_id")
    if dashboard_id is None:
        return dict(draft)
    base = base_version_of(params) or draft_base_version(db, caller, as_uuid(dashboard_id))
    return {**draft, "base_version": base}


def _drafted(db: Session, workspace_id: UUID, params: Mapping[str, Any]) -> Dict[str, Any]:
    """The draft's checks, synchronously, writing nothing (as the read, it neither commits nor rolls back); the
    draft handed over on the frontend data."""
    caller = driving_caller(db, workspace_id, params)
    title = checked_title(params.get("title"))
    described_as = checked_described_as(params.get("described_as"))
    dashboard_id = id_of(params)
    checked = check_draft(db, caller, params.get("document"), dashboard_id)
    draft = {"title": title, "described_as": described_as, "document": checked.document,
             "dashboard_id": str(as_uuid(dashboard_id)) if dashboard_id is not None else None}
    return {"success": True, "message": HANDED_OVER, "frontend_data": {DRAFT_KEY: based(db, caller, draft, params)}}


async def draft_dashboard_tool(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_draft_dashboard: check a draft for the person the call is made for and hand it to their screen; for a
    server key or an agent, check it and try its feeds (``dashboard_maker_tools.checked``)."""
    off = switched_off()
    if off is None and makers_tools.by_a_maker(params):
        return await _checked_for_a_maker(db, workspace_id, params)
    return off or await answered_off_loop(_drafted, NOT_DRAFTED, db, workspace_id, params)


async def _checked_for_a_maker(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """A key's or an agent's draft, checked with its feeds tried; a refusal is its sentence."""
    from api.dashboards_common import committing_work

    work = committing_work(db)
    try:
        caller = await work(driving_caller, workspace_id, params)
        return await makers_tools.checked(caller, params, id_of(params), work)
    except PageProblem as problem:
        return refusal(problem.message)
    except Exception:
        logger.exception("[dashboards] a key's or an agent's draft could not be checked")
        return refusal(NOT_DRAFTED)


def _changed(db: Session, workspace_id: UUID, params: Mapping[str, Any]) -> Dict[str, Any]:
    """The change, synchronously: a draft for the person the call is made for, writing nothing; for a server key or
    an agent, a new version saved."""
    caller = driving_caller(db, workspace_id, params)
    if makers_tools.by_a_maker(params):
        return kept(db, lambda: makers_tools.changed(db, caller, params))
    answer = changed_draft(db, caller, params)
    return {**answer, "frontend_data": {DRAFT_KEY: based(db, caller, answer["frontend_data"][DRAFT_KEY], params)}}


async def change_dashboard_tool(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_change_dashboard: make a small change to a dashboard's tile and hand the result to the person's
    screen as a draft, or save it for a server key or an agent."""
    return switched_off() or await answered_off_loop(_changed, NOT_CHANGED, db, workspace_id, params)


async def show_dashboard_tile_tool(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_show_dashboard_tile: one tile laid out, checked and its feed tried once for a manager, then handed
    over as the reply's card (``dashboard_tile``). Each piece of database work runs off the event loop and is
    committed, so the trial's audit row is kept before the app is called, as the trial tool does."""
    off = switched_off()
    if off is not None:
        return off
    from api.dashboards_common import committing_work

    work = committing_work(db)
    try:
        caller = await work(driving_caller, workspace_id, params)
        built = await work(built_tile, caller, params)
        trial = await try_feed(caller, dict(built.feed), db_work=work, ctx=None)
        raw_series = _multi_series_from_trial(built, trial)
        if raw_series is not None:
            built = await work(rebuild_multi_series_tile, caller, built, raw_series)
    except PageProblem as problem:
        return refusal(problem.message)
    except Exception:
        logger.exception("[dashboards] Auto's dashboard tile failed")
        return refusal(NOT_SHOWN)
    return handed_over(built, trial)


def _multi_series_from_trial(built: Any, trial: Mapping[str, Any]) -> Optional[list]:
    """Return raw series list when a telemetry series trial succeeded with >1 series; else None."""
    if trial.get("status") not in SHOWN_STATUSES:
        return None
    if built.source_kind != "datasource" or built.shape.get("kind") != "series":
        return None
    data = trial.get("data")
    series = data.get("series") if isinstance(data, Mapping) else None
    return series if isinstance(series, list) and len(series) > 1 else None


async def _compose_for_maker(
    caller: PageCaller,
    built: Any,
    dashboard_id: Any,
    work: Any,
) -> Dict[str, Any]:
    """Run ``draft_states`` once for a server key / unattended agent, wire neutral multi-series, and return."""
    from services.dashboards.draft import draft_states
    from services.dashboards.figureless import FEEDS_KEY, feeds_said

    checked_draft, states = await draft_states(caller, built.document, dashboard_id, db_work=work, ctx=None)
    series_by_key = {
        tile.asked.key: raw
        for tile in telemetry_series_tiles(built)
        if (raw := multi_series_from_trial(states.get(tile.asked.key) or {})) is not None
    }
    if series_by_key:
        built = await work(rebuild_composed_multi_series, caller, built, series_by_key)
    final_doc = built.document if series_by_key else checked_draft.document
    said = feeds_said(states, final_doc)
    feeds = {
        key: {name: entry[name] for name in makers_tools.CHECKED_FEED_KEYS if entry.get(name) is not None}
        for key, entry in said.items()
    }
    return {
        "success": True,
        "message": makers_tools.CHECKED,
        FEEDS_KEY: feeds,
        "document": final_doc,
        "tile_count": len(built.composed.tiles),
    }


async def _expand_human_multi_series(caller: PageCaller, built: Any, work: Any) -> Any:
    """Trial telemetry series tiles on human turns to auto-wire multi-series charts; stop early on 429 quota."""
    series_by_key: Dict[str, list] = {}
    for tile in telemetry_series_tiles(built):
        try:
            trial = await try_feed(caller, trial_feed_for_tile(tile), db_work=work, ctx=None)
        except PageProblem as problem:
            if problem.status == 429:
                break
            continue
        raw_series = multi_series_from_trial(trial)
        if raw_series is not None:
            series_by_key[tile.asked.key] = raw_series
    if not series_by_key:
        return built
    return await work(rebuild_composed_multi_series, caller, built, series_by_key)


async def compose_dashboard_tool(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_compose_dashboard: synthesize a multi-tile A2UI dashboard on the server, auto-wire multi-series
    telemetry charts (respecting D7 neutral labels when allow_agent_read=False or on maker turns), and hand over
    as a draft (or single-pass figureless check + document on maker turns)."""
    off = switched_off()
    if off is not None:
        return off
    if not isinstance(params, Mapping):
        from services.dashboards.compose_dashboard import BAD_TILES

        return refusal(BAD_TILES)
    from api.dashboards_common import committing_work

    work = committing_work(db)
    try:
        dashboard_id = id_of(params)
        caller = await work(driving_caller, workspace_id, params)
        built = await work(build_composed_draft, caller, params, dashboard_id)
        if makers_tools.by_a_maker(params):
            return await _compose_for_maker(caller, built, dashboard_id, work)
        built = await _expand_human_multi_series(caller, built, work)
        draft = await work(based, caller, {
            "title": built.composed.title,
            "described_as": built.composed.described_as,
            "document": built.document,
            "dashboard_id": built.dashboard_id,
        }, params)
    except PageProblem as problem:
        return refusal(problem.message)
    except Exception:
        logger.exception("[dashboards] Auto's compose dashboard tool failed")
        return refusal(NOT_DRAFTED)
    return {
        "success": True,
        "message": HANDED_OVER,
        "tile_count": len(built.composed.tiles),
        "frontend_data": {DRAFT_KEY: draft},
    }


__all__ = [
    "DOCUMENT_IS_DATA", "HANDED_OVER", "KEYS_HIDDEN", "NOT_CHANGED", "NOT_DRAFTED", "NOT_RUN_HERE", "NOT_SHOWN",
    "OUTLINES_ONLY", "SWITCHED_OFF", "answered_off_loop", "change_dashboard_tool", "compose_dashboard_tool",
    "base_version_of", "draft_dashboard_tool", "driving_caller", "id_of", "kept", "note_of", "outlined",
    "read_dashboard_tool",
    "reading_caller", "refusal", "save_dashboard_tool", "show_dashboard_tile_tool", "switched_off",
    "try_dashboard_feed_tool",
]
