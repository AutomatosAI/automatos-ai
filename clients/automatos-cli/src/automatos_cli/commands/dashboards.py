"""``automatos dashboards`` commands: build, read, change and delete dashboards with a server key (PRD-300 §5.9).

Reading needs the key's ``dashboards:read`` scope; trying a feed, checking, saving and changing need
``dashboards:write``. A save is shown at once, or waits for a person where the install asks for approval; a delete
always waits for a person. No command answers a dashboard's figures: ``get`` says how each feed is doing.
"""
from __future__ import annotations

import copy
import json
import sys
from typing import Any, Dict, List, Mapping, Optional, Tuple

import click

from automatos_cli.commands.options import common_options
from automatos_cli.context import AppContext
from automatos_cli.errors import ActionError, CliError
from automatos_cli.output import OutputMode, emit_data, emit_json
from automatos_cli.params import load_json_object
from automatos_cli.waiting import (
    DEFAULT_WAIT_INTERVAL, DEFAULT_WAIT_TIMEOUT, FEED_ACTION_TIMEOUT, execute_action_with_wait,
    run_and_emit as _run_and_emit,
)
from automatos_cli.wording import in_commands, reworded

READ, HISTORY = "platform_read_dashboard", "platform_read_dashboard_history"
AUDIENCES = click.Choice(["managers", "workspace"], case_sensitive=False)
GUIDE_PARTS = click.Choice(["page", "rules", "components", "charts", "example"], case_sensitive=False)
FEEDS_EXTENSION = "app_automatos_feeds"
DOCUMENT_HELP = "The dashboard document as JSON, @file.json, or '-' for stdin."
BASE_VERSION_HELP = ("The shown_version 'dashboards get' gave, the version your change was made from: refused when "
                     "someone saved a newer one since.")
Rows = Tuple[Tuple[str, ...], List[Tuple[Any, ...]]]


def run_and_emit(ctx: AppContext, action: str, params: Mapping[str, Any], **options: Any) -> None:
    """Run the action and print its answer, its sentences naming this command line's commands."""
    try:
        _run_and_emit(ctx, action, params, reword=reworded, **options)
    except CliError as refused:
        refused.args = (in_commands(str(refused)),)
        raise


def _drop_none(raw: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in raw.items() if v is not None}


def _items(data: Any, key: str) -> List[Mapping[str, Any]]:
    found = data.get(key) if isinstance(data, Mapping) else None
    return [item for item in found if isinstance(item, Mapping)] if isinstance(found, list) else []


def _more(data: Any) -> None:
    """Say on stderr when the answer is one page of more."""
    page = data.get("page") if isinstance(data, Mapping) else None
    following = page.get("next_offset") if isinstance(page, Mapping) else None
    if following is not None:
        sys.stderr.write(f"There is more: run it again with --offset {following}.\n")


def _dashboard_rows(data: Any) -> Rows:
    _more(data)
    rows = [(d.get("id", ""), d.get("title", ""), d.get("audience", "")) for d in _items(data, "dashboards")]
    return ("ID", "TITLE", "AUDIENCE"), rows


def _version_rows(data: Any) -> Rows:
    _more(data)
    rows = [(v.get("version", ""), v.get("status", ""), v.get("created_at", ""), v.get("note", ""))
            for v in _items(data, "versions")]
    return ("VERSION", "STATUS", "SAVED_AT", "NOTE"), rows


def document_from(pages: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """The whole document of a dashboard from its answer's pages: ``document_data``, or its ``document_pieces`` put
    together. Raises when the server left a piece out, since a document saved without it would lose a tile."""
    if pages and isinstance(pages[0].get("document_data"), Mapping):
        return dict(pages[0]["document_data"])
    pieces = [piece for page in pages for piece in _items(page, "document_pieces")]
    if any("too_long" in piece for piece in pieces) or not pieces or not isinstance(pieces[0].get("frame"), Mapping):
        raise ActionError("This dashboard's document could not be read whole, so it was not written out. "
                          "Change its tiles with 'automatos dashboards change'.")
    document = copy.deepcopy(dict(pieces[0]["frame"]))
    surface = document.get("createSurface")
    if not isinstance(surface, dict):
        return document
    feeds = {piece["feed"]: piece["definition"] for piece in pieces if "feed" in piece}
    surface["components"] = [piece["component"] for piece in pieces if "component" in piece]
    if feeds:
        surface.setdefault("metadata", {}).setdefault("extensions", {})[FEEDS_EXTENSION] = feeds
    return document


def _whole_document(ctx: AppContext, action: str, params: Mapping[str, Any]) -> Dict[str, Any]:
    """The document ``action`` reads, every page of it."""
    pages: List[Mapping[str, Any]] = []
    offset: Optional[int] = None
    while True:
        data = execute_action_with_wait(ctx, action, _drop_none({**params, "offset": offset})).data
        if not isinstance(data, Mapping):
            raise ActionError("The server answered something that is not a dashboard.")
        pages.append(data)
        page = data.get("page")
        following = page.get("next_offset") if isinstance(page, Mapping) else None
        if not isinstance(following, int) or following <= (offset or 0):
            return document_from(pages)
        offset = following


@click.group("dashboards", help="Build, read, change and delete workspace dashboards.")
def dashboards_group() -> None:
    pass


@dashboards_group.command("list", help="List the workspace's dashboards.")
@common_options
@click.option("--offset", type=int, default=None, help="Where to start, when an answer says there is more.")
@click.pass_obj
def dashboards_list(ctx: AppContext, offset: Optional[int]) -> None:
    run_and_emit(ctx, READ, _drop_none({"offset": offset}), table_renderer=_dashboard_rows)


@dashboards_group.command("get", help="Read one dashboard and how its feeds are doing, or its whole document.")
@common_options
@click.argument("dashboard_id")
@click.option("--offset", type=int, default=None, help="Where to start, when an answer says there is more.")
@click.option("--document", "document_only", is_flag=True,
              help="Print only the whole document, ready to edit and pass to 'dashboards save'.")
@click.pass_obj
def dashboards_get(ctx: AppContext, dashboard_id: str, offset: Optional[int], document_only: bool) -> None:
    if document_only:
        emit_json(_whole_document(ctx, READ, {"dashboard_id": dashboard_id}))
        return
    run_and_emit(ctx, READ, _drop_none({"dashboard_id": dashboard_id, "offset": offset}))


def _guide_line(line: Any) -> str:
    """One line of the guide: a sentence in this command line's words, or an example as JSON to copy."""
    return reworded(line) if isinstance(line, str) else json.dumps(line, indent=2, ensure_ascii=False)


@dashboards_group.command("guide", help="Read one part of the guide to making a dashboard.")
@common_options
@click.argument("part", type=GUIDE_PARTS)
@click.option("--offset", type=int, default=None, help="Where to start, when an answer says there is more.")
@click.pass_obj
def dashboards_guide(ctx: AppContext, part: str, offset: Optional[int]) -> None:
    res = execute_action_with_wait(ctx, READ, _drop_none({"part": part, "offset": offset}))
    lines = res.data.get("lines") if isinstance(res.data, Mapping) else None
    if ctx.output_mode == OutputMode.TABLE and isinstance(lines, list):
        _more(res.data)
        click.echo("\n".join(_guide_line(line) for line in lines))
        return
    emit_data(reworded(res.data), ctx.output_mode, raw_payload=res.raw_rpc)


@dashboards_group.command("sources", help="List what a dashboard's feeds can read.")
@common_options
@click.option("--app", default=None, help="A connected app's name: its read actions, what each takes and the fields it answers.")
@click.option("--search", default=None, help="With --app: words that narrow its actions, or one action's name.")
@click.option("--datasource", default=None, help="A telemetry datasource's id.")
@click.option("--offset", type=int, default=None, help="Where to start, when an answer says there is more.")
@click.pass_obj
def dashboards_sources(
    ctx: AppContext, app: Optional[str], search: Optional[str], datasource: Optional[str], offset: Optional[int],
) -> None:
    params = _drop_none({"app": app, "search": search, "datasource": datasource, "offset": offset})
    run_and_emit(ctx, "platform_list_dashboard_sources", params)


@dashboards_group.command("try-feed", help="Run one feed once and see the outline of its data. Stores nothing.")
@common_options
@click.option("--feed", required=True, help="The feed definition as JSON, @file.json, or '-' for stdin.")
@click.pass_obj
def dashboards_try_feed(ctx: AppContext, feed: str) -> None:
    run_and_emit(ctx, "platform_try_dashboard_feed", {"feed": load_json_object(feed, sys.stdin, "--feed")},
                 default_timeout=FEED_ACTION_TIMEOUT)


@dashboards_group.command("check", help="Check a whole document and try each of its feeds. Saves nothing.")
@common_options
@click.option("--title", required=True, help="The dashboard's title.")
@click.option("--document", required=True, help=DOCUMENT_HELP)
@click.option("--dashboard-id", default=None, help="The dashboard the document changes, when it exists.")
@click.pass_obj
def dashboards_check(ctx: AppContext, title: str, document: str, dashboard_id: Optional[str]) -> None:
    params = _drop_none({"title": title, "document": load_json_object(document, sys.stdin, "--document"),
                         "dashboard_id": dashboard_id})
    run_and_emit(ctx, "platform_draft_dashboard", params, default_timeout=FEED_ACTION_TIMEOUT)


@dashboards_group.command("create", help="Make a dashboard from a document.")
@common_options
@click.option("--title", required=True, help="The dashboard's title, 1 to 120 characters.")
@click.option("--document", required=True, help=DOCUMENT_HELP)
@click.option("--described-as", default=None, help="One sentence of what was asked for.")
@click.option("--audience", type=AUDIENCES, default=None, help="Who may open it (managers when left out).")
@click.option("--note", default=None, help="One short sentence kept in the history.")
@click.pass_obj
def dashboards_create(
    ctx: AppContext, title: str, document: str, described_as: Optional[str], audience: Optional[str],
    note: Optional[str],
) -> None:
    params = _drop_none({"title": title, "document": load_json_object(document, sys.stdin, "--document"),
                         "described_as": described_as, "audience": audience, "note": note})
    run_and_emit(ctx, "platform_save_dashboard", params)


@dashboards_group.command("save", help="Save a new version of a dashboard from its whole document.")
@common_options
@click.argument("dashboard_id")
@click.option("--document", required=True, help=DOCUMENT_HELP)
@click.option("--note", default=None, help="One short sentence saying what changed.")
@click.option("--base-version", default=None, help=BASE_VERSION_HELP)
@click.pass_obj
def dashboards_save(ctx: AppContext, dashboard_id: str, document: str, note: Optional[str],
                    base_version: Optional[str]) -> None:
    params = _drop_none({"dashboard_id": dashboard_id, "note": note, "base_version": base_version,
                         "document": load_json_object(document, sys.stdin, "--document")})
    run_and_emit(ctx, "platform_save_dashboard", params)


@dashboards_group.command("change", help="Change one tile of a dashboard, named by its id or its label.")
@common_options
@click.argument("dashboard_id")
@click.argument("tile")
@click.option("--kind", default=None, help="A chart's new kind ('dashboards guide charts' lists them).")
@click.option("--width", default=None, help="quarter, third, half, two-thirds or full.")
@click.option("--label", default=None, help="The tile's new label.")
@click.option("--colour-each-bar/--one-colour", "colour_each_bar", default=None, help="A chart's bars.")
@click.option("--ring/--bar", "ring", default=None, help="How a progress draws its share.")
@click.option("--trend/--no-trend", "trend", default=None, help="A figure's trend line.")
@click.option("--move-to", type=click.IntRange(min=1), default=None, help="Its new place, counted from 1.")
@click.option("--remove", is_flag=True, flag_value=True, default=None, help="Remove the tile.")
@click.pass_obj
def dashboards_change(ctx: AppContext, dashboard_id: str, tile: str, **changes: Any) -> None:
    asked = _drop_none(changes)
    if not asked:
        raise click.UsageError("Say what to change: --kind, --width, --label, --move-to, --remove or another option.")
    run_and_emit(ctx, "platform_change_dashboard", {"dashboard_id": dashboard_id, "tile": tile, **asked})


@dashboards_group.command("update", help="Change a dashboard's title or who may open it.")
@common_options
@click.argument("dashboard_id")
@click.option("--title", default=None, help="The new title.")
@click.option("--audience", type=AUDIENCES, default=None, help="Who may open it.")
@click.pass_obj
def dashboards_update(ctx: AppContext, dashboard_id: str, title: Optional[str], audience: Optional[str]) -> None:
    asked = _drop_none({"title": title, "audience": audience})
    if not asked:
        raise click.UsageError("Give --title, --audience or both.")
    run_and_emit(ctx, "platform_update_dashboard", {"dashboard_id": dashboard_id, **asked})


@dashboards_group.command("history", help="Read a dashboard's versions, one of them, or what changed.")
@common_options
@click.argument("dashboard_id")
@click.option("--version", "version", default=None, help="One version, with its document.")
@click.option("--against", type=click.Choice(["previous", "waiting"]), default=None,
              help="What changed against the version shown before, or the one that waits.")
@click.option("--offset", type=int, default=None, help="Where to start, when an answer says there is more.")
@click.pass_obj
def dashboards_history(
    ctx: AppContext, dashboard_id: str, version: Optional[str], against: Optional[str], offset: Optional[int],
) -> None:
    params = _drop_none({"dashboard_id": dashboard_id, "version": version, "against": against, "offset": offset})
    run_and_emit(ctx, HISTORY, params, table_renderer=None if version or against else _version_rows)


@dashboards_group.command("restore", help="Bring an older version back, saved again as a new one.")
@common_options
@click.argument("dashboard_id")
@click.argument("version")
@click.option("--note", default=None, help="One short sentence saying why.")
@click.option("--base-version", default=None, help=BASE_VERSION_HELP)
@click.pass_obj
def dashboards_restore(ctx: AppContext, dashboard_id: str, version: str, note: Optional[str],
                       base_version: Optional[str]) -> None:
    run_and_emit(ctx, "platform_restore_dashboard_version",
                 _drop_none({"dashboard_id": dashboard_id, "version": version, "note": note,
                             "base_version": base_version}))


@dashboards_group.command("refresh", help="Ask for a dashboard's app and telemetry feeds to run again soon.")
@common_options
@click.argument("dashboard_id")
@click.pass_obj
def dashboards_refresh(ctx: AppContext, dashboard_id: str) -> None:
    run_and_emit(ctx, "platform_refresh_dashboard", {"dashboard_id": dashboard_id})


@dashboards_group.command("delete", help="Ask to delete a dashboard. A person approves it in Studio first.")
@common_options
@click.argument("dashboard_id")
@click.option("--wait", is_flag=True, help="Wait for the person's decision.")
@click.option("--wait-timeout", type=float, default=DEFAULT_WAIT_TIMEOUT, show_default=True)
@click.option("--wait-interval", "--interval", "wait_interval", type=float, default=DEFAULT_WAIT_INTERVAL, show_default=True)
@click.pass_obj
def dashboards_delete(
    ctx: AppContext, dashboard_id: str, wait: bool, wait_timeout: float, wait_interval: float,
) -> None:
    run_and_emit(ctx, "platform_delete_dashboard", {"dashboard_id": dashboard_id}, wait=wait,
                 wait_timeout=wait_timeout, wait_interval=wait_interval)


__all__ = ["dashboards_group", "document_from"]
