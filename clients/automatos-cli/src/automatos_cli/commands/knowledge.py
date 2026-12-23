"""``automatos docs``, ``deliverables``, and ``memory`` curated commands (PRD-302 US-302-09)."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import click

from automatos_cli.commands.options import common_options
from automatos_cli.context import AppContext
from automatos_cli.waiting import DEFAULT_WAIT_INTERVAL, DEFAULT_WAIT_TIMEOUT, run_and_emit


def _drop_none(raw: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in raw.items() if v is not None}


def _doc_rows(data: Any) -> Tuple[Tuple[str, ...], list[Tuple[Any, ...]]]:
    items = data.get("documents", []) if isinstance(data, Mapping) else (data if isinstance(data, list) else [])
    rows = [(d.get("id", ""), d.get("filename") or d.get("name", ""), d.get("status", "")) for d in items if isinstance(d, Mapping)]
    return ("ID", "NAME", "STATUS"), rows


def _deliverable_rows(data: Any) -> Tuple[Tuple[str, ...], list[Tuple[Any, ...]]]:
    items = data.get("deliverables", []) if isinstance(data, Mapping) else (data if isinstance(data, list) else [])
    rows = [(d.get("id", ""), d.get("artifact_type", ""), d.get("title") or d.get("name", "")) for d in items if isinstance(d, Mapping)]
    return ("ID", "TYPE", "TITLE"), rows


@click.group("docs", help="Search and read workspace knowledge documents.")
def docs_group() -> None:
    pass


@docs_group.command("list", help="List workspace documents.")
@common_options
@click.option("--search", default=None, help="Filter by title/filename.")
@click.option("--limit", type=int, default=None, help="Maximum documents to return.")
@click.option("--offset", type=int, default=None, help="Pagination offset.")
@click.pass_obj
def docs_list(ctx: AppContext, search: Optional[str], limit: Optional[int], offset: Optional[int]) -> None:
    params = _drop_none({"search": search, "limit": limit, "offset": offset})
    run_and_emit(ctx, "platform_list_documents", params, table_renderer=_doc_rows)


@docs_group.command("search", help="Search workspace documents.")
@common_options
@click.argument("query")
@click.option("--limit", type=int, default=None, help="Maximum results.")
@click.option("--team", default=None, help="Filter by team.")
@click.option("--scope", default=None, help="Filter by scope.")
@click.pass_obj
def docs_search(ctx: AppContext, query: str, limit: Optional[int], team: Optional[str], scope: Optional[str]) -> None:
    params = _drop_none({"query": query, "limit": limit, "team": team, "scope": scope})
    run_and_emit(ctx, "platform_search_documents", params)


@docs_group.command("read", help="Read a workspace document by numeric document id or filename.")
@common_options
@click.argument("doc_ref")
@click.option("--page", type=int, default=None, help="0-based page number.")
@click.option("--offset", type=int, default=None, help="Chunk index offset.")
@click.pass_obj
def docs_read(ctx: AppContext, doc_ref: str, page: Optional[int], offset: Optional[int]) -> None:
    ref_param: Dict[str, Any] = {"document_id": int(doc_ref)} if (doc_ref.isascii() and doc_ref.isdigit()) else {"filename": doc_ref}
    params = _drop_none({**ref_param, "page": page, "offset": offset})
    run_and_emit(ctx, "platform_read_document", params)


@click.group("deliverables", help="Inspect workspace Deliverables.")
def deliverables_group() -> None:
    pass


@deliverables_group.command("list", help="List workspace Deliverables.")
@common_options
@click.option("--type", "artifact_type", default=None, help="Filter by artifact type.")
@click.option("--search", default=None, help="Search query.")
@click.option("--agent-id", type=int, default=None, help="Filter by producing agent id.")
@click.option("--limit", type=int, default=None, help="Maximum results.")
@click.pass_obj
def deliverables_list(
    ctx: AppContext, artifact_type: Optional[str], search: Optional[str], agent_id: Optional[int], limit: Optional[int],
) -> None:
    params = _drop_none({"artifact_type": artifact_type, "search": search, "agent_id": agent_id, "limit": limit})
    run_and_emit(ctx, "platform_list_deliverables", params, table_renderer=_deliverable_rows)


@deliverables_group.command("get", help="Read one Deliverable by id.")
@common_options
@click.argument("deliverable_id")
@click.option("--include-content", is_flag=True, help="Include full deliverable content.")
@click.pass_obj
def deliverables_get(ctx: AppContext, deliverable_id: str, include_content: bool) -> None:
    params = _drop_none({"deliverable_id": deliverable_id, "include_content": True if include_content else None})
    run_and_emit(ctx, "platform_get_deliverable", params)


@click.group("memory", help="Search and store workspace memory.")
def memory_group() -> None:
    pass


@memory_group.command("search", help="Search workspace memory.")
@common_options
@click.argument("query")
@click.option("--limit", type=int, default=None, help="Maximum memories to return.")
@click.pass_obj
def memory_search(ctx: AppContext, query: str, limit: Optional[int]) -> None:
    run_and_emit(ctx, "platform_search_memory", _drop_none({"query": query, "limit": limit}))


@memory_group.command("store", help="Store a new workspace memory fact.")
@common_options
@click.argument("content")
@click.option("--type", "mem_type", default=None, help="Memory type.")
@click.option("--importance", type=float, default=None, help="Importance score.")
@click.option("--scope", default=None, help="Memory scope.")
@click.option("--pinned", is_flag=True, help="Pin the memory.")
@click.option("--wait", is_flag=True, help="Wait if approval is required.")
@click.option("--wait-timeout", type=float, default=DEFAULT_WAIT_TIMEOUT, show_default=True)
@click.option("--wait-interval", "--interval", "wait_interval", type=float, default=DEFAULT_WAIT_INTERVAL, show_default=True)
@click.pass_obj
def memory_store(
    ctx: AppContext,
    content: str,
    mem_type: Optional[str],
    importance: Optional[float],
    scope: Optional[str],
    pinned: bool,
    wait: bool,
    wait_timeout: float,
    wait_interval: float,
) -> None:
    params = _drop_none({
        "content": content, "type": mem_type, "importance": importance,
        "scope": scope, "pinned": True if pinned else None,
    })
    run_and_emit(ctx, "platform_store_memory", params, wait=wait, wait_timeout=wait_timeout, wait_interval=wait_interval)


@memory_group.command("profiles", help="List workspace memory profiles.")
@common_options
@click.pass_obj
def memory_profiles(ctx: AppContext) -> None:
    run_and_emit(ctx, "platform_list_memory_profiles", {})


__all__ = ["deliverables_group", "docs_group", "memory_group"]
