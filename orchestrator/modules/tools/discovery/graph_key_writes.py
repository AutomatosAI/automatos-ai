"""PRD-299 Wave 4 (the Knowledge Graph): the graph's writes, under ``graph:write``, and the rules each call meets.

- ``platform_label_graph_community`` renames a community and may rewrite its summary. A title is 1 to 80
  characters after stripping and a summary at most 240: longer text is refused, never cut. On a turn whose view of
  the graph is narrowed (a server key's, a room's, a widget key's team lock, an agent with a team), the community
  must exist and every one of its members must be in that view (``graph_service.team_filtered_view``), or it answers
  as a community that does not exist, in the route's own words: its stored title and summary were written from every
  document in it. A turn whose view is the whole graph (Auto, a member) labels any community, as the route does.
- ``platform_build_knowledge_graph`` starts a rebuild of the workspace's graph from its documents, a model call per
  source; on a key's turn it waits for a person (``WAITS_FOR_A_PERSON``). A second build while a build or an import
  runs is refused on every turn.
- ``platform_delete_knowledge_graph`` deletes the whole graph; the registry asks for confirmation of every caller.
  A room's or a widget's turn may not delete it: the graph holds what such a turn may not read.
- ``platform_import_knowledge_graph`` replaces the graph with one sent in the call, or merges it in; the registry
  asks for confirmation of every caller. On a key's turn a node's ``team_access`` is taken off what the key sends,
  so a key cannot put its nodes behind a team, and the answer counts the key's own view after the import (R4).

Before anyone is asked about a key's waiting call, ``key_rule`` (run by ``key_pre_ask``) refuses what would not run:
a parameter none of them takes, a build or an import that runs now, a delete of a graph that does not exist, an
import that is not a graph or whose ``merge`` is not true or false. The handler holds the same rule again on the run
after the yes (``held_to_the_keys_rule``), and a run that does not succeed reads one fixed sentence (R1).

The card names the graph and says what will happen to it (``card_targets``), on every turn.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

Handler = Callable[..., Awaitable[Dict[str, Any]]]
Targets = Tuple[List[Any], List[Any]]

LABEL = "platform_label_graph_community"
BUILD = "platform_build_knowledge_graph"
DELETE = "platform_delete_knowledge_graph"
IMPORT = "platform_import_knowledge_graph"
TITLE_MAX, SUMMARY_MAX = 80, 240
GRAPH, MERGE, NODES, LINKS, EDGES = "graph", "merge", "nodes", "links", "edges"
TEAM_ACCESS = "team_access"
TITLE_REQUIRED = "title is required"  # the route's own words
TITLE_TOO_LONG = f"A community's title is at most {TITLE_MAX} characters. Nothing was changed."
SUMMARY_REFUSED = f"A community's summary is text of at most {SUMMARY_MAX} characters. Nothing was changed."
COMMUNITY_ID_REFUSED = "community_id is a whole number of 0 or more."
COMMUNITY_NOT_FOUND = "Community {community_id} not found."  # the route's own words
WORK_RUNS = ("A build or an import of the workspace's Knowledge Graph runs now. Ask again once it is done. Nothing "
             "was asked or started.")
NO_GRAPH = "No knowledge graph built for this workspace yet."  # the graph reads' own words
TAKES_NO_PARAMETERS = "{action} takes no parameters, so {names} is refused. Nothing was asked."
MERGE_REFUSED = "merge is true or false. Nothing was asked."
NOT_A_KEYS_GRAPH = ("graph is node_link_data: 'nodes' is a list of objects, each with an 'id', and 'links' (or "
                    "'edges'), when given, a list of objects, each with a 'source' and a 'target'. Nothing was asked.")
NOT_FROM_HERE = ("The whole Knowledge Graph is not deleted from here: it holds what this conversation may not read. "
                 "Nothing was asked or done.")
RULE_UNREAD = "The Knowledge Graph could not be checked just now, so nothing was asked. Try again later."
RUN_FAILED: Mapping[str, str] = {
    BUILD: "The Knowledge Graph's build could not be started. Its reason is not given to a server key.",
    DELETE: "The Knowledge Graph could not be deleted. Its reason is not given to a server key.",
    IMPORT: "The graph could not be imported. Its reason is not given to a server key.",
}
KNOWLEDGE_GRAPH = "Knowledge Graph"
BUILD_CALLED = "the workspace's Knowledge Graph, rebuilt from its documents with a model call per source"
DELETE_CALLED = "the workspace's whole Knowledge Graph, deleted and drawn again only by a new build"
REPLACE_CALLED = "the workspace's Knowledge Graph, replaced by an imported graph of {nodes} nodes and {links} links"
MERGE_CALLED = "the workspace's Knowledge Graph, with an imported graph of {nodes} nodes and {links} links merged in"


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _on_a_keys_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


# ── the label ─────────────────────────────────────────────────────────────────────────────────────────────────────


def label_text_refusal(params: Mapping[str, Any]) -> Optional[str]:
    """Why a label's ``community_id``, ``title`` or ``summary`` is refused, or None (every turn)."""
    community_id = params.get("community_id")
    if isinstance(community_id, bool) or not isinstance(community_id, int) or community_id < 0:
        return COMMUNITY_ID_REFUSED
    title = params.get("title")
    if not isinstance(title, str) or not title.strip():
        return TITLE_REQUIRED
    if len(title.strip()) > TITLE_MAX:
        return TITLE_TOO_LONG
    summary = params.get("summary")
    if summary is not None and (not isinstance(summary, str) or len(summary.strip()) > SUMMARY_MAX):
        return SUMMARY_REFUSED
    return None


def view_team(db: Any, params: Mapping[str, Any]) -> Tuple[bool, Optional[str]]:
    """(whether this turn's view of the graph is narrowed, the team that narrows it), read as the graph reads read
    it (``handlers_graph._resolve_agent_team``): a room's turn, a widget key's team lock, an agent's team, or a
    server key's turn, which reads only the shared view."""
    from core.security.surface import reads_only_the_shared
    from modules.tools.discovery.handlers_graph import _resolve_agent_team

    team = _resolve_agent_team(db, params.get("_agent_id"))
    return team is not None or reads_only_the_shared(), team


async def _members(workspace_id: Any, community_id: int) -> Optional[List[Any]]:
    """The members ``communities.json`` keeps for ``community_id``, or None when there is no such community."""
    import json

    from core.graph_storage import DbWorkspaceClient
    from modules.knowledge.graph_service import _COMMUNITIES_JSON_PATH

    stored = await DbWorkspaceClient(str(workspace_id)).read_file(_COMMUNITIES_JSON_PATH)
    if not stored.get("success") or not stored.get("content"):
        return None
    communities = json.loads(stored["content"])
    match = next((c for c in communities if isinstance(c, dict) and c.get("community_id") == community_id), None)
    return None if match is None else list(match.get("members") or [])


async def community_out_of_view(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Optional[str]:
    """On a turn whose view is narrowed, why the community is not this turn's to label: it does not exist, or one
    of its members is outside the view (answered as not found). None when it may be labelled."""
    narrowed, team = view_team(db, params)
    if not narrowed:
        return None
    from modules.knowledge.graph_service import get_graph_service, team_filtered_view

    community_id = params["community_id"]
    members = await _members(workspace_id, community_id)
    graph = await get_graph_service().load_graph(str(workspace_id)) if members is not None else None
    if graph is None:
        return COMMUNITY_NOT_FOUND.format(community_id=community_id)
    view = team_filtered_view(graph, team)
    if any(member not in view for member in members):
        return COMMUNITY_NOT_FOUND.format(community_id=community_id)
    return None


# ── the waiting writes ────────────────────────────────────────────────────────────────────────────────────────────


def _said(params: Mapping[str, Any]) -> List[str]:
    """The parameters a call sent, less those the server sets (their names start with '_')."""
    return sorted(str(name) for name in params if not str(name).startswith("_"))


def _objects_with(items: Any, keys: Tuple[str, ...]) -> bool:
    return isinstance(items, list) and all(isinstance(i, dict) and all(k in i for k in keys) for i in items)


def import_refusal(params: Mapping[str, Any]) -> Optional[str]:
    """Why an import's own parameters are refused, or None: ``graph`` passes the import route's check
    (``graph_lifecycle.import_shape_problem``) and is node_link_data whose nodes and links the import reads, and
    ``merge``, when given, is true or false."""
    from modules.knowledge.graph_lifecycle import import_shape_problem

    graph = params.get(GRAPH)
    problem = import_shape_problem(graph)
    if problem is not None:
        return problem
    links = graph.get(LINKS, graph.get(EDGES, []))
    if not graph[NODES] or not _objects_with(graph[NODES], ("id",)) or not _objects_with(links, ("source", "target")):
        return NOT_A_KEYS_GRAPH
    merge = params.get(MERGE)
    return MERGE_REFUSED if merge is not None and not isinstance(merge, bool) else None


async def _refusal(workspace_id: Any, action: str, params: Mapping[str, Any]) -> Optional[str]:
    """Why a key's build, delete or import is refused (see the module), or None."""
    from modules.knowledge.graph_lifecycle import graph_work_runs
    from modules.knowledge.graph_service import get_graph_service

    if action == IMPORT:
        said = import_refusal(params)
    else:
        named = _said(params)
        said = TAKES_NO_PARAMETERS.format(action=action, names=", ".join(named)) if named else None
    if said is not None:
        return said
    if graph_work_runs(workspace_id):
        return WORK_RUNS
    if action == DELETE and await get_graph_service().get_meta(str(workspace_id)) is None:
        return NO_GRAPH
    return None


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """PRD-299 Wave 4: the rule a key's graph build, delete or import meets before anyone is asked, and again
    before it runs. None when the call may go on; otherwise its refusal. Fails closed."""
    if action not in RUN_FAILED:
        return _failed(RULE_UNREAD)
    try:
        said = await _refusal(workspace_id, action, dict(params or {}))
    except Exception:
        logger.exception("[graph-key-rule] %s could not be checked for workspace %s", action, workspace_id)
        return _failed(RULE_UNREAD)
    return _failed(said) if said is not None else None


def not_deleted_from_here() -> bool:
    """Whether this turn may not delete the whole graph: a room's turn, or a widget visitor's."""
    from core.security.room_turn import in_a_room_turn
    from core.security.surface import widget_turn

    return in_a_room_turn() or widget_turn()


def as_a_key_imports_it(graph: Mapping[str, Any]) -> Dict[str, Any]:
    """``graph`` as a key's import stores it: each node without ``team_access``. Pure: new dicts."""
    nodes = [{k: v for k, v in node.items() if k != TEAM_ACCESS} if isinstance(node, dict) else node
             for node in graph.get(NODES) or []]
    return {**graph, NODES: nodes}


def card_targets(action: str, params: Any) -> List[Any]:
    """What the card for a graph build, delete or import names: the graph, and what will happen to it."""
    from modules.tools.execution.subject_targets import Target

    if action == BUILD:
        return [Target(GRAPH, None, KNOWLEDGE_GRAPH, None, BUILD_CALLED)]
    if action == DELETE:
        return [Target(GRAPH, None, KNOWLEDGE_GRAPH, None, DELETE_CALLED)]
    if action != IMPORT or not isinstance(params, Mapping) or not isinstance(params.get(GRAPH), Mapping):
        return []
    graph = params[GRAPH]
    nodes, links = graph.get(NODES), graph.get(LINKS, graph.get(EDGES))
    counted = {"nodes": len(nodes) if isinstance(nodes, list) else 0,
               "links": len(links) if isinstance(links, list) else 0}
    called = (MERGE_CALLED if params.get(MERGE) is True else REPLACE_CALLED).format(**counted)
    return [Target(GRAPH, None, KNOWLEDGE_GRAPH, None, called)]


def held_to_the_keys_rule(action: str) -> Callable[[Handler], Handler]:
    """Wrap ``action``'s handler so that, on a server key's turn, the call meets ``key_rule`` again before it runs
    and a run that does not succeed reads ``RUN_FAILED``'s sentence. Any other turn runs the handler as it is."""
    def wrap(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            if not _on_a_keys_turn():
                return await handler(db, workspace_id, params)
            refusal = await key_rule(db, workspace_id, action, params)
            if refusal is not None:
                return refusal
            answer = await handler(db, workspace_id, params)
            if not isinstance(answer, Mapping) or answer.get("success") is not True:
                return _failed(RUN_FAILED[action])
            return answer
        return wrapped
    return wrap


__all__ = ["BUILD", "COMMUNITY_ID_REFUSED", "COMMUNITY_NOT_FOUND", "DELETE", "IMPORT", "LABEL", "MERGE_REFUSED",
           "NOT_A_KEYS_GRAPH", "NOT_FROM_HERE", "NO_GRAPH", "RULE_UNREAD", "RUN_FAILED", "SUMMARY_REFUSED",
           "TAKES_NO_PARAMETERS", "TITLE_REQUIRED", "TITLE_TOO_LONG", "WORK_RUNS", "as_a_key_imports_it",
           "card_targets", "community_out_of_view", "held_to_the_keys_rule", "import_refusal", "key_rule",
           "label_text_refusal", "not_deleted_from_here", "view_team"]
