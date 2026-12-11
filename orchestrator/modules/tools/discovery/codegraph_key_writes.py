"""PRD-299 Wave 3 (the code graph): what a server key holding ``codegraph:write`` asks for through
``platform_codegraph_index``, ``platform_codegraph_reindex`` and ``platform_codegraph_set_auto_reindex``.

Indexing clones a repository with the install's own git connection (its GitHub App or token, which reads the
repositories it was given, private ones included), parses it and asks the embedding model about every symbol it
finds. On a server key's turn each of the three waits for a person on every call (``WAITS_FOR_A_PERSON``), and
nobody is asked about a call this rule refuses (``key_rule``, run by ``key_pre_ask`` before the ask, and again by
the handler on the run after the yes, as the world may have changed):

- **index** names a project and a repository's address. The address passes the code graph's own check before
  anyone is asked (``core.security.git_sanitizer.validate_git_url``: https only, on GitHub, GitLab or Bitbucket,
  no credentials in it, no git option in it), and so does a branch the call names (``validate_branch``). The
  project's name is new to the workspace: indexing under the name of a project the workspace has would fetch
  another repository's code into it, so a key indexes such a project again with reindex. ``exclude_patterns``,
  when given, is a list of texts.
- **reindex** and **set_auto_reindex** name a project of the key's workspace by its name; another workspace's
  project answers as one that does not exist (in the handler's own words), and nobody is asked. Reindex is refused
  while the project is being indexed, and for a project that was not indexed from GitHub (as the handler refuses
  it). set_auto_reindex takes ``enabled`` as true or false, never as text.

The card a person decides on names what the call acts on (``card_targets``): the repository's address and the
project's name for an index, the project for a reindex, and the project and whether pushes will index it for the
switch. A card never names a project's stored address: the key may read its own approvals.

On a key's turn the answers follow ``codegraph_key_view``'s rule: a project's stored address is never given back.
A run that does not succeed reads one fixed sentence (``RUN_FAILED``): a failed clone's text carries the address
and git's own words. Every other turn is unchanged: the rule, the card's names and the answers speak on a server
key's turn only.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Tuple

from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.codegraph_key_view import SOURCE_ADDRESS

logger = logging.getLogger(__name__)

Handler = Callable[..., Awaitable[Dict[str, Any]]]

INDEX = "platform_codegraph_index"
REINDEX = "platform_codegraph_reindex"
AUTO_REINDEX = "platform_codegraph_set_auto_reindex"
DEFAULT_BRANCH = "main"
PROJECT_NAME_MAX = 255  # codegraph_projects.name is VARCHAR(255)
GITHUB = "github"
INDEXING = "indexing"
INDEX_NEEDS = "Name the project and the repository's address: project and github_url are required."
PROJECT_REQUIRED = "project is required"
NAME_TOO_LONG = f"A project's name is at most {PROJECT_NAME_MAX} characters."
ADDRESS_REFUSED = "The repository's address is refused: {reason}. Nothing was asked."
BRANCH_REFUSED = "The branch is refused: {reason}. Nothing was asked."
EXCLUDES_REFUSED = "exclude_patterns is a list of texts, such as [\"docs/**\"]."
PROJECT_EXISTS = ("The workspace already has a code project named '{project}'. Index it again with "
                  "platform_codegraph_reindex, or give the new repository a name of its own.")
NOT_FOUND = "Project '{project}' not found"  # handlers_codegraph's own words for a project it cannot find
NOT_GITHUB = "reindex only supported for GitHub projects"  # handlers_codegraph's own words
BEING_INDEXED = "Project '{project}' is being indexed now. Ask again once it is done."
ENABLED_REQUIRED = "enabled is required, as true or false."
RULE_UNREAD = "The code project could not be checked just now, so nothing was asked. Try again later."
RUN_FAILED: Mapping[str, str] = {
    INDEX: "The repository could not be indexed. Its reason is not given to a server key.",
    REINDEX: "The project could not be indexed again. Its reason is not given to a server key.",
    AUTO_REINDEX: "The project's push indexing could not be changed. Its reason is not given to a server key.",
}
REPOSITORY, CODE_PROJECT = "repository", "code project"
INDEX_CALLED = "repository, to be indexed as the code project '{project}' from its branch {branch}"
REINDEX_CALLED = "code project, to be indexed again from its repository"
AUTO_CALLED = {True: "code project, to be indexed again on every push",
               False: "code project, no longer to be indexed on every push"}
_PROJECT_ROW = ("SELECT source_type, source_url, status FROM codegraph_projects "
                "WHERE name = :name AND workspace_id = CAST(:ws AS uuid) LIMIT 1")


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _on_a_keys_turn() -> bool:
    """The turn is a server key's (PRD-299)."""
    from core.security.surface import server_key_turn

    return server_key_turn()


def _text(value: Any) -> str:
    """A parameter as the handler reads it: its stripped text, or "" when it is not text."""
    return value.strip() if isinstance(value, str) else ""


def index_names(params: Mapping[str, Any]) -> Tuple[str, str, Any]:
    """(project, address, branch) an index call names, read as ``handlers_codegraph.codegraph_index`` reads them."""
    project = _text(params.get("project") or params.get("project_name"))
    address = _text(params.get("github_url") or params.get("source_url"))
    branch = params.get("branch")
    return project, address, (branch.strip() or DEFAULT_BRANCH) if isinstance(branch, str) else branch


def _project_row(db: Any, workspace_id: Any, project: str) -> Optional[Any]:
    """The workspace's project named ``project`` (its source type, address and status), or None."""
    from sqlalchemy import text

    return db.execute(text(_PROJECT_ROW), {"name": project, "ws": str(workspace_id)}).first()


def _index_input_refusal(project: str, address: str, branch: Any, params: Mapping[str, Any]) -> Optional[str]:
    """Why an index call's own parameters are refused, or None."""
    from core.security.git_sanitizer import validate_branch, validate_git_url

    if not project or not address:
        return INDEX_NEEDS
    if len(project) > PROJECT_NAME_MAX:
        return NAME_TOO_LONG
    ok, reason = validate_git_url(address)
    if not ok:
        return ADDRESS_REFUSED.format(reason=reason)
    ok, reason = validate_branch(branch if branch is not None else DEFAULT_BRANCH)
    if not ok:
        return BRANCH_REFUSED.format(reason=reason)
    excludes = params.get("exclude_patterns")
    if excludes is not None and not (isinstance(excludes, list) and all(isinstance(p, str) for p in excludes)):
        return EXCLUDES_REFUSED
    return None


async def _index_refusal(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Optional[str]:
    """Why a key's index call is refused: its own parameters, or a project of its name in the workspace."""
    project, address, branch = index_names(params)
    said = _index_input_refusal(project, address, branch, params)
    if said is not None:
        return said
    row = await run_in_threadpool(_project_row, db, workspace_id, project)
    return PROJECT_EXISTS.format(project=project) if row is not None else None


async def _project_refusal(db: Any, workspace_id: Any, action: str, params: Mapping[str, Any]) -> Optional[str]:
    """Why a key's reindex or push switch is refused: no project of the key's workspace by that name, or (a
    reindex) one not from GitHub or being indexed now."""
    project = _text(params.get("project"))
    if not project:
        return PROJECT_REQUIRED
    if action == AUTO_REINDEX and not isinstance(params.get("enabled"), bool):
        return ENABLED_REQUIRED
    row = await run_in_threadpool(_project_row, db, workspace_id, project)
    if row is None:
        return NOT_FOUND.format(project=project)
    if action == REINDEX and (row.source_type != GITHUB or not row.source_url):
        return NOT_GITHUB
    if action == REINDEX and row.status == INDEXING:
        return BEING_INDEXED.format(project=project)
    return None


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """PRD-299 Wave 3: the rule a key's code graph write meets before anyone is asked, and again before it runs.
    None when the call may go on; otherwise its refusal, in a plain sentence. Reads only the key's workspace's
    projects; fails closed."""
    if action not in RUN_FAILED:
        return _failed(RULE_UNREAD)
    try:
        if action == INDEX:
            said = await _index_refusal(db, workspace_id, params)
        else:
            said = await _project_refusal(db, workspace_id, action, params)
    except Exception:
        logger.exception("[codegraph-key-rule] %s could not be checked for workspace %s", action, workspace_id)
        return _failed(RULE_UNREAD)
    return _failed(said) if said is not None else None


def _card_target(action: str, params: Mapping[str, Any]) -> Optional[Any]:
    """The one thing a key's card names for ``action``'s call, or None when the call names nothing."""
    from modules.tools.execution.subject_targets import NAME_CHARS, Target

    if action == INDEX:
        project, address, branch = index_names(params)
        called = INDEX_CALLED.format(project=project[:NAME_CHARS], branch=branch or DEFAULT_BRANCH)
        return Target("github_url", project, REPOSITORY, address, called) if address else None
    project = _text(params.get("project"))
    if not project:
        return None
    called = REINDEX_CALLED if action == REINDEX else AUTO_CALLED.get(params.get("enabled") is True)
    return Target("project", project, CODE_PROJECT, project[:NAME_CHARS], called)


def card_targets(action: str, params: Any) -> List[Any]:
    """On a server key's turn, what the card for a key's code graph write names (see the module). Empty on every
    other turn, for any other action and for a call that names nothing."""
    if action not in RUN_FAILED or not _on_a_keys_turn() or not isinstance(params, Mapping):
        return []
    target = _card_target(action, params)
    return [target] if target is not None else []


def answer_as_a_key_reads_it(action: str, answer: Any) -> Any:
    """``answer`` (a code graph write's) as a key reads it: without a stored address, and a run that did not
    succeed as ``RUN_FAILED``'s sentence. Pure: a new dict."""
    if not isinstance(answer, Mapping) or answer.get("success") is not True:
        return _failed(RUN_FAILED[action])
    return {key: value for key, value in answer.items() if key != SOURCE_ADDRESS}


def held_to_the_keys_rule(action: str) -> Callable[[Handler], Handler]:
    """Wrap ``action``'s handler so that, on a server key's turn, the call meets ``key_rule`` again before it
    runs and its answer is read by ``answer_as_a_key_reads_it``. Any other turn runs the handler as it is."""
    def wrap(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            if not _on_a_keys_turn():
                return await handler(db, workspace_id, params)
            refusal = await key_rule(db, workspace_id, action, params)
            if refusal is not None:
                return refusal
            return answer_as_a_key_reads_it(action, await handler(db, workspace_id, params))
        return wrapped
    return wrap


__all__ = ["ADDRESS_REFUSED", "AUTO_REINDEX", "BEING_INDEXED", "ENABLED_REQUIRED", "INDEX", "NOT_FOUND",
           "PROJECT_EXISTS", "REINDEX", "RULE_UNREAD", "RUN_FAILED", "answer_as_a_key_reads_it", "card_targets",
           "held_to_the_keys_rule", "index_names", "key_rule"]
