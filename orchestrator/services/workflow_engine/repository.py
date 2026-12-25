"""PRD-320 US-405: read the workflow files of the workspace's own repository, at one commit.

It reads GitHub through the connection that the workspace has already (``checks.github.reading``). What is loaded is the
commit that the person looked at, and only while that is still the newest one of the branch that was agreed on: a commit has an address in
a repository as soon as anyone sends it there from a copy, also when nobody took it in."""
from __future__ import annotations

import asyncio
import base64
import binascii
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from core.models.workspaces import Workspace
from core.workspaces.audit import AuditService
from services.workflow_engine.checks import github
from services.workflow_engine.checks.base import CheckFailed, NoAnswer
from services.workflow_engine.format.spec import MAX_BYTES
from services.workflow_engine.origin import SETTING, Origin, Repository, repository_of

GET_BRANCH, GET_TREE, GET_BLOB = "GITHUB_GET_A_BRANCH", "GITHUB_GET_A_TREE", "GITHUB_GET_A_BLOB"
ENDINGS = (".yaml", ".yml")
MAX_FILES, AT_ONCE = 100, 5
_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9._-]{1,100}")
_BRANCH = re.compile(r"(?!/)(?!.*(?:\.\.|//|@\{|/$))[A-Za-z0-9._/-]{1,200}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_FILE, _LINK = "blob", "120000"
MOVED = "The branch {branch} has a newer commit now ({now}). Look at what it would change, and load that."
Ask = github.Ask


class CannotRead(RuntimeError):
    """GitHub did not give what was asked for. The message says why."""


class NotLikeThis(ValueError):
    """This is not a repository, a branch or a folder that can be read, or no repository is set."""


class Moved(RuntimeError):
    """The branch moved on since the person looked."""


@dataclass(frozen=True)
class Read:
    """The workflow files of one commit, by their path in the repository."""

    where: Repository
    commit: str
    files: List[Tuple[str, str]]

    def origin(self) -> Origin:
        return Origin(of=lambda path: {"repo": self.where.repo, "commit": self.commit, "path": path}, note=f"Loaded from {self.where.repo} at {self.commit[:12]}")


# --- which one -----------------------------------------------------------------------------------------------------------------------

def keep_in(db: Session, workspace_id: UUID, repo: str, branch: str, folder: str, *, by: int) -> Repository:
    """From now on the workspace's workflows are written in this repository, and only read here."""
    where = Repository(repo.strip(), branch.strip(), folder.strip().strip("/"))
    if not _REPO.fullmatch(where.repo) or where.repo.endswith((".git", "/.", "/..")):
        raise NotLikeThis("Write the repository as owner/name.")
    if not _BRANCH.fullmatch(where.branch):
        raise NotLikeThis("That is not the name of a branch.")
    if any(part in ("", ".", "..") for part in where.folder.split("/")) and where.folder:
        raise NotLikeThis("The folder is a path in the repository, such as automation/workflows.")
    _set(db, workspace_id, {"repo": where.repo, "branch": where.branch, "folder": where.folder}, "workflow_repository:set", by)
    return where


def keep_here(db: Session, workspace_id: UUID, *, by: int) -> None:
    """The screens and Auto write the workflows again. What was loaded stays as it is."""
    if repository_of(db, workspace_id) is None:
        raise NotLikeThis("This workspace does not keep its workflows in a repository.")
    _set(db, workspace_id, None, "workflow_repository:removed", by)


def _set(db: Session, workspace_id: UUID, kept: Optional[Dict[str, str]], action: str, by: int) -> None:
    workspace = db.query(Workspace).filter(Workspace.id == workspace_id).with_for_update().one()
    settings = dict(workspace.settings or {})
    was = settings.pop(SETTING, None)
    workspace.settings = {**settings, **({SETTING: kept} if kept else {})}
    flag_modified(workspace, "settings")
    AuditService(db).add(workspace_id, by, action, resource_type="workspace", resource_id=workspace_id, resource_name=workspace.name,
                         details={"was": was, "now": kept})
    db.flush()


# --- reading it ---------------------------------------------------------------------------------------------------------------------

async def read(workspace_id: UUID, where: Repository, commit: Optional[str] = None) -> Read:
    """The files at the newest commit of the branch. ``commit``: the one that was looked at, which has to be that one still."""
    owner, name = where.repo.split("/")
    try:
        async with github.reading(workspace_id) as asking:
            async def ask(action: str, params: Mapping[str, Any]) -> Mapping[str, Any]:
                return await asking(action, {"owner": owner, "repo": name, **params})
            newest = str(((await ask(GET_BRANCH, {"branch": where.branch})).get("commit") or {}).get("sha") or "")
            if not _COMMIT.fullmatch(newest):
                raise CannotRead(f"GitHub did not say which commit {where.branch} of {where.repo} is at.")
            if commit is not None and commit != newest:
                raise Moved(MOVED.format(branch=where.branch, now=newest[:12]))
            return Read(where, newest, await _files(ask, where, newest))
    except (NoAnswer, CheckFailed) as problem:
        raise CannotRead(f"{where.repo} could not be read. {problem}.") from problem


async def _files(ask: Ask, where: Repository, commit: str) -> List[Tuple[str, str]]:
    tree = await ask(GET_TREE, {"tree_sha": commit, "recursive": "1"})
    entries = tree.get("tree")
    if not isinstance(entries, list) or tree.get("truncated"):
        raise CannotRead(f"{where.repo} has more files than GitHub lists at once, so nobody could tell whether this is all of them.")
    inside = f"{where.folder}/" if where.folder else ""
    found = sorted((str(one["path"]), one) for one in entries if one.get("type") == _FILE and one.get("mode") != _LINK
                   and str(one.get("path", "")).startswith(inside) and str(one["path"]).endswith(ENDINGS))
    if not found:
        raise CannotRead(f"There is no .yaml file in {where.folder or 'it'} on {where.branch} of {where.repo}.")
    if len(found) > MAX_FILES or any(int(one.get("size") or 0) > MAX_BYTES for _, one in found):
        raise CannotRead(f"At most {MAX_FILES} files are loaded, each at most {MAX_BYTES // 1024} KB.")
    room = asyncio.Semaphore(AT_ONCE)

    async def text(path: str, sha: str) -> Tuple[str, str]:
        async with room:
            return path, _text(path, await ask(GET_BLOB, {"file_sha": sha}))
    return list(await asyncio.gather(*(text(path, str(one["sha"])) for path, one in found)))


def _text(path: str, blob: Mapping[str, Any]) -> str:
    try:
        return base64.b64decode(str(blob["content"])).decode("utf-8")
    except (KeyError, binascii.Error, UnicodeDecodeError) as problem:
        raise CannotRead(f"{path} is not a text file.") from problem
