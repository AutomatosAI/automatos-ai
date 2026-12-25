"""PRD-320 US-405: a workspace keeps its workflows in a repository. A stand-in GitHub has two branches."""
from __future__ import annotations

import asyncio
import base64
import hashlib

import httpx
import pytest
from sqlalchemy import text

from api import workflow_repository
from core.models.workflow_definitions import WorkflowDefinition
from core.models.workspaces import Workspace
from services import native_github, ticket_pr_merge
from services.workflow_engine import repository
from services.workflow_engine.origin import Repository, repository_of
from tests.helpers_prd320 import flow
from tests.test_prd320_w1_approvals import PATH
from tests.test_prd320_w1_routes import Site

pytest_plugins = ("tests.helpers_prd320",)

WAIT = "  - {id: rest, title: Rest, wait: {for: 1h}}\n"
ONE, TWO = flow(WAIT, name="one"), flow(WAIT, name="two")
REPO, HERE = "workflow-repository", {"repo": "acme/ops", "branch": "main", "folder": "flows"}


class GitHub:
    def __init__(self):
        self.branches, self.commits, self.down, self.more = {}, {}, False, {}
        self.push("main", {"flows/one.yaml": ONE, "flows/deep/two.yml": TWO, "flows/README.md": "Read me", "elsewhere/x.yaml": "not: ours"})

    def push(self, branch, files):
        commit = hashlib.sha1(repr((branch, sorted(files.items()))).encode()).hexdigest()  # noqa: S324
        self.branches[branch], self.commits[commit] = commit, files
        return commit

    async def execute(self, *, action, params, **_):
        if self.down:
            return {"success": False, "error": "502 Bad Gateway"}
        assert (params["owner"], params["repo"]) == ("acme", "ops")
        if action == repository.GET_BRANCH:
            commit = self.branches.get(params["branch"])
            return self._gives({"name": params["branch"], "commit": {"sha": commit}}) if commit else {"success": False, "error": "Branch not found"}
        if action == repository.GET_TREE:
            files = self.commits[params["tree_sha"]]
            return self._gives({"truncated": False, **self.more, "tree": [
                {"path": "flows", "type": "tree", "mode": "040000", "sha": "0" * 40}, {"path": "flows/link.yaml", "type": "blob", "mode": "120000", "sha": "1" * 40},
                *({"path": path, "type": "blob", "mode": "100644", "size": len(source), "sha": f"{commit}:{path}"} for commit in [params["tree_sha"]] for path, source in files.items())]})
        assert action == repository.GET_BLOB
        commit, path = params["file_sha"].split(":")
        source = self.commits[commit][path]
        raw = source if isinstance(source, bytes) else source.encode()
        return self._gives({"encoding": "base64", "content": base64.encodebytes(raw).decode()})

    @staticmethod
    def _gives(answer):
        return {"success": True, "data": {"data": answer, "successful": True, "error": None}}


@pytest.fixture
def hub(monkeypatch):
    found = GitHub()
    monkeypatch.setattr(ticket_pr_merge, "_executor", lambda db: found)
    monkeypatch.setattr(ticket_pr_merge, "github_connected", lambda db, workspace_id: True)
    return found


@pytest.fixture
def site(world, hub):
    made = Site(world)
    made.client.app.include_router(workflow_repository.router)
    made.be("admin")("PUT", REPO, **HERE)
    return made.be("editor")


def names(world):
    with world.sessions() as db:
        return {one.name: one.latest_version for one in db.query(WorkflowDefinition).filter_by(workspace_id=world.id)}


def results(answer):
    return {one["path"] or one["name"]: one["result"] for one in answer["files"]}


def test_a_folder_is_looked_at_and_loaded_only_when_a_person_says_so(site, world, hub):
    looked = site("POST", f"{REPO}/look")
    assert results(looked) == {"flows/one.yaml": "new", "flows/deep/two.yml": "new"} and looked["commit"] == hub.branches["main"]
    assert names(world) == {}  # looking saves nothing
    loaded = site("POST", f"{REPO}/load", commit=looked["commit"])
    assert loaded["saved"] and names(world) == {"one": 1, "two": 1}
    hub.push("main", {"flows/one.yaml": ONE.replace("1h", "2h")})
    assert names(world) == {"one": 1, "two": 1}  # a push loads nothing by itself
    looked = site("POST", f"{REPO}/look")
    assert results(looked) == {"flows/one.yaml": "changed", "two": "only here"}
    site("POST", f"{REPO}/load", commit=looked["commit"])
    assert names(world) == {"one": 2, "two": 1}  # what the folder has no more is named, and left alone


def test_a_version_says_which_commit_it_came_from(site, world, hub):
    commit = site("POST", f"{REPO}/look")["commit"]
    site("POST", f"{REPO}/load", commit=commit)
    listed = {one["name"]: one["id"] for one in site("GET", "workflow-definitions")["workflows"]}
    [version] = site("GET", f"workflow-definitions/{listed['two']}")["versions"]
    assert version["came_from"] == {"repo": "acme/ops", "commit": commit, "path": "flows/deep/two.yml"} and version["saved_by"] == "Editor"
    assert commit[:12] in version["note"]


def test_a_bad_file_loads_nothing_and_is_named_with_its_line(site, world, hub):
    hub.push("main", {"flows/one.yaml": ONE, "flows/two.yaml": TWO.replace("wait: {for: 1h}", "wait: {for: ages}")})
    looked = site("POST", f"{REPO}/look")
    wrong = next(one for one in looked["files"] if one["error"])
    assert not looked["good"] and wrong["path"] == "flows/two.yaml" and wrong["line"] == TWO[:TWO.index("wait:")].count("\n") + 1
    loaded = site("POST", f"{REPO}/load", commit=looked["commit"])
    assert not loaded["saved"] and names(world) == {}


def test_only_the_newest_commit_of_the_agreed_branch_is_loaded(site, world, hub):
    """A commit that somebody sent from a copy, or to another branch, has an address in the repository too."""
    looked = site("POST", f"{REPO}/look")["commit"]
    unreviewed = hub.push("mine", {"flows/one.yaml": ONE.replace("1h", "9h")})
    assert "newer commit" in site.says("POST", f"{REPO}/load", 409, commit=unreviewed)
    hub.push("main", {"flows/one.yaml": ONE.replace("1h", "2h")})
    assert "newer commit" in site.says("POST", f"{REPO}/load", 409, commit=looked)
    assert names(world) == {}
    site("POST", f"{REPO}/load", 422, commit="main")


def test_the_screens_and_auto_only_read_while_it_is_set(site, world, hub):
    site("POST", f"{REPO}/load", commit=site("POST", f"{REPO}/look")["commit"])
    page = site("GET", "workflow-definitions")
    one = f"workflow-definitions/{next(row['id'] for row in page['workflows'] if row['name'] == 'one')}"
    assert "acme/ops" in page["kept_elsewhere"] and "acme/ops" in site("GET", one)["kept_elsewhere"]
    for path, given in (("workflow-definitions", dict(source=flow(WAIT, name="mine"))), (f"{one}/versions", dict(source=ONE.replace("1h", "5h"), based_on=1)),
                        ("workflow-definitions/load", dict(files=[{"path": "a.yaml", "source": ONE}], dry_run=False))):
        assert "Change the file there" in site.says("POST", path, 409, **given)
    site.be("admin")("DELETE", REPO)
    assert site.be("editor")("POST", f"{one}/versions", 201, source=ONE.replace("1h", "5h"), based_on=1)["version"] == 2


def test_what_changes_something_outside_still_waits_for_a_second_person(site, hub):
    hub.push("main", {"flows/path.yaml": flow(PATH, name="path")})
    [first] = site("POST", f"{REPO}/load", commit=site("POST", f"{REPO}/look")["commit"])["files"]
    assert first["waits"] and first["runs"] is None  # it says so where it is loaded
    [row] = site("GET", "workflow-definitions")["workflows"]
    assert row["waits"]
    hub.push("main", {"flows/path.yaml": flow(PATH, name="path"), "flows/one.yaml": ONE})
    loaded = {one["name"]: one for one in site("POST", f"{REPO}/load", commit=site("POST", f"{REPO}/look")["commit"])["files"]}
    assert (loaded["one"]["waits"], loaded["one"]["runs"]) == (False, 1)
    site("POST", f"workflow-definitions/{row['id']}/versions/1/let-run", 409)  # the editor loaded it
    site.be("admin2")("POST", f"workflow-definitions/{row['id']}/versions/1/let-run")


def test_who_may_say_where_and_who_may_load(site, world):
    assert site("GET", REPO) == {"repository": HERE, "may": False}
    site("PUT", REPO, 403, **HERE)
    site("DELETE", REPO, 403)
    site.be("viewer")("POST", f"{REPO}/look", 403)
    site.be("viewer")("POST", f"{REPO}/load", 403, commit="a" * 40)
    site.be("admin", lane="api_key")("PUT", REPO, 403, **HERE)
    assert site.be("owner")("GET", REPO)["may"]
    with world.sessions() as db:
        [action] = db.execute(text("SELECT action FROM audit_logs WHERE workspace_id = :ws AND action LIKE 'workflow_repository:%'"), {"ws": world.id}).scalars()
        assert action == "workflow_repository:set"


@pytest.mark.parametrize("wrong, says", [
    (dict(repo="acme"), "owner/name"), (dict(repo="https://github.com/acme/ops"), "owner/name"), (dict(repo="acme/ops.git"), "owner/name"), (dict(repo="acme/.."), "owner/name"),
    (dict(branch="../x"), "branch"), (dict(branch="a b"), "branch"), (dict(folder="a/../b"), "folder"), (dict(folder="a//b"), "folder")])
def test_a_place_that_cannot_be_read_is_refused(site, wrong, says):
    assert says in site.be("admin").says("PUT", REPO, 422, **{**HERE, **wrong})


def test_other_settings_stay_as_they_are(site, world):
    with world.sessions() as db:
        db.get(Workspace, world.id).settings = {"timezone": "Europe/London", **db.get(Workspace, world.id).settings}
        db.commit()
    site.be("admin")("PUT", REPO, **{**HERE, "folder": "/other/"})
    with world.sessions() as db:
        assert repository_of(db, world.id) == Repository("acme/ops", "main", "other")
        assert db.get(Workspace, world.id).settings["timezone"] == "Europe/London"
    site("DELETE", REPO)
    with world.sessions() as db:
        assert db.get(Workspace, world.id).settings == {"timezone": "Europe/London"}


@pytest.mark.parametrize("how, says", [
    ("down", "502 Bad Gateway"), ("cut off", "more files than GitHub lists"), ("no files", "no .yaml file"), ("no branch", "Branch not found"), ("not text", "not a text file")])
def test_what_github_does_not_give_is_said_and_loads_nothing(site, world, hub, how, says):
    if how == "down":
        hub.down = True
    elif how == "cut off":
        hub.more = {"truncated": True}
    elif how == "no branch":
        hub.branches.clear()
    else:
        hub.push("main", {"flows/a.yaml": b"\xff\xfe\x00"} if how == "not text" else {"README.md": "Nothing here"})
    assert says in site.says("POST", f"{REPO}/look", 502)
    assert names(world) == {}


def test_a_workspace_that_keeps_them_here_has_nothing_to_look_at(site):
    site.be("admin")("DELETE", REPO)
    assert "does not keep" in site.says("POST", f"{REPO}/look", 422)


def test_the_workspaces_own_app_reads_them_and_may_read_nothing_else(monkeypatch):
    asked, minted = [], []

    async def mint(**given):
        minted.append((given["repository"], given["permissions"]))
        return type("Token", (), {"token": "t"})()

    async def answer(method, url, token, **_):
        asked.append((method, url))
        return httpx.Response(200, json={})
    monkeypatch.setattr(native_github, "mint_installation_token", mint)
    monkeypatch.setattr(native_github, "_github_request", answer)
    app = native_github.NativeGitHubExecutor(None, None, {"app_id": 1, "private_key_pem": "k", "installation_id": 2})
    which = {"owner": "acme", "repo": "ops"}

    async def all_three():
        for action, given in ((repository.GET_BRANCH, {"branch": "release/1 0"}), (repository.GET_TREE, {"tree_sha": "a" * 40}), (repository.GET_BLOB, {"file_sha": "b" * 40})):
            assert (await app.execute(action=action, params={**which, **given}))["success"]
    asyncio.run(all_three())
    at = "https://api.github.com/repos/acme/ops"
    assert asked == [("GET", f"{at}/branches/release/1%200"), ("GET", f"{at}/git/trees/{'a' * 40}?recursive=1"), ("GET", f"{at}/git/blobs/{'b' * 40}")]
    assert minted == [("acme/ops", {"contents": "read"})] * 3


def test_a_reader_cannot_ask_for_a_merge(world, hub):
    from services.workflow_engine.checks import github
    from services.workflow_engine.checks.base import CheckFailed

    async def merge():
        async with github.reading(world.id) as ask:
            await ask(ticket_pr_merge.MERGE_PULL_REQUEST, {"owner": "acme", "repo": "ops", "pull_number": 1})
    with pytest.raises(CheckFailed, match="only by its own check"):
        asyncio.run(merge())
