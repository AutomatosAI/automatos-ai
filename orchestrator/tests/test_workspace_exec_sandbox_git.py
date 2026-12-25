"""Git on the sandbox-runner path: network halves on the worker, never against the
container's repository.

The container has no network and no deploy key, so clone, fetch, pull and push run
on the worker against a worker-owned bare mirror, and objects move between the
mirror and the container's checkout as bundle files. Host-side git never opens the
workspace (whose .git config, hooks and objects the container controls), runs with
code-running config overridden, and takes container files only as regular files.
"""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

_WORKER_DIR = Path(__file__).resolve().parents[2] / "services" / "workspace-worker"
_WORKER_MODULES = ("worker_config", "command_policy", "sandbox_client", "sandbox_git_host", "sandbox_git_remote",
                   "sandbox_git", "executor", "workspace_manager", "url_guard")
_IDENTITY = {"GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "t@example.com",
             "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "t@example.com"}


def _worker(monkeypatch) -> SimpleNamespace:
    monkeypatch.setattr(sys, "path", [str(_WORKER_DIR), *sys.path])
    for name in _WORKER_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setenv("SANDBOX_RUNNER_URL", "http://runner")
    import executor
    import sandbox_git
    import sandbox_git_host
    import sandbox_git_remote
    import workspace_manager

    return SimpleNamespace(executor=executor, git=sandbox_git, host=sandbox_git_host, remote=sandbox_git_remote,
                           wm=workspace_manager)


async def _any_host(url: str) -> None:
    """The test remote is a local path, which has no host to check."""


def _git(*args: str, cwd: Path) -> str:
    env = {"PATH": os.environ["PATH"], "HOME": str(cwd), "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": os.devnull, **_IDENTITY}
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout


class _LocalBox:
    """Stands in for the workspace container: runs argv in the workspace directory,
    with ``/workspace`` meaning that directory."""

    def __init__(self, ws) -> None:
        self.ws = ws
        self.root = str(ws.root.resolve())

    async def run_argv(self, workspace_id: str, argv: List[str], *, cwd: Optional[str] = None,
                       timeout: int = 120, prepare: Any = None) -> Dict[str, Any]:
        if prepare is not None:
            prepare()
        real = [self.root + a[len("/workspace"):] if a.startswith("/workspace") else a for a in argv]
        env = {"PATH": os.environ["PATH"], "HOME": self.root, "GIT_CONFIG_NOSYSTEM": "1",
               "GIT_CONFIG_GLOBAL": os.devnull, **_IDENTITY}
        proc = subprocess.run(real, cwd=Path(self.root) / (cwd or "."), env=env, capture_output=True, text=True)
        return {"exit_code": proc.returncode, "stdout": proc.stdout.replace(self.root, "/workspace"),
                "stderr": proc.stderr, "duration_ms": 1, "truncated": False}


@pytest.fixture
def remote(tmp_path) -> Path:
    bare = tmp_path / "remote.git"
    _git("init", "--bare", "-b", "main", str(bare), cwd=tmp_path)
    seed = tmp_path / "seed"
    _git("clone", str(bare), str(seed), cwd=tmp_path)
    (seed / "README.md").write_text("hello\n")
    _git("add", "README.md", cwd=seed)
    _git("commit", "-m", "first", cwd=seed)
    _git("push", "origin", "HEAD:main", cwd=seed)
    return bare


@pytest.mark.asyncio
async def test_clone_push_and_pull_go_through_the_mirror_and_never_open_the_workspace(monkeypatch, tmp_path, remote):
    mods = _worker(monkeypatch)
    monkeypatch.setattr(mods.git, "validate_remote_url", lambda url: url)  # the test remote is a local path
    monkeypatch.setattr(mods.git, "guard_remote", _any_host)
    monkeypatch.setattr(mods.host, "_HARDENING", (*mods.host._HARDENING, "protocol.file.allow=always"))
    host_calls: List[List[str]] = []
    real_run = mods.git.run_host_git

    async def spy(ws, args, **kw):
        host_calls.append(list(args))
        return await real_run(ws, args, **kw)

    monkeypatch.setattr(mods.git, "run_host_git", spy)
    ws = mods.wm.WorkspaceManager(str(uuid.uuid4()), str(tmp_path / "volume"))
    ws.ensure_workspace_exists()
    box = _LocalBox(ws)
    ex = mods.executor.WorkspaceToolExecutor(ws, sandbox_client=box)

    cloned = await ex._git_clone(str(remote))
    assert cloned["exit_code"] == 0, cloned
    checkout = ws.root / "repos" / "remote"
    assert (checkout / "README.md").read_text() == "hello\n" and cloned["repo_path"] == "repos/remote"

    (checkout / "work.txt").write_text("from the sandbox\n")
    _git("add", "work.txt", cwd=checkout)
    _git("commit", "-m", "sandbox work", cwd=checkout)
    pushed = await mods.git.SandboxGit(ws, box).push("repos/remote", "-u origin main")
    assert pushed["exit_code"] == 0, pushed
    assert "sandbox work" in _git("--git-dir", str(remote), "log", "--format=%s", "main", cwd=tmp_path)

    seed = tmp_path / "seed"
    _git("pull", "origin", "main", cwd=seed)
    (seed / "upstream.txt").write_text("upstream\n")
    _git("add", "upstream.txt", cwd=seed)
    _git("commit", "-m", "upstream", cwd=seed)
    _git("push", "origin", "HEAD:main", cwd=seed)
    pulled = await ex._git_pull("remote")
    assert pulled["exit_code"] == 0, pulled
    assert (checkout / "upstream.txt").exists()

    workspace = str(ws.root.resolve())
    assert host_calls and not any(str(a).startswith(workspace) for call in host_calls for a in call)
    assert not list(ws.root.glob(".automatos-git-*"))  # every handed-over bundle is removed


@pytest.mark.asyncio
async def test_nothing_new_to_push_is_up_to_date(monkeypatch, tmp_path, remote):
    mods = _worker(monkeypatch)
    monkeypatch.setattr(mods.git, "validate_remote_url", lambda url: url)
    monkeypatch.setattr(mods.git, "guard_remote", _any_host)
    monkeypatch.setattr(mods.host, "_HARDENING", (*mods.host._HARDENING, "protocol.file.allow=always"))
    ws = mods.wm.WorkspaceManager(str(uuid.uuid4()), str(tmp_path / "volume"))
    ws.ensure_workspace_exists()
    box = _LocalBox(ws)
    assert (await mods.executor.WorkspaceToolExecutor(ws, sandbox_client=box)._git_clone(str(remote)))["exit_code"] == 0

    pushed = await mods.git.SandboxGit(ws, box).push("repos/remote", "")

    assert pushed == {"exit_code": 0, "stdout": "", "stderr": "Everything up-to-date\n"}


def test_host_side_git_overrides_code_running_config_and_inherits_nothing(monkeypatch, tmp_path):
    mods = _worker(monkeypatch)
    monkeypatch.setenv("GIT_DIR", "/elsewhere")
    ws = mods.wm.WorkspaceManager(str(uuid.uuid4()), str(tmp_path))

    argv = mods.host.hardened_git_argv(["fetch", "origin"])
    env = mods.host.hardened_git_env(ws)

    pairs = {argv[i + 1] for i, a in enumerate(argv) if a == "-c"}
    for setting in ("core.hooksPath=/dev/null", "core.fsmonitor=false", "credential.helper=",
                    "protocol.allow=never", "submodule.recurse=false", "core.askPass="):
        assert setting in pairs
    assert "protocol.file.allow=always" not in pairs
    assert "protocol.file.allow=always" in mods.host.hardened_git_argv(["clone"], allow_local=True)
    assert env["GIT_CONFIG_NOSYSTEM"] == "1" and env["GIT_CONFIG_GLOBAL"] == os.devnull
    assert env["HOME"] == str(ws.private_root) and env["GIT_TERMINAL_PROMPT"] == "0"
    assert "GIT_DIR" not in env


@pytest.mark.parametrize("operation,args,expected", [
    ("push", "-u origin feature/x", ("feature/x", True)),
    ("push", "origin HEAD", (None, False)),
    ("push", "", (None, False)),
    ("pull", "origin main", ("main", False)),
    ("fetch", "origin", (None, False)),
])
def test_reduced_git_forms_are_parsed(monkeypatch, operation, args, expected):
    mods = _worker(monkeypatch)
    assert mods.git.parse_remote_args(operation, args) == expected


@pytest.mark.parametrize("operation,args", [
    ("push", "origin a:b"), ("push", "--force"), ("push", "upstream main"),
    ("fetch", "origin main"), ("pull", "--rebase"),
])
def test_other_git_forms_are_refused_with_the_supported_form(monkeypatch, operation, args):
    mods = _worker(monkeypatch)
    with pytest.raises(mods.host.GitTransferError, match="this form is supported"):
        mods.git.parse_remote_args(operation, args)


@pytest.mark.parametrize("url,ok", [
    ("https://github.com/acme/app.git", True), ("git@github.com:acme/app.git", True),
    ("ssh://git@git.example.com/acme/app.git", True), ("/srv/repos/app", False),
    ("file:///srv/repos/app", False), ("ext::sh -c touch% /tmp/x", False), ("-oProxyCommand=x", False),
])
def test_only_https_and_ssh_remotes_are_used(monkeypatch, url, ok):
    mods = _worker(monkeypatch)
    if ok:
        assert mods.git.validate_remote_url(url) == url
    else:
        with pytest.raises(mods.host.GitTransferError):
            mods.git.validate_remote_url(url)


def test_a_bundle_handed_over_as_a_symlink_or_too_large_is_refused(monkeypatch, tmp_path):
    mods = _worker(monkeypatch)
    ws = mods.wm.WorkspaceManager(str(uuid.uuid4()), str(tmp_path))
    ws.ensure_workspace_exists()
    secret = tmp_path / "other-tenant-file"
    secret.write_text("not yours")
    (ws.root / ".automatos-git-link.bundle").symlink_to(secret)
    with pytest.raises(mods.host.GitTransferError):
        mods.host.take_bundle(ws, ".automatos-git-link.bundle")

    monkeypatch.setenv("SANDBOX_GIT_TRANSFER_MAX_BYTES", "10")
    (ws.root / ".automatos-git-big.bundle").write_bytes(b"x" * 100)
    with pytest.raises(mods.host.GitTransferError):
        mods.host.take_bundle(ws, ".automatos-git-big.bundle")


def test_a_clone_is_never_moved_through_a_planted_repos_symlink(monkeypatch, tmp_path):
    mods = _worker(monkeypatch)
    ws = mods.wm.WorkspaceManager(str(uuid.uuid4()), str(tmp_path))
    ws.ensure_workspace_exists()
    other = tmp_path / "other-tenant-repos"
    other.mkdir()
    (ws.root / "repos").rmdir()
    (ws.root / "repos").symlink_to(other)
    work = tmp_path / "work"
    work.mkdir()

    with pytest.raises(mods.host.GitTransferError):
        mods.host.move_into_repos(ws, work, "app")
    assert list(other.iterdir()) == [] and work.exists()


async def _cloned(mods, monkeypatch, tmp_path, remote):
    monkeypatch.setattr(mods.git, "validate_remote_url", lambda url: url)
    monkeypatch.setattr(mods.git, "guard_remote", _any_host)
    monkeypatch.setattr(mods.host, "_HARDENING", (*mods.host._HARDENING, "protocol.file.allow=always"))
    ws = mods.wm.WorkspaceManager(str(uuid.uuid4()), str(tmp_path / "volume"))
    ws.ensure_workspace_exists()
    box = _LocalBox(ws)
    assert (await mods.executor.WorkspaceToolExecutor(ws, sandbox_client=box)._git_clone(str(remote)))["exit_code"] == 0
    return ws, box


@pytest.mark.asyncio
async def test_push_and_fetch_use_the_url_recorded_at_clone_not_the_containers(monkeypatch, tmp_path, remote):
    """The container can rewrite its origin; the worker never connects to it."""
    mods = _worker(monkeypatch)
    ws, box = await _cloned(mods, monkeypatch, tmp_path, remote)
    checkout = ws.root / "repos" / "remote"
    _git("remote", "set-url", "origin", "https://169.254.169.254/latest/meta-data", cwd=checkout)
    (checkout / "work.txt").write_text("from the sandbox\n")
    _git("add", "work.txt", cwd=checkout)
    _git("commit", "-m", "sandbox work", cwd=checkout)
    host_calls: List[List[str]] = []
    real_run = mods.git.run_host_git

    async def spy(ws_, args, **kw):
        host_calls.append(list(args))
        return await real_run(ws_, args, **kw)

    monkeypatch.setattr(mods.git, "run_host_git", spy)

    assert (await mods.git.SandboxGit(ws, box).push("repos/remote", "origin main"))["exit_code"] == 0
    assert (await mods.git.SandboxGit(ws, box).fetch("repos/remote"))["exit_code"] == 0
    assert "sandbox work" in _git("--git-dir", str(remote), "log", "--format=%s", "main", cwd=tmp_path)
    assert host_calls and not any("169.254" in str(a) for call in host_calls for a in call)


@pytest.mark.asyncio
async def test_a_branch_moved_onto_commits_the_remote_already_has_is_pushed(monkeypatch, tmp_path, remote):
    """Nothing to bundle is not nothing to push: the remote's own branch may be behind, or missing."""
    mods = _worker(monkeypatch)
    ws, box = await _cloned(mods, monkeypatch, tmp_path, remote)
    checkout = ws.root / "repos" / "remote"
    _git("checkout", "-b", "feature", cwd=checkout)
    (checkout / "feature.txt").write_text("feature\n")
    _git("add", "feature.txt", cwd=checkout)
    _git("commit", "-m", "feature work", cwd=checkout)
    git = mods.git.SandboxGit(ws, box)
    assert (await git.push("repos/remote", "origin feature"))["exit_code"] == 0
    feature = _git("rev-parse", "feature", cwd=checkout)

    _git("checkout", "main", cwd=checkout)
    _git("merge", "--ff-only", "feature", cwd=checkout)
    merged = await git.push("repos/remote", "origin main")
    _git("branch", "release", "feature", cwd=checkout)
    made = await git.push("repos/remote", "-u origin release")
    again = await git.push("repos/remote", "origin release")

    assert merged["exit_code"] == 0 and made["exit_code"] == 0, (merged, made)
    for branch in ("main", "release"):
        assert _git("--git-dir", str(remote), "rev-parse", branch, cwd=tmp_path) == feature
        assert _git("rev-parse", f"refs/remotes/origin/{branch}", cwd=checkout) == feature
    assert _git("rev-parse", "--abbrev-ref", "release@{upstream}", cwd=checkout).strip() == "origin/release"
    assert again["stderr"] == "Everything up-to-date\n"


@pytest.mark.asyncio
async def test_a_branch_behind_the_remotes_is_refused_not_forced(monkeypatch, tmp_path, remote):
    mods = _worker(monkeypatch)
    ws, box = await _cloned(mods, monkeypatch, tmp_path, remote)
    checkout = ws.root / "repos" / "remote"
    (checkout / "second.txt").write_text("second\n")
    _git("add", "second.txt", cwd=checkout)
    _git("commit", "-m", "second", cwd=checkout)
    git = mods.git.SandboxGit(ws, box)
    assert (await git.push("repos/remote", "origin main"))["exit_code"] == 0
    kept = _git("--git-dir", str(remote), "rev-parse", "main", cwd=tmp_path)
    _git("reset", "--hard", "HEAD~1", cwd=checkout)

    refused = await git.push("repos/remote", "origin main")

    assert refused["exit_code"] != 0 and "rejected" in refused["stderr"]
    assert _git("--git-dir", str(remote), "rev-parse", "main", cwd=tmp_path) == kept


@pytest.mark.asyncio
async def test_a_second_clone_at_a_tag_is_not_a_failure(monkeypatch, tmp_path, remote):
    mods = _worker(monkeypatch)
    ws, box = await _cloned(mods, monkeypatch, tmp_path, remote)
    _git("--git-dir", str(remote), "tag", "v1", "main", cwd=tmp_path)
    ex = mods.executor.WorkspaceToolExecutor(ws, sandbox_client=box)

    at_tag = await ex._git_clone(str(remote), "v1")
    no_branch = await ex._git_clone(str(remote))
    no_such_tag = await ex._git_clone(str(remote), "v9")
    plain_pull = await ex._git_pull("remote")

    assert (at_tag["exit_code"], at_tag["cached"], no_branch["exit_code"]) == (0, True, 0), (at_tag, no_branch)
    assert no_such_tag["exit_code"] != 0 and plain_pull["exit_code"] != 0


@pytest.mark.parametrize("asked, recorded", [
    ("https://bot:new-token@git.example.com/acme/app.git", "https://bot:new-token@git.example.com/acme/app.git"),
    ("https://bot:new-token@git.example.com/other/app.git", "https://bot:old-token@git.example.com/acme/app"),
])
@pytest.mark.asyncio
async def test_a_second_clone_fetches_with_the_login_it_was_given(monkeypatch, tmp_path, remote, asked, recorded):
    mods = _worker(monkeypatch)
    ws, box = await _cloned(mods, monkeypatch, tmp_path, remote)
    mirror = mods.host.mirror_path(ws, "repos__remote")
    _git("--git-dir", str(mirror), "remote", "set-url", "origin",
         "https://bot:old-token@git.example.com/acme/app", cwd=tmp_path)
    checked, real_run = [], mods.git.run_host_git

    async def public(url: str) -> None:
        checked.append(url)

    async def no_network(ws_, args, **kw):
        if "--prune" in args:
            return {"exit_code": 0, "stdout": "", "stderr": ""}
        return await real_run(ws_, args, **kw)

    monkeypatch.setattr(mods.git, "guard_remote", public)
    monkeypatch.setattr(mods.git, "run_host_git", no_network)

    pulled = await mods.git.SandboxGit(ws, box).pull("repos/remote", None, asked)

    assert pulled["exit_code"] == 0, pulled
    assert _git("--git-dir", str(mirror), "remote", "get-url", "origin", cwd=tmp_path).strip() == recorded
    assert checked == [recorded]


@pytest.mark.asyncio
async def test_a_repository_not_cloned_through_the_worker_is_refused(monkeypatch, tmp_path, remote):
    mods = _worker(monkeypatch)
    ws, box = await _cloned(mods, monkeypatch, tmp_path, remote)
    own = ws.root / "repos" / "own"
    own.mkdir()
    _git("init", "-b", "main", cwd=own)
    _git("remote", "add", "origin", str(remote), cwd=own)

    fetched = await mods.git.SandboxGit(ws, box).fetch("repos/own")

    assert fetched["exit_code"] == 1 and "not cloned through the workspace" in fetched["stderr"]
    assert not mods.host.mirror_path(ws, "repos__own").exists()  # nothing was fetched for it


@pytest.mark.parametrize("host,port,allow,edition,refused", [
    ("127.0.0.1", 443, "", "enterprise", True),
    ("169.254.169.254", 443, "", "enterprise", True),
    ("10.0.0.5", 443, "", "enterprise", True),
    ("10.0.0.5", 443, "git_proxy=10.0.0.5:443", "enterprise", False),
    ("10.0.0.5", 443, "git_proxy=10.0.0.5:443", "saas", True),
    ("10.0.0.5", 22, "git_proxy=10.0.0.5:443", "enterprise", True),
    ("10.0.0.5", 443, "partner=10.0.0.5:443", "enterprise", True),
    ("127.0.0.1", 443, "git_proxy=127.0.0.1:443", "enterprise", True),
    ("93.184.216.34", 443, "", "saas", False),
])
def test_a_clone_host_must_be_public_or_a_listed_private_git_server(monkeypatch, host, port, allow, edition, refused):
    mods = _worker(monkeypatch)
    monkeypatch.setenv("AUTH_EDITION", edition)
    monkeypatch.delenv("RAILWAY_ENVIRONMENT", raising=False)
    monkeypatch.setenv("OUTBOUND_PRIVATE_ALLOW", allow)

    assert (mods.remote.refusal_for(host, port) is not None) is refused


@pytest.mark.parametrize("url,expected", [
    ("https://git.example.com/acme/app.git", ("git.example.com", 443)),
    ("https://git.example.com:8443/acme/app.git", ("git.example.com", 8443)),
    ("ssh://git@git.example.com:2222/acme/app.git", ("git.example.com", 2222)),
    ("git@git.example.com:acme/app.git", ("git.example.com", 22)),
])
def test_the_host_a_remote_connects_to(monkeypatch, url, expected):
    assert _worker(monkeypatch).remote.remote_host_port(url) == expected


@pytest.mark.asyncio
async def test_a_clone_of_an_internal_address_never_reaches_git(monkeypatch, tmp_path):
    mods = _worker(monkeypatch)
    calls: List[List[str]] = []

    async def no_git(ws_, args, **kw):
        calls.append(list(args))
        return {"exit_code": 0, "stdout": "", "stderr": ""}

    monkeypatch.setattr(mods.git, "run_host_git", no_git)
    ws = mods.wm.WorkspaceManager(str(uuid.uuid4()), str(tmp_path / "volume"))
    ws.ensure_workspace_exists()

    cloned = await mods.git.SandboxGit(ws, _LocalBox(ws)).clone("https://127.0.0.1/acme/app.git", None, "app")

    assert cloned["exit_code"] == 1 and "refused" in cloned["stderr"] and calls == []


@pytest.mark.asyncio
async def test_fetch_and_push_check_the_recorded_remote_again(monkeypatch, tmp_path, remote):
    """A name checked at clone time may resolve to an internal address later."""
    mods = _worker(monkeypatch)
    ws, box = await _cloned(mods, monkeypatch, tmp_path, remote)
    checked: List[str] = []

    async def now_internal(url: str) -> None:
        checked.append(url)
        raise mods.host.GitTransferError("With command isolation on, this git remote is refused: internal.")

    monkeypatch.setattr(mods.git, "guard_remote", now_internal)

    fetched = await mods.git.SandboxGit(ws, box).fetch("repos/remote")
    pushed = await mods.git.SandboxGit(ws, box).push("repos/remote", "")

    assert fetched["exit_code"] == 1 and "refused" in fetched["stderr"]
    assert pushed["exit_code"] == 1 and "refused" in pushed["stderr"]
    assert checked == [str(remote), str(remote)]


def test_host_side_git_follows_no_redirect(monkeypatch):
    argv = _worker(monkeypatch).host.hardened_git_argv(["fetch", "origin"])
    assert "http.followRedirects=false" in argv
