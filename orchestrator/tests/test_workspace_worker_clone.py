"""A repository clone is recorded as what it was, and leaves a whole repository or none."""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest
import yaml

from tests.helpers_workspace_worker import task_runner

WORKER_DIR = Path(__file__).resolve().parents[2] / "services" / "workspace-worker"
IDENTITY = {"GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "t@example.com"}


def _git(*args: str, cwd: Path) -> None:
    env = {"PATH": os.environ["PATH"], "HOME": str(cwd), "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": os.devnull, **IDENTITY}
    subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True)


@pytest.fixture
def remote(monkeypatch, tmp_path) -> Path:
    """A repository to clone, called app."""
    monkeypatch.delenv("SANDBOX_RUNNER_URL", raising=False)
    source = tmp_path / "remotes" / "app"
    source.mkdir(parents=True)
    _git("init", "-b", "main", cwd=source)
    (source / "README.md").write_text("hello\n")
    _git("add", "README.md", cwd=source)
    _git("commit", "-m", "first", cwd=source)
    return source


@pytest.fixture
def executor(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "path", [str(WORKER_DIR), *sys.path])
    from executor import WorkspaceToolExecutor
    from workspace_manager import WorkspaceManager

    ws = WorkspaceManager(str(uuid.uuid4()), str(tmp_path / "volume"))
    ws.ensure_workspace_exists()
    return WorkspaceToolExecutor(ws)


async def _run_clone(worker, repo: str) -> tuple[dict, dict]:
    """The last status and the stored result of a queued clone of ``repo``."""
    await worker._execute_task({"task_id": "task-clone", "workspace_id": str(uuid.uuid4()),
                                "steps": [{"action": "git_clone", "repo": repo}]})
    (stored,) = worker._redis.results.values()
    return worker._redis.statuses[-1], stored


@pytest.mark.asyncio
async def test_a_clone_git_refused_fails_its_task(monkeypatch, tmp_path, remote):
    worker = task_runner(monkeypatch, tmp_path / "volume")

    status, stored = await _run_clone(worker, str(remote.parent / "missing"))

    assert status["status"] == stored["status"] == "failed"
    assert "does not exist" in status["error"] and stored["error"] == status["error"]
    assert stored["result"]["repos_cached"] == [] and stored["result"]["steps"][0]["result"]["exit_code"] == 128
    events = [(event["event_type"], event["data"].get("status")) for event in worker._redis.events]
    assert events[-2:] == [("error", None), ("status_changed", "failed")]


@pytest.mark.asyncio
async def test_a_clone_that_worked_completes_its_task(monkeypatch, tmp_path, remote):
    worker = task_runner(monkeypatch, tmp_path / "volume")

    status, stored = await _run_clone(worker, str(remote))

    assert status["status"] == stored["status"] == "completed" and "error" not in stored
    assert stored["result"]["repos_cached"] == ["app"]


def test_a_steps_text_is_kept_without_the_login_in_an_address(monkeypatch):
    monkeypatch.setattr(sys, "path", [str(WORKER_DIR), *sys.path])
    from git_step_outcome import git_failure, recordable

    said = "fatal: unable to access 'https://user:p@ss@git.example.com/acme/app.git/': 403"
    result = {"exit_code": 128, "stdout": "", "stderr": said}
    kept = recordable("git_clone", result)

    assert kept["stderr"] == "fatal: unable to access 'https://git.example.com/acme/app.git/': 403"
    assert result["stderr"] == said                       # the step's own result is not changed
    assert git_failure("git_clone", kept) == kept["stderr"]
    assert git_failure("git_pull", {"error": "Repo not cached"}) == "Repo not cached"
    assert git_failure("git_clone", {"exit_code": 0}) is None
    assert git_failure("shell", {"exit_code": 1, "stderr": "tests failed"}) is None


@pytest.mark.asyncio
async def test_a_clone_cut_short_leaves_nothing_for_the_next_one_to_pull(monkeypatch, executor, remote):
    repos, tasks = executor.ws.root / "repos", executor.ws.root / "tasks"
    during = []

    async def cut_short(command, **_):
        (Path(shlex.split(command)[-1]) / ".git").mkdir(parents=True)
        during.append(list(repos.iterdir()))
        return {"exit_code": -1, "stdout": "", "stderr": "Command timed out after 300s", "timed_out": True}

    with monkeypatch.context() as patched:
        patched.setattr(executor, "execute_command", cut_short)
        first = await executor._git_clone(str(remote))
    assert first["exit_code"] == -1 and during == [[]]    # a killed worker would leave repos/ empty too
    assert list(repos.iterdir()) == [] and list(tasks.iterdir()) == []

    second = await executor._git_clone(str(remote))

    assert (second["exit_code"], second["repo_path"], second["cached"]) == (0, "repos/app", False)
    assert (repos / "app" / "README.md").read_text() == "hello\n"
    assert str(repos / "app") in second["stderr"] and list(tasks.iterdir()) == []


@pytest.mark.asyncio
async def test_a_killed_workers_unfinished_clone_is_removed_and_a_running_one_kept(executor, remote):
    tasks = executor.ws.root / "tasks"
    for name in (".clone-abandoned", ".clone-running", "task_other"):
        (tasks / name).mkdir()
    long_ago = time.time() - 7200
    for name in (".clone-abandoned", "task_other"):
        os.utime(tasks / name, (long_ago, long_ago))

    assert (await executor._git_clone(str(remote)))["exit_code"] == 0

    assert sorted(folder.name for folder in tasks.iterdir()) == [".clone-running", "task_other"]


@pytest.mark.asyncio
async def test_a_second_clone_brings_the_repository_up_to_date(executor, remote):
    assert (await executor._git_clone(str(remote), "main"))["exit_code"] == 0
    (remote / "second.txt").write_text("second\n")
    _git("add", "second.txt", cwd=remote)
    _git("commit", "-m", "second", cwd=remote)

    again = await executor._git_clone(str(remote), "main")

    assert (again["exit_code"], again["repo_path"], again["cached"]) == (0, "repos/app", True), again
    assert (executor.ws.root / "repos" / "app" / "second.txt").exists()


@pytest.mark.asyncio
async def test_a_second_clone_at_a_tag_is_not_a_failure(executor, remote):
    _git("tag", "v1", cwd=remote)
    assert (await executor._git_clone(str(remote), "v1"))["exit_code"] == 0

    same_tag = await executor._git_clone(str(remote), "v1")
    no_branch = await executor._git_clone(str(remote))
    no_such_tag = await executor._git_clone(str(remote), "v9")
    plain_pull = await executor._git_pull("app")

    assert (same_tag["exit_code"], same_tag["cached"]) == (0, True), same_tag
    assert no_branch["exit_code"] == 0 and "nothing to pull" in no_branch["stderr"]
    assert no_such_tag["exit_code"] != 0 and "v9" in no_such_tag["stderr"]
    assert plain_pull["exit_code"] != 0      # asked to pull, with no branch to pull


@pytest.mark.parametrize("asked, recorded", [
    ("https://bot:new-token@git.example.com/acme/app.git", "https://bot:new-token@git.example.com/acme/app.git"),
    ("https://git.example.com/acme/app.git", "https://bot:old-token@git.example.com/acme/app"),
    ("https://bot:new-token@git.example.com/other/app.git", "https://bot:old-token@git.example.com/acme/app"),
])
@pytest.mark.asyncio
async def test_a_second_clone_pulls_with_the_login_it_was_given(monkeypatch, executor, remote, asked, recorded):
    assert (await executor._git_clone(str(remote)))["exit_code"] == 0
    checkout = executor.ws.root / "repos" / "app"
    _git("remote", "set-url", "origin", "https://bot:old-token@git.example.com/acme/app", cwd=checkout)
    ran, at_pull, run = [], [], executor.execute_command

    async def no_network(command, **kwargs):
        ran.append(command)
        if command != "git pull":
            return await run(command, **kwargs)
        at_pull.append((checkout / ".git" / "config").read_text())
        return {"exit_code": 0, "stdout": "", "stderr": ""}

    monkeypatch.setattr(executor, "execute_command", no_network)

    assert (await executor._git_clone(asked))["exit_code"] == 0

    (config,) = at_pull
    assert f"url = {recorded}\n" in config
    assert not any("token" in command for command in ran)


def test_compose_gives_a_stopping_worker_a_minute_to_finish_a_queued_clone():
    """The worker waits for the tasks it took from the queues; by default Docker kills it after 10 seconds."""
    compose = yaml.safe_load((WORKER_DIR.parents[1] / "docker-compose.yml").read_text(encoding="utf-8"))
    assert compose["services"]["workspace-worker"]["stop_grace_period"] == "1m"
