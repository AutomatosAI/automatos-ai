"""Before a playbook step of the install's own workspace uses git, its checkout of the platform's repository gets the
push credentials and a clean ``main``. A step that works in another repository is left alone: its remote and its
unsaved work are its own."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from services import install_checkout

OWNER, REPO = "example-org", "platform"


@pytest.fixture
def ran(monkeypatch):
    """The commands sent to the workspace, which is the install's own."""
    commands = []

    class _Client:
        def __init__(self, workspace_id):
            self.workspace_id = workspace_id

        async def exec_command(self, command, timeout):
            commands.append(command)
            return {"exit_code": 0}

    monkeypatch.setattr(install_checkout, "config", SimpleNamespace(
        GITHUB_PAT="placeholder", GITHUB_REPO_OWNER=OWNER, GITHUB_REPO_NAME=REPO))
    monkeypatch.setattr(install_checkout, "is_install_workspace", lambda workspace_id: True)
    monkeypatch.setattr(install_checkout, "WorkspaceClient", _Client)
    return commands


def _refresh(pre_exec):
    asyncio.run(install_checkout.refresh_install_checkout("ws-1", pre_exec, 1))


@pytest.mark.parametrize("pre_exec", [
    "cd repos/other && git pull",
    f"cd repos/{REPO}-notes && git pull",
    f"cd repos/{REPO}/../other && git pull",
])
def test_a_step_in_another_repository_is_left_alone(ran, pre_exec):
    _refresh(pre_exec)
    assert ran == []


@pytest.mark.parametrize("pre_exec, folder", [
    ("git pull", f"repos/{REPO}"),
    (f"cd repos/{REPO} && git pull", f"repos/{REPO}"),
    (f"cd repos/{REPO}/ && git pull", f"repos/{REPO}"),
    (f"cd repos/{REPO}; git pull", f"repos/{REPO}"),
    (f"cd repos/{REPO}/frontend && git pull", f"repos/{REPO}/frontend"),
])
def test_a_step_in_the_platforms_repository_gets_its_remote_and_a_clean_main(ran, pre_exec, folder):
    _refresh(pre_exec)
    remote, reset = ran
    assert remote.startswith(f"cd {folder} && git remote set-url origin ")
    assert remote.endswith(f"@github.com/{OWNER}/{REPO}.git")
    assert reset.startswith(f"cd {folder} && ")


def test_nothing_is_cleaned_when_the_folder_is_not_there(ran):
    """Every command of the reset waits for the one before it, so a ``cd`` that fails ends it."""
    _refresh("git pull")
    assert "git clean" in ran[1] and ";" not in ran[1] and "||" not in ran[1]
