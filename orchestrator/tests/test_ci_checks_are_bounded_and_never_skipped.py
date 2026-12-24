"""CI's checks end in minutes, do not run twice for one commit, and the required ones always run.

* Every job of every workflow has a time limit, so a step that hangs gives its runner back
  long before GitHub's six hours.
* The light checks (malware-scan, dco, import-linter, check-shopify-isolation) drop an older
  run when a pull request gets a newer push, and never a run on a branch: each of those has a
  group of its own.
* malware-scan reads a pull request's commit once, not once more for the push behind it.
* A required check runs on every pull request, whatever it changes and whatever its base:
  GitHub counts a skipped required job as passed.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
LIGHT = ["malware-scan.yml", "dco.yml", "import-linter.yml", "check-shopify-isolation.yml"]
# CONTRIBUTING.md, "Pull request process": the workflow and the job behind each required check.
REQUIRED = [("malware-scan.yml", "scan"), ("dco.yml", "dco"), ("import-linter.yml", "import-linter"),
            ("gitleaks.yml", "scan"), ("test.yml", "orchestrator-tests")]


def _workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _triggers(name: str) -> dict:
    data = _workflow(name)
    return data.get("on", data.get(True))  # PyYAML reads the bare `on:` key as True


def test_every_job_has_a_time_limit():
    unlimited = [f"{path.name}: {name}" for path in sorted(WORKFLOWS.glob("*.yml"))
                 for name, job in _workflow(path.name)["jobs"].items() if "timeout-minutes" not in job]
    assert unlimited == []


@pytest.mark.parametrize("name", LIGHT)
def test_a_newer_push_replaces_only_the_same_pull_requests_run(name):
    concurrency = _workflow(name)["concurrency"]
    assert "github.event.pull_request.number" in concurrency["group"]
    if "push" in _triggers(name):
        assert "|| github.run_id" in concurrency["group"], "a run on a branch waits for no other and is never dropped"
        assert concurrency["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"


def test_malware_scan_runs_on_pushes_to_main_and_release_branches_only():
    assert _triggers("malware-scan.yml")["push"] == {"branches": ["main", "release/**"]}


@pytest.mark.parametrize("name,job", REQUIRED)
def test_a_required_check_runs_on_every_pull_request(name, job):
    pull_request = _triggers(name)["pull_request"] or {}
    assert not {"paths", "paths-ignore", "branches", "branches-ignore"} & set(pull_request)
    assert _workflow(name)["jobs"][job].get("if", "${{ !cancelled() }}") == "${{ !cancelled() }}"
