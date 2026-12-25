"""CI builds an image only when the change can alter it, and builds it when unsure.

Two workflow steps decide, and each runs here as written, in bash, against a ``gh`` that
answers from files:

* ``images.yml``'s ``pick`` step, on a push to main: every published image builds. One that
  is never published (media-render, voice-tts) builds only when it changed since the last push
  whose run succeeded, so a push that replaced a waiting one, or that follows a failed run,
  loses nothing. When that range cannot be read, or is not to be trusted, every image builds.
* ``test.yml``'s ``match`` step, on a pull request: prod-image-parity builds the frontend, the
  backend or the worker only when a file of that image changed, and all three when the
  workflow itself did. Every one of its steps is gated on the image it looks at.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
SHA = "b" * 40
LAST_SUCCESS = "a" * 40
MAIN = "refs/heads/main"
PUBLISHED = {"api", "frontend", "enterprise-frontend", "workspace-worker"}
EVERY_IMAGE = PUBLISHED | {"media-render", "voice-tts"}
COMPARE_LIMIT = 300  # GitHub's compare lists at most this many files
PARITY = ("frontend", "backend", "worker")

# Each question the two steps ask has its answer in a file; a question with none fails, as
# an API error does.
_FAKE_GH = """#!/bin/bash
echo "$*" >> "$ANSWERS/calls"
case "$*" in
  *"/actions/workflows/images.yml/runs?"*) cat "$ANSWERS/last_success" ;;
  *"/compare/"*) cat "$ANSWERS/compare" ;;
  *"/pulls/"*) cat "$ANSWERS/files" ;;
  *) exit 1 ;;
esac
"""

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _step(workflow: str, step_id: str) -> dict:
    jobs = yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))["jobs"]
    return next(step for step in jobs["changes"]["steps"] if step.get("id") == step_id)


def _outputs(tmp_path: Path, step: dict, answers: dict, **env: str) -> tuple:
    """Run a step's script; its job outputs, and the questions it asked GitHub."""
    bin_dir, answers_dir, output = tmp_path / "bin", tmp_path / "answers", tmp_path / "output"
    bin_dir.mkdir()
    answers_dir.mkdir()
    for name, body in answers.items():
        (answers_dir / name).write_text(body, encoding="utf-8")
    for name, body in {"gh": _FAKE_GH, "python3": f'#!/bin/bash\nexec "{sys.executable}" "$@"\n'}.items():
        tool = bin_dir / name
        tool.write_text(body, encoding="utf-8")
        tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    # The step's own settings; the ones GitHub fills in come from the caller.
    own = {key: str(value) for key, value in step["env"].items() if "${{" not in str(value)}
    result = subprocess.run(
        ["bash", "-e", "-c", step["run"]], cwd=ROOT, capture_output=True, text=True, timeout=50,
        env={**own, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "ANSWERS": str(answers_dir),
             "GITHUB_OUTPUT": str(output), "REPO": "o/r", "PR": "7", **env})
    assert result.returncode == 0, result.stdout + result.stderr
    calls = answers_dir / "calls"
    asked = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
    return dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines()), asked


# --------------------------------------------------------------------------- images.yml, a push


def _images_built(tmp_path: Path, answers: dict, event: str = "push", ref: str = MAIN) -> tuple:
    outputs, asked = _outputs(
        tmp_path, _step("images.yml", "pick"), answers, EVENT=event, GITHUB_REF=ref, GITHUB_SHA=SHA,
        GITHUB_REPOSITORY_OWNER="o", PUBLISH="true", NO_CACHE="false", BUILD_VERSION=SHA)
    return {entry["name"] for entry in json.loads(outputs["matrix"])["include"]}, asked


def _changed(*files: str, status: str = "ahead") -> dict:
    return {"last_success": f"{LAST_SUCCESS}\n", "compare": "\n".join([status, *files]) + "\n"}


@pytest.mark.parametrize("files,unpublished", [
    (["orchestrator/main.py", "frontend/app/page.tsx"], set()),
    (["services/voice-tts/Dockerfile", "docs/x.md"], {"voice-tts"}),
    (["services/media-render/Dockerfile"], {"media-render"}),
    (["scripts/ci/image_report.py"], {"media-render", "voice-tts"}),
])
def test_a_push_to_main_builds_an_unpublished_image_only_when_it_changed(tmp_path, files, unpublished):
    built, asked = _images_built(tmp_path, _changed(*files))
    assert built == PUBLISHED | unpublished
    assert "branch=main&event=push&status=success" in asked[0], "since the last run that succeeded, not the last push"
    assert f"/compare/{LAST_SUCCESS}...{SHA}" in asked[1]


@pytest.mark.parametrize("answers", [
    pytest.param({}, id="the last success could not be read"),
    pytest.param({"last_success": "\n"}, id="no run has succeeded"),
    pytest.param({"last_success": f"{LAST_SUCCESS}\n"}, id="the compare could not be read"),
    pytest.param(_changed(status="behind"), id="an older commit run again"),
    pytest.param(_changed("docs/x.md", status="diverged"), id="a rewritten main"),
    pytest.param(_changed(*(f"docs/{n}.md" for n in range(COMPARE_LIMIT))), id="a list that may be cut short"),
])
def test_a_push_whose_changes_are_not_known_builds_every_image(tmp_path, answers):
    assert _images_built(tmp_path, answers)[0] == EVERY_IMAGE


@pytest.mark.parametrize("event,ref", [("push", "refs/tags/v1.2.3"), ("workflow_dispatch", MAIN)])
def test_a_tag_and_a_manual_run_build_every_image_and_ask_nothing(tmp_path, event, ref):
    built, asked = _images_built(tmp_path, _changed("docs/x.md"), event=event, ref=ref)
    assert built == EVERY_IMAGE and asked == []


# --------------------------------------------------------------------------- test.yml, a pull request


def _parity(tmp_path: Path, event: str, files: list) -> dict:
    outputs, _ = _outputs(tmp_path, _step("test.yml", "match"), {"files": "\n".join(files) + "\n"}, EVENT=event)
    return outputs


@pytest.mark.skipif(shutil.which("jq") is None, reason="the step reads its scope with jq")
@pytest.mark.parametrize("files,built", [
    (["frontend/Dockerfile"], {"frontend"}),
    (["orchestrator/requirements.lock"], {"backend"}),
    (["scripts/ci/image_scipy.py"], {"backend"}),
    (["services/workspace-worker/executor.py"], {"worker"}),
    (["frontend/.npmrc", "services/workspace-worker/Dockerfile"], {"frontend", "worker"}),
    ([".github/workflows/test.yml"], set(PARITY)),
    (["orchestrator/main.py", "frontend/app/page.tsx"], set()),
])
def test_a_pull_request_builds_the_parity_images_whose_files_it_changed(tmp_path, files, built):
    outputs = _parity(tmp_path, "pull_request", files)
    assert {image for image in PARITY if outputs[f"parity_{image}"] == "true"} == built
    assert outputs["prod_images"] == ("true" if built else "false"), "the job runs when any image does"


def test_a_push_to_main_builds_all_three_parity_images(tmp_path):
    outputs = _parity(tmp_path, "push", [])
    assert [outputs[name] for name in ("prod_images", *(f"parity_{image}" for image in PARITY))] == ["true"] * 4


def test_every_parity_step_is_gated_on_the_image_it_looks_at():
    """A step with no gate would look for an image the run never built."""
    jobs = yaml.safe_load((WORKFLOWS / "test.yml").read_text(encoding="utf-8"))["jobs"]
    checkout, *steps = jobs["prod-image-parity"]["steps"]
    assert "actions/checkout" in checkout["uses"] and "if" not in checkout
    gated = set()
    for step in steps:
        image = step["name"].split(" — ")[0].lower()
        assert f"needs.changes.outputs.parity_{image} == 'true'" in step["if"], step["name"]
        gated.add(image)
    assert gated == set(PARITY) and {f"parity_{image}" for image in PARITY} <= set(jobs["changes"]["outputs"])
