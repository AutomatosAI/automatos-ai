"""Issue #1658: every setup-buildx-action step pins buildx and BuildKit by digest.

Static checks across ``.github/workflows/*.y*ml``:

* every ``docker/setup-buildx-action@`` step uses ``docker-container`` (the default) and
  pins an exact ``version: vX.Y.Z`` at or above ``METADATA_FILE_BUILDX``;
* every step pins ``image=moby/buildkit:vX.Y.Z@sha256:<64hex>`` in ``driver-opts``;
* steps that talk to the job's local ``registry:2`` service preserve ``network=host``;
* every workflow pins the same buildx version and BuildKit image digest.

Pure file reads: no Docker, no network.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
_BUILDX_VERSION_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
_BUILDKIT_IMAGE_RE = re.compile(r"^image=moby/buildkit:v\d+\.\d+\.\d+@sha256:[0-9a-f]{64}$")


def _min_buildx_version() -> tuple[int, int, int]:
    name = "release_digests"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "ci" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.METADATA_FILE_BUILDX


MIN_BUILDX_VERSION = _min_buildx_version()


def _setup_buildx_steps() -> list[tuple[str, str, dict]]:
    found: list[tuple[str, str, dict]] = []
    for path in sorted(WORKFLOWS.glob("*.y*ml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job_name, job in ((data or {}).get("jobs") or {}).items():
            for step in job.get("steps") or []:
                if (step.get("uses") or "").startswith("docker/setup-buildx-action@"):
                    found.append((path.name, job_name, step))
    return found


def _driver_opts(step: dict) -> list[str]:
    raw = (step.get("with") or {}).get("driver-opts", "")
    assert isinstance(raw, str), f"driver-opts must be a string, got {type(raw).__name__}"
    return [line.strip() for line in raw.splitlines() if line.strip()]


def test_every_setup_buildx_step_pins_version_and_buildkit_digest():
    steps = _setup_buildx_steps()
    assert len(steps) >= 8, f"expected at least 8 setup-buildx-action steps, found {len(steps)}"

    versions: set[str] = set()
    images: set[str] = set()
    for workflow, job, step in steps:
        label = f"{workflow}:{job}"
        inputs = step.get("with") or {}
        assert inputs.get("driver", "docker-container") == "docker-container", (
            f"{label} must use docker-container driver so driver-opts image= takes effect"
        )
        version = inputs.get("version")
        assert isinstance(version, str), f"{label} missing pinned buildx version"
        match = _BUILDX_VERSION_RE.fullmatch(version)
        assert match, f"{label} buildx version {version!r} is not an exact vX.Y.Z tag"
        parsed = tuple(int(part) for part in match.groups())
        min_text = ".".join(map(str, MIN_BUILDX_VERSION))
        assert parsed >= MIN_BUILDX_VERSION, f"{label} buildx {version} is below v{min_text}"
        versions.add(version)

        opts = _driver_opts(step)
        pinned = [opt for opt in opts if opt.startswith("image=")]
        assert len(pinned) == 1, f"{label} must pin exactly one image= in driver-opts, got {opts}"
        assert _BUILDKIT_IMAGE_RE.fullmatch(pinned[0]), (
            f"{label} driver-opts image {pinned[0]!r} must pin moby/buildkit:vX.Y.Z@sha256:<64hex>"
        )
        images.add(pinned[0])

    assert len(versions) == 1, f"inconsistent buildx versions across workflows: {sorted(versions)}"
    assert len(images) == 1, f"inconsistent BuildKit images across workflows: {sorted(images)}"


def test_local_registry_build_steps_preserve_network_host():
    by_key: dict[tuple[str, str], dict] = {}
    for workflow, job, step in _setup_buildx_steps():
        key = (workflow, job)
        assert key not in by_key, f"multiple setup-buildx-action steps in {key}"
        by_key[key] = step
    for key in (("images.yml", "build"), ("bytecode-experiment.yml", "bytecode")):
        assert key in by_key, f"missing setup-buildx-action step for {key}"
        assert "network=host" in _driver_opts(by_key[key]), f"{key} must preserve network=host"
