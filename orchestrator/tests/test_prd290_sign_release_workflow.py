"""Signing a release's modules: the shape of ``.github/workflows/sign-release.yml``, held as
``test_prd290_sign_a_module_workflow.py`` holds ``sign-module.yml``.

Pinned:

* it is run by hand with ``request_id``, ``request`` and ``proof``, all required, and its run is named
  "Sign a release's modules (<request_id>)" so the asker can find it; ``request_id`` and ``request`` reach a step
  only through ``env`` (or the run's name), the proof only from the run's event file (a step's ``env`` is printed
  in the public log), the sign job never sees an input, and no ``run`` holds an expression;
* the allowed release repository and workflow, the registry and the package prefix are the workflow's ``env``
  values, and the scripts take them as arguments;
* prepare checks the proof with nothing installed but PyJWT and cryptography (hash-checked) before it installs the
  orchestrator's locks;
* only the sign job's Sign step reads a secret, ``MODULE_SIGNING_KEY``; the sign job runs on main only, in the
  ``module-signing`` environment, after prepare; it checks out only the signer and its requirements file, installs
  that file alone with ``--require-hashes``, writes the batch in a step with no key, and runs the signer with
  ``python -I`` and ``--batch``; prepare and verify have no environment and no secret;
* verify uploads the ``module-signatures`` artifact and fails when it holds no file;
* every action is pinned to the commit ``sign-module.yml`` pins it to;
* ``release-proof-requirements.txt`` holds PyJWT alone, its pin and hashes equal to ``requirements.lock``'s;
* CODEOWNERS names every file of the release path.
"""
from __future__ import annotations

import re
from typing import Any, Dict

import yaml

from tests import helpers_sign_release as h  # first: it sets the environment and the path
from tests.test_prd290_sign_a_module_workflow import (  # noqa: E402
    CODEOWNERS, LOCK, ROOT, SIGNER_PATH, SIGNER_REQUIREMENTS, _blocks, _strings,
)

WORKFLOW_PATH = ROOT / ".github" / "workflows" / "sign-release.yml"
SINGLE_PATH = ROOT / ".github" / "workflows" / "sign-module.yml"
PROOF_REQUIREMENTS = h._ORCH / "scripts" / "release-proof-requirements.txt"
WORKFLOW = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
JOBS = WORKFLOW["jobs"]
INPUTS = ("request_id", "request", "proof")


def _step(job: str, name: str) -> Dict[str, Any]:
    return next(step for step in JOBS[job]["steps"] if step.get("name") == name)


def _step_index(job: str, name: str) -> int:
    return next(index for index, step in enumerate(JOBS[job]["steps"]) if step.get("name") == name)


def _runs(job: str) -> str:
    return "\n".join(step.get("run", "") for step in JOBS[job]["steps"])


def test_the_workflow_is_run_by_hand_with_the_three_inputs_and_named_by_the_request_id():
    triggers = WORKFLOW.get("on", WORKFLOW.get(True))  # YAML 1.1 reads a bare `on` as true
    assert list(triggers) == ["workflow_dispatch"]
    inputs = triggers["workflow_dispatch"]["inputs"]
    assert tuple(inputs) == INPUTS
    assert all(inputs[name]["required"] is True and inputs[name]["type"] == "string" for name in INPUTS)
    assert WORKFLOW["run-name"] == "Sign a release's modules (${{ inputs.request_id }})"
    assert WORKFLOW["name"] == "Sign a release's modules"


WRITE_STEP = "Write the request and the proof to files"
READ_THE_PROOF = "jq -j '.inputs.proof' \"$GITHUB_EVENT_PATH\" > \"$RUNNER_TEMP/$PROOF_FILE\""


def test_the_inputs_reach_a_step_only_through_env_and_the_proof_only_from_the_event_file():
    write_run = ("jobs", "prepare", "steps", _step_index("prepare", WRITE_STEP), "run")
    uses = [(path, text) for path, text in _strings(WORKFLOW)
            if "inputs." in text and path not in (("run-name",), write_run)]
    assert {path[1] for path, _ in uses} == {"prepare", "verify"}  # the sign job never sees an input
    for path, text in uses:
        assert path[0] == "jobs" and path[2] == "steps" and path[4] == "env", path
        assert text.strip() in {f"${{{{ inputs.{name} }}}}" for name in ("request_id", "request")}, text
    for path, text in _strings(WORKFLOW):
        if path[-1] == "run":
            assert "${{" not in text, path
    # The proof is a live token and a step's env is printed in the run's public log: no env holds it.
    write = _step("prepare", WRITE_STEP)
    assert set(write["env"]) == {"SIGNING_REQUEST"}
    assert READ_THE_PROOF in write["run"]
    assert [path for path, text in _strings(WORKFLOW) if "inputs.proof" in text] == [write_run]


def test_the_allowed_release_and_the_registry_are_workflow_values_handed_to_the_script():
    env = WORKFLOW["env"]
    assert env["RELEASE_REPOSITORY"] == "AutomatosAI/automatos-enterprise"
    assert env["RELEASE_WORKFLOW"] == ".github/workflows/module-release.yml"
    assert (env["PACKAGE_REGISTRY"], env["PACKAGE_REPOSITORY_PREFIX"]) == ("ghcr.io", "automatosai/module-packages")
    run = _step("prepare", "Prepare")["run"]
    for flag, name in (("--release-repository", "RELEASE_REPOSITORY"), ("--release-workflow", "RELEASE_WORKFLOW"),
                       ("--registry", "PACKAGE_REGISTRY"), ("--package-prefix", "PACKAGE_REPOSITORY_PREFIX")):
        assert f'{flag} "${name}"' in run, flag
    source = (h._ORCH / "scripts" / "sign_release.py").read_text(encoding="utf-8")
    assert "automatos-enterprise" not in source and "module-release.yml" not in source and "ghcr.io" not in source


def test_prepare_checks_the_proof_before_it_installs_the_locks():
    proof_install = _step_index("prepare", "Install what the proof check needs (hash-checked)")
    check = _step_index("prepare", "Check the proof")
    locks = _step_index("prepare", "Install Python dependencies")
    assert proof_install < check < locks < _step_index("prepare", "Prepare")
    command = _step("prepare", "Install what the proof check needs (hash-checked)")["run"].split()
    assert {"--require-hashes", "--no-deps", '"$SIGNER_REQUIREMENTS"', '"$PROOF_REQUIREMENTS"'} <= set(command)
    assert "requirements.lock" not in command
    assert WORKFLOW["env"]["PROOF_REQUIREMENTS"] == str(PROOF_REQUIREMENTS.relative_to(ROOT))
    assert "python -m scripts.release_proof" in _step("prepare", "Check the proof")["run"]
    assert JOBS["prepare"]["outputs"] == {"batch": "${{ steps.prepare.outputs.batch }}"}


def test_only_the_sign_step_of_the_sign_job_reads_the_secret():
    reads = [(path, text) for path, text in _strings(WORKFLOW) if "secrets." in text]
    assert len(reads) == 1
    path, text = reads[0]
    assert path[:3] == ("jobs", "sign", "steps") and path[4:] == ("env", "MODULE_SIGNING_KEY")
    assert JOBS["sign"]["steps"][path[3]]["name"] == "Sign"
    assert text.strip() == "${{ secrets.MODULE_SIGNING_KEY }}"
    assert set(_step("sign", "Sign")["env"]) == {"MODULE_SIGNING_KEY"}


def test_the_sign_job_runs_on_main_in_the_environment_and_loads_nothing_but_the_signer():
    job = JOBS["sign"]
    assert (job["environment"], job["if"], job["needs"]) == ("module-signing", "github.ref == 'refs/heads/main'",
                                                            "prepare")
    assert job["permissions"] == {"contents": "read"}
    job_text = yaml.safe_dump(job)
    assert "requirements.lock" not in job_text and "--upgrade pip" not in _runs("sign")
    checkout = job["steps"][0]
    assert checkout["with"]["sparse-checkout"].split() == [
        str(SIGNER_PATH.relative_to(ROOT)), str(SIGNER_REQUIREMENTS.relative_to(ROOT))]
    assert checkout["with"]["sparse-checkout-cone-mode"] is False
    installs = [line for line in _runs("sign").splitlines() if "pip install" in line]
    assert len(installs) == 1 and {"--require-hashes", "--no-deps", '"$SIGNER_REQUIREMENTS"'} <= set(
        installs[0].split())
    write = _step("sign", "Write the batch to a file")
    assert write["env"] == {"SIGNING_BATCH": "${{ needs.prepare.outputs.batch }}"}
    assert _step_index("sign", "Write the batch to a file") < _step_index("sign", "Sign")
    assert _step("sign", "Sign")["run"].split()[:4] == ["python", "-I", '"$SIGNER"', "--batch"]


def test_prepare_and_verify_hold_no_secret_and_no_environment_and_verify_uploads_the_signatures():
    assert WORKFLOW["permissions"] == {}
    assert set(JOBS) == {"prepare", "sign", "verify"}
    for name in ("prepare", "verify"):
        assert "environment" not in JOBS[name]
        assert JOBS[name]["permissions"] == {"contents": "read"}
        assert "secrets." not in yaml.safe_dump(JOBS[name])
        assert "--upgrade" not in _runs(name)  # these jobs decide what is signed: no unpinned pip
        assert _runs(name).count("pip install") == _runs(name).count("--require-hashes")
    assert JOBS["verify"]["needs"] == ["prepare", "sign"]
    assert "python -m scripts.sign_release verify" in _step("verify", "Verify")["run"]
    upload = JOBS["verify"]["steps"][-1]["with"]
    assert (upload["name"], upload["if-no-files-found"]) == ("module-signatures", "error")


def _pins(text: str) -> Dict[str, str]:
    return dict(re.findall(r"uses: ([\w./-]+)@([0-9a-f]{40})", text))


def test_every_action_is_pinned_as_sign_module_pins_it():
    ours, single = _pins(WORKFLOW_PATH.read_text(encoding="utf-8")), _pins(SINGLE_PATH.read_text(encoding="utf-8"))
    assert ours and ours == {action: single[action] for action in ours}
    uses = [text for path, text in _strings(WORKFLOW) if path[-1] == "uses"]
    assert all(re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", text) for text in uses)


def test_the_proof_requirements_are_the_lock_own_lines_for_pyjwt():
    proof, lock = _blocks(PROOF_REQUIREMENTS), _blocks(LOCK)
    assert set(proof) == {"pyjwt"}
    assert proof["pyjwt"] == lock["pyjwt"]
    assert any("--hash=sha256:" in line for line in proof["pyjwt"])


def test_codeowners_names_the_release_path_files():
    owners = CODEOWNERS.read_text(encoding="utf-8")
    for name in ("sign_release.py", "release_request.py", "release_proof.py", "release-proof-requirements.txt",
                 "release_registry.py", "release_changes.py", "release_summary.py"):
        path = f"/orchestrator/scripts/{name}"
        assert re.search(rf"^{re.escape(path)}\s+@AutomatosAI$", owners, re.M), path
