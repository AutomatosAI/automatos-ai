"""PRD-290 — "Sign a module": the workflow's shape, and what the job that holds the key may load.

Pinned:

* ``.github/workflows/sign-module.yml`` is run by hand with ``manifest`` and an optional ``expect_digest``; each
  input reaches a step only through ``env``, the sign job never sees the manifest, and no ``run`` holds an
  expression;
* only the sign job's Sign step reads a secret, ``MODULE_SIGNING_KEY``; the sign job runs on main only, in the
  ``module-signing`` environment, after prepare; it checks out only the signer and its requirements file, installs
  nothing from ``requirements.lock`` and does not upgrade pip, installs its file with ``--require-hashes``, and runs
  the signer with ``python -I``; prepare and verify have no environment and no secret, and verify comes after sign;
* ``scripts/module_signer.py`` imports the standard library and ``cryptography`` only (an AST check), and its
  copies of core's constants (the namespaces Automatos signs for, the signature's form, the key id rule) equal core's;
* ``scripts/module-signer-requirements.txt`` holds exactly cryptography, cffi and pycparser, each pin and hash line
  equal to ``requirements.lock``'s;
* CODEOWNERS names the signing files.
"""
from __future__ import annotations

import ast
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import yaml
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

from scripts import module_signer  # noqa: E402
from services.module_host.ids import RESERVED_NAMESPACES  # noqa: E402
from services.module_host.signed_bytes import SIGNATURE_FORM  # noqa: E402
from services.themes.signature_verify import key_id_of  # noqa: E402

ROOT = _ORCH.parent
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "sign-module.yml"
SIGNER_PATH = _ORCH / "scripts" / "module_signer.py"
SIGNER_REQUIREMENTS = _ORCH / "scripts" / "module-signer-requirements.txt"
LOCK = _ORCH / "requirements.lock"
CODEOWNERS = ROOT / ".github" / "CODEOWNERS"
SIGNER_PACKAGES = {"cffi", "cryptography", "pycparser"}
SIGNER_THIRD_PARTY = {"cryptography"}
_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==")

WORKFLOW = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
JOBS = WORKFLOW["jobs"]


def _strings(node: Any, path: Tuple[Any, ...] = ()) -> Iterator[Tuple[Tuple[Any, ...], str]]:
    """Every text in the workflow with the path that leads to it."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _strings(value, path + (key,))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _strings(value, path + (index,))
    elif isinstance(node, str):
        yield path, node


def _step(job: str, name: str) -> Dict[str, Any]:
    return next(step for step in JOBS[job]["steps"] if step.get("name") == name)


def _runs(job: str) -> str:
    return "\n".join(step.get("run", "") for step in JOBS[job]["steps"])


# --- the workflow ------------------------------------------------------------------------------------------------


def test_the_workflow_is_run_by_hand_with_a_manifest_and_an_optional_digest():
    triggers = WORKFLOW.get("on", WORKFLOW.get(True))  # YAML 1.1 reads a bare `on` as true
    assert list(triggers) == ["workflow_dispatch"]
    inputs = triggers["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"manifest", "expect_digest"}
    assert inputs["manifest"]["required"] is True and inputs["expect_digest"]["required"] is False


def test_the_inputs_reach_a_step_only_through_env():
    uses = [(path, text) for path, text in _strings(WORKFLOW) if "inputs." in text]
    assert {path[1] for path, _ in uses} == {"prepare", "verify"}  # the sign job never sees the manifest
    for path, text in uses:
        assert path[0] == "jobs" and path[2] == "steps" and path[4] == "env", path
        assert text.strip() in ("${{ inputs.manifest }}", "${{ inputs.expect_digest }}"), text
    for path, text in _strings(WORKFLOW):
        if path[-1] == "run":
            assert "${{" not in text, path


def test_only_the_sign_step_of_the_sign_job_reads_the_secret():
    reads = [(path, text) for path, text in _strings(WORKFLOW) if "secrets." in text]
    assert len(reads) == 1
    path, text = reads[0]
    assert path[:3] == ("jobs", "sign", "steps") and path[4:] == ("env", "MODULE_SIGNING_KEY")
    assert JOBS["sign"]["steps"][path[3]]["name"] == "Sign"
    assert text.strip() == "${{ secrets.MODULE_SIGNING_KEY }}"


def test_the_sign_job_runs_on_main_only_in_the_module_signing_environment_after_prepare():
    job = JOBS["sign"]
    assert job["environment"] == "module-signing"
    assert job["if"] == "github.ref == 'refs/heads/main'"
    assert job["needs"] == "prepare"
    assert job["permissions"] == {"contents": "read"}
    sign_env = _step("sign", "Sign")["env"]
    assert sign_env["SIGNED_TEXT"].strip() == "${{ needs.prepare.outputs.signed_text }}"
    assert sign_env["APPROVED_DIGEST"].strip() == "${{ needs.prepare.outputs.digest }}"


def test_the_sign_job_loads_nothing_but_the_signer_and_cryptography():
    job_text = yaml.safe_dump(JOBS["sign"])
    assert "requirements.lock" not in job_text and "requirements-dev.lock" not in job_text
    assert "--upgrade pip" not in _runs("sign")
    checkout = JOBS["sign"]["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["sparse-checkout"].split() == [
        str(SIGNER_PATH.relative_to(ROOT)), str(SIGNER_REQUIREMENTS.relative_to(ROOT))]
    assert checkout["with"]["sparse-checkout-cone-mode"] is False
    assert WORKFLOW["env"]["SIGNER"] == str(SIGNER_PATH.relative_to(ROOT))
    assert WORKFLOW["env"]["SIGNER_REQUIREMENTS"] == str(SIGNER_REQUIREMENTS.relative_to(ROOT))
    installs = [line for line in _runs("sign").splitlines() if "pip install" in line]
    assert len(installs) == 1
    assert {"--require-hashes", "--no-deps", '"$SIGNER_REQUIREMENTS"'} <= set(installs[0].split())
    assert _step("sign", "Sign")["run"].split()[:3] == ["python", "-I", '"$SIGNER"']


def test_prepare_and_verify_hold_no_secret_and_no_environment():
    assert WORKFLOW["permissions"] == {}
    assert set(JOBS) == {"prepare", "sign", "verify"}
    for name in ("prepare", "verify"):
        assert "environment" not in JOBS[name]
        assert JOBS[name]["permissions"] == {"contents": "read"}
        assert "secrets." not in yaml.safe_dump(JOBS[name])
    assert JOBS["verify"]["needs"] == ["prepare", "sign"]
    assert "--signed-text" in _step("verify", "Verify")["run"]
    assert JOBS["verify"]["steps"][-1]["with"]["name"] == "module-signature"


# --- the signer's imports and constants --------------------------------------------------------------------------


def _imported_roots(tree: ast.AST) -> List[str]:
    roots = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots += [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "the signer imports nothing relative"
            roots.append((node.module or "").split(".")[0])
    return roots


def test_the_signer_imports_the_standard_library_and_cryptography_only():
    roots = set(_imported_roots(ast.parse(SIGNER_PATH.read_text(encoding="utf-8"))))
    allowed = set(sys.stdlib_module_names) | {"__future__"} | SIGNER_THIRD_PARTY
    assert roots - allowed == set()
    assert not roots & {"services", "core", "config", "modules", "api", "scripts"}
    assert "importlib" not in roots and "__import__" not in SIGNER_PATH.read_text(encoding="utf-8")


def test_the_signer_copies_of_core_constants_equal_core():
    assert module_signer.SIGNED_NAMESPACES == RESERVED_NAMESPACES
    assert module_signer.SIGNATURE_FORM == SIGNATURE_FORM
    spki = Ed25519PrivateKey.generate().public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
    assert module_signer.key_id_of(spki) == key_id_of(spki)


# --- the signer's requirements -----------------------------------------------------------------------------------


def _blocks(path: Path) -> Dict[str, Tuple[str, ...]]:
    """Each pinned package's lines (its pin line and its hash lines), comments left out."""
    blocks: Dict[str, List[str]] = {}
    current = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        pin = _PIN.match(line)
        if pin:
            current = pin.group(1).lower()
            blocks[current] = []
        if current is not None:
            blocks[current].append(line.rstrip())
    return {name: tuple(lines) for name, lines in blocks.items()}


def test_the_signer_requirements_are_the_lock_own_lines_for_cryptography_and_its_needs():
    signer, lock = _blocks(SIGNER_REQUIREMENTS), _blocks(LOCK)
    assert set(signer) == SIGNER_PACKAGES
    for name, lines in signer.items():
        assert lines == lock[name], name
        assert any("--hash=sha256:" in line for line in lines), name


def test_codeowners_names_the_signing_files():
    owners = CODEOWNERS.read_text(encoding="utf-8")
    for path in ("/orchestrator/scripts/sign_module.py", "/orchestrator/scripts/module_signer.py",
                 "/orchestrator/scripts/module-signer-requirements.txt",
                 "/orchestrator/services/themes/data/signing-keys.json",
                 "/orchestrator/services/module_host/signed_bytes.py",
                 "/orchestrator/services/themes/signature_verify.py"):
        assert re.search(rf"^{re.escape(path)}\s+@AutomatosAI$", owners, re.M), path
