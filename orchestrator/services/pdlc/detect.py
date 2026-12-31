"""App configuration detector from repository files (PRD-321 US-101).

Pure detection over an in-memory ``files`` mapping plus an async GitHub reader
that reads strictly from the repository's protected branch.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import posixpath
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

import yaml

from services.pdlc.app_yaml import (
    MAX_YAML_BYTES,
    AppYamlConfig,
    AppYamlError,
    parse_app_yaml,
    validate_branch_name,
    validate_command_string,
    validate_image_ref,
    validate_relative_repo_path,
)
from services.pdlc.github_words import in_words
from services.workflow_engine.checks import github
from services.workflow_engine.checks.base import CheckFailed, NoAnswer

DEFAULT_PYTHON_IMAGE = "python:3.12-slim"
DEFAULT_NODE_IMAGE = "node:22-slim"
DEFAULT_GO_IMAGE = "golang:1.23"
DEFAULT_RUST_IMAGE = "rust:1.83-slim"
DEFAULT_TIMEOUT_SECONDS = 600
_GET_REPO = "GITHUB_GET_A_REPOSITORY"
_GET_BRANCH = "GITHUB_GET_A_BRANCH"
_GET_TREE = "GITHUB_GET_A_TREE"
_GET_BLOB = "GITHUB_GET_A_BLOB"
_MAX_FETCH_FILES = 24
_MAX_BLOB_BYTES = 256 * 1024
_AT_ONCE = 5

_INTERESTING_FILES = frozenset({
    "pyproject.toml",
    "pytest.ini",
    "setup.cfg",
    "requirements.txt",
    "requirements-dev.txt",
    "poetry.lock",
    "uv.lock",
    "package.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "package-lock.json",
    "go.mod",
    "Cargo.toml",
    "Makefile",
    "CODEOWNERS",
    "Dockerfile",
})
_PRESENCE_ONLY_FILES = frozenset({
    "poetry.lock",
    "uv.lock",
    "pnpm-lock.yaml",
    "yarn.lock",
    "package-lock.json",
    "Dockerfile",
})
_JUNIT_XML_FLAG_RE = re.compile(r"(?:--junit-?xml(?:\s*=|\s+)|-o\s+junitxml=)([^\s'\"&|;]+)")
_CI_TEST_PATTERNS = (
    (re.compile(r"\b(pytest[^\n&|;]*)", re.I), True, DEFAULT_PYTHON_IMAGE),
    (re.compile(r"\b((?:pnpm|yarn|npm)\s+(?:run\s+)?test[^\n&|;]*)", re.I), False, DEFAULT_NODE_IMAGE),
    (re.compile(r"\b(go\s+test[^\n&|;]*)", re.I), False, DEFAULT_GO_IMAGE),
    (re.compile(r"\b(cargo\s+test[^\n&|;]*)", re.I), False, DEFAULT_RUST_IMAGE),
    (re.compile(r"\b(make\s+test[^\n&|;]*)", re.I), False, None),
)


class DetectionError(RuntimeError):
    """Raised when a repository cannot be read for detection. ``said``: the same for the person who asked."""

    def __init__(self, message: str, said: str = "We could not read this repository. You can still connect it, and fill in how to test it yourself.") -> None:
        super().__init__(message)
        self.said = said


@dataclass(frozen=True)
class DetectedApp:
    """Proposed app configuration derived from repository manifests and optional app.yaml."""

    repository: str
    name: str
    folder: str
    setup_command: Optional[str]
    check_command: Optional[str]
    junit_report_path: Optional[str]
    sandbox_image: Optional[str]
    sandbox_mode: Optional[str] = None
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS
    sensitive_paths: Tuple[str, ...] = ()
    dockerfile_path: Optional[str] = None
    container_build_context: Optional[str] = None
    container_build_command: Optional[str] = None
    image_repository: Optional[str] = None
    provenance_mode: Optional[str] = None
    trusted_workflow_ref: Optional[str] = None
    release_executor_name: Optional[str] = None
    release_template_name: Optional[str] = None
    release_digest_field: Optional[str] = None
    release_resource: Optional[str] = None
    release_paths: Tuple[str, ...] = ()
    release_pass_if: Optional[str] = None
    release_window_seconds: Optional[int] = None
    runbook_path: Optional[str] = None
    alert_rules_path: Optional[str] = None
    alert_test_command: Optional[str] = None
    service_labels: Tuple[str, ...] = ()
    owner_hints: Tuple[str, ...] = ()
    needs_packages: bool = False
    detected_stack: str = "unknown"
    sources: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize into a JSON-safe response/storage dictionary."""
        return {
            "repository": self.repository,
            "name": self.name,
            "folder": self.folder,
            "setup_command": self.setup_command,
            "check_command": self.check_command,
            "junit_report_path": self.junit_report_path,
            "sandbox_image": self.sandbox_image,
            "sandbox_mode": self.sandbox_mode,
            "timeout_seconds": self.timeout_seconds,
            "sensitive_paths": list(self.sensitive_paths),
            "dockerfile_path": self.dockerfile_path,
            "container_build_context": self.container_build_context,
            "container_build_command": self.container_build_command,
            "image_repository": self.image_repository,
            "provenance_mode": self.provenance_mode,
            "trusted_workflow_ref": self.trusted_workflow_ref,
            "release_executor_name": self.release_executor_name,
            "release_template_name": self.release_template_name,
            "release_digest_field": self.release_digest_field,
            "release_resource": self.release_resource,
            "release_paths": list(self.release_paths),
            "release_pass_if": self.release_pass_if,
            "release_window_seconds": self.release_window_seconds,
            "runbook_path": self.runbook_path,
            "alert_rules_path": self.alert_rules_path,
            "alert_test_command": self.alert_test_command,
            "service_labels": list(self.service_labels),
            "owner_hints": list(self.owner_hints),
            "needs_packages": self.needs_packages,
            "detected_stack": self.detected_stack,
            "sources": list(self.sources),
        }


def _norm_files(files: Mapping[str, str]) -> Dict[str, str]:
    normalized: Dict[str, str] = {}
    for raw_path, content in files.items():
        clean = posixpath.normpath(str(raw_path).lstrip("/"))
        normalized[clean] = content or ""
    return normalized


def _scoped_path(folder: str, rel: str) -> str:
    return rel if folder == "." else f"{folder}/{rel}"


def _extract_codeowners(files: Mapping[str, str], folder: str) -> Tuple[Tuple[str, ...], Optional[str]]:
    source = next((p for p in ("CODEOWNERS", ".github/CODEOWNERS", "docs/CODEOWNERS") if p in files), None)
    if source is None:
        return (), None
    default_owners: List[str] = []
    matched_owners: List[str] = []
    target = "" if folder == "." else f"/{folder.strip('/')}/"
    for line in files[source].splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) < 2:
            continue
        pattern, owners = parts[0], [o for o in parts[1:] if o.startswith("@") or "@" in o]
        if pattern in ("*", "/*"):
            default_owners = owners
        elif target and (target.startswith(pattern.rstrip("*")) or pattern.strip("/") == folder.strip("/")):
            matched_owners = owners
    chosen = matched_owners or default_owners
    return tuple(dict.fromkeys(chosen)), source


def _extract_devcontainer(files: Mapping[str, str], folder: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    candidates = (_scoped_path(folder, ".devcontainer/devcontainer.json"), ".devcontainer/devcontainer.json")
    source = next((p for p in candidates if p in files), None)
    if source is None:
        return None, None, None
    cleaned = re.sub(r"(?m)^\s*//.*$", "", files[source])
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        return None, None, None
    if not isinstance(parsed, dict):
        return None, None, None
    try:
        image = validate_image_ref(parsed.get("image"), field="devcontainer.image") if parsed.get("image") is not None else None
    except AppYamlError:
        image = None
    try:
        setup = validate_command_string(parsed.get("postCreateCommand"), field="devcontainer.postCreateCommand")
    except AppYamlError:
        setup = None
    return image, setup, source


def _detect_python(files: Mapping[str, str], folder: str) -> Optional[Dict[str, Any]]:
    names = ("pyproject.toml", "pytest.ini", "setup.cfg", "requirements.txt", "requirements-dev.txt")
    found = [n for n in names if _scoped_path(folder, n) in files]
    if not found:
        return None
    pyproject = files.get(_scoped_path(folder, "pyproject.toml"), "")
    if _scoped_path(folder, "uv.lock") in files:
        setup = "uv sync"
    elif _scoped_path(folder, "poetry.lock") in files or "[tool.poetry]" in pyproject:
        setup = "poetry install"
    elif _scoped_path(folder, "requirements-dev.txt") in files:
        setup = "pip install -r requirements-dev.txt"
    elif _scoped_path(folder, "requirements.txt") in files:
        setup = "pip install -r requirements.txt"
    else:
        setup = 'pip install -e ".[dev]"' if "dev" in pyproject else "pip install -e ."
    return {
        "stack": "python",
        "setup": setup,
        "check": "pytest --junitxml=junit.xml",
        "junit": "junit.xml",
        "image": DEFAULT_PYTHON_IMAGE,
        "needs_packages": True,
        "sources": [_scoped_path(folder, n) for n in found],
    }


def _detect_node(files: Mapping[str, str], folder: str) -> Optional[Dict[str, Any]]:
    pkg_path = _scoped_path(folder, "package.json")
    if pkg_path not in files:
        return None
    try:
        pkg = json.loads(files[pkg_path])
    except ValueError:
        pkg = {}
    scripts = pkg.get("scripts") if isinstance(pkg, dict) and isinstance(pkg.get("scripts"), dict) else {}
    if _scoped_path(folder, "pnpm-lock.yaml") in files:
        setup, runner = "pnpm install --frozen-lockfile", "pnpm"
    elif _scoped_path(folder, "yarn.lock") in files:
        setup, runner = "yarn install --frozen-lockfile", "yarn"
    elif _scoped_path(folder, "package-lock.json") in files:
        setup, runner = "npm ci", "npm"
    else:
        setup, runner = "npm install", "npm"
    check = f"{runner} test" if "test" in scripts else None
    return {
        "stack": "node",
        "setup": setup,
        "check": check,
        "junit": None,
        "image": DEFAULT_NODE_IMAGE,
        "needs_packages": True,
        "sources": [pkg_path],
    }


def _detect_go(files: Mapping[str, str], folder: str) -> Optional[Dict[str, Any]]:
    mod_path = _scoped_path(folder, "go.mod")
    if mod_path not in files:
        return None
    needs_pkgs = "require" in files[mod_path]
    return {
        "stack": "go",
        "setup": "go mod download" if needs_pkgs else None,
        "check": "go test ./...",
        "junit": None,
        "image": DEFAULT_GO_IMAGE,
        "needs_packages": needs_pkgs,
        "sources": [mod_path],
    }


def _detect_rust(files: Mapping[str, str], folder: str) -> Optional[Dict[str, Any]]:
    cargo_path = _scoped_path(folder, "Cargo.toml")
    if cargo_path not in files:
        return None
    return {
        "stack": "rust",
        "setup": "cargo fetch",
        "check": "cargo test",
        "junit": None,
        "image": DEFAULT_RUST_IMAGE,
        "needs_packages": True,
        "sources": [cargo_path],
    }


def _detect_makefile(files: Mapping[str, str], folder: str) -> Optional[Dict[str, Any]]:
    make_path = _scoped_path(folder, "Makefile")
    if make_path not in files:
        return None
    content = files[make_path]
    has_test = bool(re.search(r"(?m)^test\s*:", content))
    has_setup = bool(re.search(r"(?m)^(?:setup|install)\s*:", content))
    if not has_test and not has_setup:
        return None
    setup_target = "make setup" if re.search(r"(?m)^setup\s*:", content) else ("make install" if has_setup else None)
    return {
        "stack": "makefile",
        "setup": setup_target,
        "check": "make test" if has_test else None,
        "junit": None,
        "image": None,
        "needs_packages": False,
        "sources": [make_path],
    }


def _detect_github_workflows(files: Mapping[str, str]) -> Optional[Dict[str, Any]]:
    wf_paths = sorted(p for p in files if p.startswith(".github/workflows/") and p.endswith((".yml", ".yaml")))
    for path in wf_paths:
        try:
            doc = yaml.safe_load(files[path])
        except yaml.YAMLError:
            continue
        jobs = doc.get("jobs") if isinstance(doc, dict) else None
        if not isinstance(jobs, dict):
            continue
        for job in jobs.values():
            steps = job.get("steps") if isinstance(job, dict) else None
            if not isinstance(steps, list):
                continue
            found = _match_ci_steps(steps, path)
            if found is not None:
                return found
    return None


def _extract_pytest_junit_path(cmd: str) -> Optional[str]:
    match = _JUNIT_XML_FLAG_RE.search(cmd)
    if not match:
        return None
    try:
        return validate_relative_repo_path(match.group(1), field="junit_report", allow_dot=False)
    except AppYamlError:
        return None


def _match_ci_steps(steps: List[Any], path: str) -> Optional[Dict[str, Any]]:
    for step in steps:
        run = step.get("run") if isinstance(step, dict) else None
        if not isinstance(run, str):
            continue
        for pattern, is_pytest, image in _CI_TEST_PATTERNS:
            match = pattern.search(run)
            if match:
                try:
                    safe_cmd = validate_command_string(match.group(1).strip(), field="ci.check")
                except AppYamlError:
                    continue
                if safe_cmd:
                    return {
                        "stack": "ci",
                        "setup": None,
                        "check": safe_cmd,
                        "junit": _extract_pytest_junit_path(safe_cmd) if is_pytest else None,
                        "image": image,
                        "needs_packages": False,
                        "sources": [path],
                    }
    return None


def _load_app_yaml_override(files: Mapping[str, str], folder: str) -> Tuple[Optional[AppYamlConfig], Optional[str]]:
    candidates = [_scoped_path(folder, ".automatos/app.yaml")]
    if folder != ".":
        candidates.append(".automatos/app.yaml")
    for path in candidates:
        if path in files:
            return parse_app_yaml(files[path]), path
    return None, None


def _detect_dockerfile(
    files: Mapping[str, str], folder: str, override: Optional[AppYamlConfig],
) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    scoped = _scoped_path(folder, "Dockerfile")
    has_root_dockerfile = scoped in files
    dockerfile = (
        override.dockerfile_path
        if override and override.dockerfile_path is not None
        else ("Dockerfile" if has_root_dockerfile else None)
    )
    context = (
        override.container_build_context
        if override and override.container_build_context is not None
        else ("." if dockerfile is not None else None)
    )
    command = override.container_build_command if override else None
    source = scoped if has_root_dockerfile else None
    return dockerfile, context, command, source


def _default_app_name(repository: str, folder: str) -> str:
    repo_name = repository.split("/")[-1]
    if folder == ".":
        return repo_name[:120]
    leaf = folder.rstrip("/").split("/")[-1]
    return f"{repo_name}-{leaf}"[:120]


def _wave3_override_fields(override: Optional[AppYamlConfig]) -> Dict[str, Any]:
    if override is None:
        return {}
    return {
        "image_repository": override.image_repository,
        "provenance_mode": override.provenance_mode,
        "trusted_workflow_ref": override.trusted_workflow_ref,
        "release_executor_name": override.release_executor_name,
        "release_template_name": override.release_template_name,
        "release_digest_field": override.release_digest_field,
        "release_resource": override.release_resource,
        "release_paths": override.release_paths,
        "release_pass_if": override.release_pass_if,
        "release_window_seconds": override.release_window_seconds,
        "runbook_path": override.runbook_path,
        "alert_rules_path": override.alert_rules_path,
        "alert_test_command": override.alert_test_command,
        "service_labels": override.service_labels,
    }


def _detect_stack_proposal(norm: Mapping[str, str], clean_folder: str) -> Dict[str, Any]:
    return (
        _detect_python(norm, clean_folder)
        or _detect_node(norm, clean_folder)
        or _detect_go(norm, clean_folder)
        or _detect_rust(norm, clean_folder)
        or _detect_makefile(norm, clean_folder)
        or _detect_github_workflows(norm)
        or {"stack": "unknown", "setup": None, "check": None, "junit": None, "image": None, "needs_packages": False, "sources": []}
    )


def detect_app_from_files(
    files: Mapping[str, str],
    *,
    repository: str,
    folder: str = ".",
) -> DetectedApp:
    """Detect app setup/check commands, image, and owners from a repository's files.

    If `.automatos/app.yaml` is present, its validated fields override heuristics.
    """
    clean_folder = validate_relative_repo_path(folder, field="folder", allow_dot=True)
    norm = _norm_files(files)
    override, override_src = _load_app_yaml_override(norm, clean_folder)
    if override and override.folder:
        clean_folder = override.folder

    proposal = _detect_stack_proposal(norm, clean_folder)
    sources = list(proposal["sources"])
    dc_image, dc_setup, dc_src = _extract_devcontainer(norm, clean_folder)
    if dc_src:
        sources.append(dc_src)
    owners, co_src = _extract_codeowners(norm, clean_folder)
    if co_src:
        sources.append(co_src)
    dockerfile_path, build_context, build_command, df_src = _detect_dockerfile(norm, clean_folder, override)
    if df_src:
        sources.append(df_src)
    if override_src:
        sources.append(override_src)

    return DetectedApp(
        repository=repository,
        name=(override.name if override and override.name else _default_app_name(repository, clean_folder)),
        folder=clean_folder,
        setup_command=(override.setup if override and override.setup is not None else (proposal["setup"] or dc_setup)),
        check_command=(override.check if override and override.check is not None else proposal["check"]),
        junit_report_path=(override.junit_report if override and override.junit_report is not None else proposal["junit"]),
        sandbox_image=(override.image if override and override.image is not None else (dc_image or proposal["image"])),
        sandbox_mode=(override.sandbox_mode if override else None),
        timeout_seconds=(override.timeout_seconds if override and override.timeout_seconds is not None else DEFAULT_TIMEOUT_SECONDS),
        sensitive_paths=(override.sensitive_paths if override else ()),
        dockerfile_path=dockerfile_path,
        container_build_context=build_context,
        container_build_command=build_command,
        **_wave3_override_fields(override),
        owner_hints=owners,
        needs_packages=bool(proposal["needs_packages"]),
        detected_stack=str(proposal["stack"]),
        sources=tuple(dict.fromkeys(sources)),
    )


def _is_primary_candidate(path: str, folder: str) -> bool:
    if path in (".devcontainer/devcontainer.json", "CODEOWNERS", ".github/CODEOWNERS", "docs/CODEOWNERS"):
        return True
    prefix = "" if folder == "." else f"{folder}/"
    if not path.startswith(prefix):
        return False
    rel = path[len(prefix):]
    return rel in _INTERESTING_FILES or rel == ".devcontainer/devcontainer.json"


def _is_workflow_file(path: str) -> bool:
    return path.startswith(".github/workflows/") and path.endswith((".yml", ".yaml"))


def _blob_map(entries: List[Any]) -> Dict[str, Mapping[str, Any]]:
    return {
        str(e["path"]): e
        for e in entries
        if isinstance(e, dict) and e.get("type") == "blob" and e.get("path")
    }


async def _load_blob(ask: Any, path: str, sha: str) -> Tuple[str, str]:
    blob = await ask(_GET_BLOB, {"file_sha": sha})
    try:
        return path, base64.b64decode(str(blob.get("content") or "")).decode("utf-8", errors="replace")
    except binascii.Error:
        return path, ""


async def _fetch_applicable_app_yaml(
    ask: Any, blobs: Mapping[str, Mapping[str, Any]], folder: str,
) -> Tuple[Dict[str, str], str]:
    candidates = [_scoped_path(folder, ".automatos/app.yaml")]
    if folder != ".":
        candidates.append(".automatos/app.yaml")
    for path in candidates:
        entry = blobs.get(path)
        if entry is None:
            continue
        if int(entry.get("size") or 0) > MAX_YAML_BYTES:
            raise DetectionError(f"'{path}' exceeds maximum allowed size ({MAX_YAML_BYTES} bytes).")
        sha = str(entry.get("sha") or "")
        if not sha:
            raise DetectionError(f"'{path}' could not be read from repository tree.")
        _, content = await _load_blob(ask, path, sha)
        parsed = parse_app_yaml(content)
        return {path: content}, (parsed.folder or folder)
    return {}, folder


def _collect_fetch_targets(
    blobs: Mapping[str, Mapping[str, Any]], effective_folder: str, already_fetched: int,
) -> Tuple[Dict[str, str], List[Tuple[str, str]]]:
    files: Dict[str, str] = {}
    primary_fetch: List[Tuple[str, str]] = []
    workflow_fetch: List[Tuple[str, str]] = []
    for path in sorted(blobs):
        entry = blobs[path]
        if _is_primary_candidate(path, effective_folder):
            if posixpath.basename(path) in _PRESENCE_ONLY_FILES:
                files[path] = ""
            elif int(entry.get("size") or 0) <= _MAX_BLOB_BYTES and entry.get("sha"):
                primary_fetch.append((path, str(entry["sha"])))
        elif _is_workflow_file(path) and int(entry.get("size") or 0) <= _MAX_BLOB_BYTES and entry.get("sha"):
            workflow_fetch.append((path, str(entry["sha"])))
    budget = _MAX_FETCH_FILES - already_fetched
    if len(primary_fetch) > budget:
        raise DetectionError(f"Too many required manifest files ({len(primary_fetch)}) exceed fetch budget ({budget}).")
    return files, primary_fetch + workflow_fetch[: max(0, budget - len(primary_fetch))]


async def _ensure_trusted_branch(ask: Any, repository: str, branch: str, branch_data: Mapping[str, Any]) -> None:
    """Require the branch to be protected or match the repository's default branch (PRD-321 rule 5)."""
    if branch_data.get("protected") is True:
        return
    repo_data = await ask(_GET_REPO, {})
    default_branch = str(repo_data.get("default_branch") or "").strip()
    if default_branch and branch == default_branch:
        return
    raise DetectionError(
        f"Branch '{branch}' of {repository} is neither protected nor the default branch; "
        "refusing to detect configuration from an untrusted branch.",
        f"Anybody who works on this repository can change “{branch}”, so we don't take settings from it. Pick its main branch.",
    )


async def detect_app_from_github(
    workspace_id: UUID,
    *,
    repository: str,
    branch: str = "main",
    folder: str = ".",
) -> DetectedApp:
    """Read manifest files from the repository's protected/default branch on GitHub and detect config."""
    clean_branch = validate_branch_name(branch, field="branch")
    clean_folder = validate_relative_repo_path(folder, field="folder", allow_dot=True)
    owner, repo_name = repository.split("/", 1)
    try:
        async with github.reading(workspace_id) as asking:
            async def ask(action: str, params: Mapping[str, Any]) -> Mapping[str, Any]:
                return await asking(action, {"owner": owner, "repo": repo_name, **params})

            branch_data = await ask(_GET_BRANCH, {"branch": clean_branch})
            await _ensure_trusted_branch(ask, repository, clean_branch, branch_data)
            commit_sha = str((branch_data.get("commit") or {}).get("sha") or "")
            if not commit_sha:
                raise DetectionError(
                    f"Could not resolve branch '{clean_branch}' in {repository}.", f"GitHub has no branch “{clean_branch}” in this repository. Pick another one.")
            tree = await ask(_GET_TREE, {"tree_sha": commit_sha, "recursive": "1"})
            entries = tree.get("tree") if isinstance(tree.get("tree"), list) else []
            files = await _fetch_manifest_blobs(ask, entries, clean_folder)
    except (NoAnswer, CheckFailed) as exc:
        raise DetectionError(f"Could not read {repository} ({clean_branch}): {exc}", in_words(exc)) from exc
    return detect_app_from_files(files, repository=repository, folder=clean_folder)


async def _fetch_manifest_blobs(ask: Any, entries: List[Any], folder: str) -> Dict[str, str]:
    blobs = _blob_map(entries)
    files, effective_folder = await _fetch_applicable_app_yaml(ask, blobs, folder)
    presence_files, to_fetch = _collect_fetch_targets(blobs, effective_folder, len(files))
    files.update(presence_files)
    sem = asyncio.Semaphore(_AT_ONCE)

    async def load(path: str, sha: str) -> Tuple[str, str]:
        async with sem:
            return await _load_blob(ask, path, sha)

    for path, content in await asyncio.gather(*(load(p, s) for p, s in to_fetch)):
        files[path] = content
    return files
