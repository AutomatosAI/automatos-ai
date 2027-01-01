"""PRD-321 US-106: Deterministic PR risk-tier evaluator and `app.risk` workflow check.

Evaluates risk strictly from changed file paths, lockfile diff URLs, test counts,
diff completeness, the parts of an app that are sensitive by their names
(``sensitive_areas``), and workspace-configured sensitive paths. Built-in Sensitive
rules cannot be disabled and no text in a diff, PR title, or commit message can
ever lower a tier (PRD-321 §4.3).
"""

from __future__ import annotations

import asyncio
import fnmatch
import posixpath
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse
from uuid import UUID

from core.database.database import SessionLocal
from services.pdlc import sensitive_areas
from services.pdlc.app_check import OUTCOME_PASSED, find_pdlc_app
from services.pdlc.test_integrity import (
    APP_YAML_PATH,
    VERDICT_ALLOW,
    VERDICT_ERROR,
    evaluate_test_integrity,
    format_sec08_reasons,
    is_sec08_protected_path,
)

MAX_SEC08_AST_FILES = 20
from services.sandbox.protocol import SandboxError, validate_commit_sha
from services.ticket_pull_request import GITHUB_HOST, parse_pull_request_url

TIER_ROUTINE = "routine"
TIER_STANDARD = "standard"
TIER_SENSITIVE = "sensitive"
RISK_TIERS = (TIER_ROUTINE, TIER_STANDARD, TIER_SENSITIVE)

LIST_PR_FILES_ACTION = "GITHUB_LIST_PULL_REQUEST_FILES"
MAX_PR_FILE_PAGES = 3
PR_FILES_PER_PAGE = 100

_TEST_DIR_SEGMENTS = frozenset({"tests", "test", "__tests__", "spec", "specs"})
_TEST_FILE_PATTERNS = (
    "test_*.py",
    "*_test.py",
    "*_test.go",
    "*.test.ts",
    "*.test.tsx",
    "*.test.js",
    "*.test.jsx",
    "*.test.mjs",
    "*.test.cjs",
    "*.spec.ts",
    "*.spec.tsx",
    "*.spec.js",
    "*.spec.jsx",
    "*.spec.mjs",
    "*.spec.cjs",
    "*.spec.py",
    "*.spec.rb",
    "*_spec.rb",
    "conftest.py",
)

_RUNNER_AND_CI_BASENAMES = frozenset({
    "pytest.ini",
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
    "package.json",
    "makefile",
    "gnumakefile",
    "tox.ini",
    "noxfile.py",
    "justfile",
    "taskfile.yml",
    "taskfile.yaml",
    "cargo.toml",
    "go.mod",
    "build.rs",
    ".npmrc",
    ".yarnrc",
    ".yarnrc.yml",
    ".pnpmfile.cjs",
    "pip.conf",
    "uv.toml",
    "poetry.toml",
    "dockerfile",
    "docker-compose.yml",
    "docker-compose.yaml",
    "compose.yml",
    "compose.yaml",
    "tsconfig.json",
    "biome.json",
})
_RUNNER_AND_CI_GLOBS = (
    "dockerfile.*",
    "*.dockerfile",
    "docker-compose.*.yml",
    "docker-compose.*.yaml",
    "vitest.config.*",
    "jest.config.*",
    "playwright.config.*",
    "tsconfig.*.json",
    "babel.config.*",
    "webpack.config.*",
    "vite.config.*",
    "eslint.config.*",
    ".eslintrc*",
)
_RUNNER_AND_CI_PREFIXES = (
    ".github/workflows/",
    ".github/actions/",
    ".circleci/",
    "charts/",
    "scripts/ci/",
    ".devcontainer/",
)
_RUNNER_AND_CI_EXACT = frozenset({".gitlab-ci.yml"})
_RUNNER_AND_CI_SEGMENTS = ("/.cargo/config.toml", "/.cargo/config")

_GOVERNANCE_BASENAMES = frozenset({
    "codeowners",
    "agents.md",
    "claude.md",
    "gemini.md",
    ".cursorrules",
    "copilot-instructions.md",
})
_GOVERNANCE_SEGMENTS = (
    "/.automatos/",
    "/.cursor/rules/",
)

_LOCKFILE_BASENAMES = frozenset({
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "poetry.lock",
    "uv.lock",
    "cargo.lock",
    "go.sum",
    "pipfile.lock",
    "gemfile.lock",
    "requirements.txt",
})
_LOCKFILE_GLOBS = ("requirements*.txt",)

_STANDARD_REGISTRY_HOSTS = frozenset({
    "registry.npmjs.org",
    "registry.yarnpkg.com",
    "pypi.org",
    "files.pythonhosted.org",
    "crates.io",
    "static.crates.io",
    "proxy.golang.org",
    "sum.golang.org",
    "rubygems.org",
})

_URL_RE = re.compile(r"(?:git\+https?|https?|git|ssh)://[^\s\"'`<>()]+", re.IGNORECASE)
_INSECURE_OR_VCS_PREFIX_RE = re.compile(
    r"(?:git\+https?|git|ssh|http|file)://|(?:^|[\s\"'(=])(?:file:|link:|github:|git@|git\+)|(?:^|\s)-e\s",
    re.IGNORECASE,
)
_ROUTINE_DOC_EXTENSIONS = frozenset({".md", ".rst", ".txt"})


@dataclass(frozen=True)
class DiffFile:
    """One file entry in a pull request diff."""

    filename: str
    status: str = "modified"
    patch: Optional[str] = None
    previous_filename: Optional[str] = None
    is_binary: bool = False


@dataclass(frozen=True)
class RiskAssessment:
    """Deterministic risk tier and human-readable reasons."""

    tier: str
    reasons: Tuple[str, ...]
    changed_tests: Tuple[str, ...]

    @property
    def is_sensitive(self) -> bool:
        return self.tier == TIER_SENSITIVE


def _norm_path(raw: str) -> str:
    return posixpath.normpath(str(raw or "").strip().lstrip("/"))


def _paths_of(diff_file: DiffFile) -> Tuple[str, ...]:
    paths = [_norm_path(diff_file.filename)]
    if diff_file.previous_filename:
        prev = _norm_path(diff_file.previous_filename)
        if prev and prev not in paths:
            paths.append(prev)
    return tuple(p for p in paths if p and p != ".")


def _is_test_path(path: str) -> bool:
    parts = [seg.lower() for seg in path.split("/") if seg]
    if not parts:
        return False
    if any(seg in _TEST_DIR_SEGMENTS for seg in parts[:-1]):
        return True
    base = parts[-1]
    return any(fnmatch.fnmatch(base, pat) for pat in _TEST_FILE_PATTERNS)


def _is_runner_or_ci_path(path: str) -> bool:
    low = path.lower()
    if low in _RUNNER_AND_CI_EXACT or any(f"/{low}".endswith(seg) for seg in _RUNNER_AND_CI_SEGMENTS):
        return True
    if any(low.startswith(prefix) for prefix in _RUNNER_AND_CI_PREFIXES):
        return True
    base = posixpath.basename(low)
    if base in _RUNNER_AND_CI_BASENAMES:
        return True
    return any(fnmatch.fnmatch(base, pat) for pat in _RUNNER_AND_CI_GLOBS)


def _is_governance_path(path: str) -> bool:
    low = path.lower()
    wrapped = f"/{low}"
    if any(seg in wrapped for seg in _GOVERNANCE_SEGMENTS):
        return True
    base = posixpath.basename(low)
    return base in _GOVERNANCE_BASENAMES


def _is_lockfile_path(path: str) -> bool:
    low = path.lower()
    base = posixpath.basename(low)
    if base in _LOCKFILE_BASENAMES:
        return True
    return any(fnmatch.fnmatch(base, pat) for pat in _LOCKFILE_GLOBS)


def _is_routine_doc_path(path: str) -> bool:
    if _is_governance_path(path):
        return False
    _, ext = posixpath.splitext(path.lower())
    return ext in _ROUTINE_DOC_EXTENSIONS


def _extract_hosts(lines: Iterable[str]) -> Tuple[Set[str], bool]:
    hosts: Set[str] = set()
    has_vcs_or_insecure = False
    for line in lines:
        if _INSECURE_OR_VCS_PREFIX_RE.search(line):
            has_vcs_or_insecure = True
        for match in _URL_RE.findall(line):
            cleaned = match.replace("git+", "", 1)
            parsed = urlparse(cleaned)
            if parsed.hostname:
                hosts.add(parsed.hostname.lower())
    return hosts, has_vcs_or_insecure


def _lockfile_introduces_external_source(diff_file: DiffFile) -> Optional[str]:
    if not _is_lockfile_path(_norm_path(diff_file.filename)):
        return None
    if diff_file.patch is None:
        return f"Lockfile '{diff_file.filename}' diff could not be read completely to verify package sources."
    added = [ln[1:] for ln in diff_file.patch.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    removed = [ln[1:] for ln in diff_file.patch.splitlines() if ln.startswith("-") and not ln.startswith("---")]
    added_hosts, has_vcs_or_insecure = _extract_hosts(added)
    removed_hosts, _ = _extract_hosts(removed)
    if has_vcs_or_insecure:
        return f"Lockfile '{diff_file.filename}' introduces a VCS, local, or plaintext HTTP package source."
    non_standard = sorted(h for h in added_hosts if h not in _STANDARD_REGISTRY_HOSTS)
    if non_standard:
        return f"Lockfile '{diff_file.filename}' introduces non-standard external host(s): {', '.join(non_standard)}."
    switched = sorted(added_hosts - removed_hosts) if removed_hosts else []
    if switched:
        return f"Lockfile '{diff_file.filename}' switched to a new source host: {', '.join(switched)}."
    return None


def _matches_workspace_pattern(path: str, pattern: str) -> bool:
    clean_pat = str(pattern or "").strip().lstrip("/")
    if not clean_pat:
        return False
    norm_pat = clean_pat.rstrip("/")
    if path == norm_pat or path.startswith(norm_pat + "/"):
        return True
    if fnmatch.fnmatch(path, clean_pat):
        return True
    if clean_pat.endswith("/**"):
        prefix = clean_pat[:-3].rstrip("/")
        if path == prefix or path.startswith(prefix + "/"):
            return True
    return False


def _append_unique(target: List[str], value: str) -> None:
    if value not in target:
        target.append(value)


def _record_path_hits(
    path: str,
    app_sensitive_paths: Sequence[str],
    buckets: Dict[str, List[str]],
) -> None:
    if _is_test_path(path):
        _append_unique(buckets["tests"], path)
    if _is_runner_or_ci_path(path):
        _append_unique(buckets["runner"], path)
    if _is_governance_path(path) or is_sec08_protected_path(path):
        _append_unique(buckets["gov"], path)
    if any(_matches_workspace_pattern(path, pat) for pat in app_sensitive_paths):
        _append_unique(buckets["ws"], path)


def _collect_path_reasons(
    diff_files: Sequence[DiffFile],
    app_sensitive_paths: Sequence[str],
) -> Tuple[List[str], List[str]]:
    reasons: List[str] = []
    buckets: Dict[str, List[str]] = {"tests": [], "runner": [], "gov": [], "ws": [], "binary": []}

    for df in diff_files:
        if df.is_binary:
            buckets["binary"].append(df.filename)
        for p in _paths_of(df):
            _record_path_hits(p, app_sensitive_paths, buckets)
        lock_reason = _lockfile_introduces_external_source(df)
        if lock_reason:
            reasons.append(lock_reason)

    labels = (
        ("tests", "Changed or removed test file(s)"),
        ("runner", "Touches test runner, build, or CI file(s)"),
        ("gov", "Touches governance or agent instruction file(s)"),
        ("binary", "Contains binary or unreadable diff file(s)"),
        ("ws", "Matches workspace sensitive path(s)"),
    )
    for key, label in labels:
        if buckets[key]:
            reasons.append(f"{label}: {', '.join(buckets[key])}.")
    reasons += sensitive_areas.reasons_for([path for df in diff_files for path in _paths_of(df)])
    return reasons, buckets["tests"]


def _apply_sec08_reasons(
    diff_files: Sequence[DiffFile],
    reasons: List[str],
    *,
    sec08_result: Optional[Mapping[str, Any]],
    base_sha: Optional[str],
    head_sha: Optional[str],
    base_ref_provider: Optional[Any],
    fallback_check_command: Optional[str],
    head_files: Optional[Mapping[str, str]],
) -> None:
    effective = sec08_result
    if effective is None and (base_ref_provider is not None or (base_sha is not None and head_sha is not None)):
        effective = evaluate_test_integrity(
            diff_files,
            base_ref_provider=base_ref_provider,
            base_sha=base_sha,
            head_sha=head_sha,
            fallback_check_command=fallback_check_command,
            head_files=head_files,
        )
    if isinstance(effective, Mapping) and str(effective.get("verdict") or "") != VERDICT_ALLOW:
        for msg in format_sec08_reasons(effective):
            _append_unique(reasons, msg)


def evaluate_risk(
    diff_files: Sequence[DiffFile],
    *,
    app_sensitive_paths: Sequence[str] = (),
    main_tests_run: Optional[int] = None,
    pr_tests_run: Optional[int] = None,
    diff_truncated: bool = False,
    has_binary: bool = False,
    check_outcome: Optional[str] = None,
    sec08_result: Optional[Mapping[str, Any]] = None,
    base_sha: Optional[str] = None,
    head_sha: Optional[str] = None,
    base_ref_provider: Optional[Any] = None,
    fallback_check_command: Optional[str] = None,
    head_files: Optional[Mapping[str, str]] = None,
) -> RiskAssessment:
    """Deterministically evaluate PR risk tier (``routine`` | ``standard`` | ``sensitive``)."""
    reasons, changed_tests = _collect_path_reasons(diff_files, app_sensitive_paths)
    if main_tests_run is not None and main_tests_run > 0 and pr_tests_run is not None:
        if pr_tests_run == 0 or pr_tests_run * 10 < main_tests_run * 8:
            reasons.append(f"Test count dropped significantly ({pr_tests_run} ran vs {main_tests_run} on main).")
    if diff_truncated:
        reasons.append("Diff was truncated or too large to inspect completely.")
    if has_binary and not any("binary" in r.lower() for r in reasons):
        reasons.append("Diff contains binary files that cannot be read completely.")
    _apply_sec08_reasons(
        diff_files, reasons, sec08_result=sec08_result, base_sha=base_sha, head_sha=head_sha,
        base_ref_provider=base_ref_provider, fallback_check_command=fallback_check_command, head_files=head_files,
    )
    if reasons:
        return RiskAssessment(tier=TIER_SENSITIVE, reasons=tuple(reasons), changed_tests=tuple(changed_tests))
    all_routine = bool(diff_files) and all(
        all(_is_routine_doc_path(p) or _is_lockfile_path(p) for p in _paths_of(df)) for df in diff_files
    )
    if all_routine and check_outcome == OUTCOME_PASSED:
        return RiskAssessment(
            tier=TIER_ROUTINE,
            reasons=("Only documentation or lockfile version updates changed, and checks passed.",),
            changed_tests=(),
        )
    return RiskAssessment(tier=TIER_STANDARD, reasons=("Standard code change with no sensitive triggers.",), changed_tests=())


def _parse_pr_file_item(item: Mapping[str, Any]) -> Tuple[DiffFile, bool]:
    patch = item.get("patch")
    status = str(item.get("status") or "modified")
    changes = int(item.get("changes") or 0)
    # GitHub returns patch=None with changes==0 for binary files and patch=None with changes>0 for truncated diffs.
    file_binary = patch is None and (status != "renamed" or changes > 0)
    df = DiffFile(
        filename=str(item.get("filename") or ""),
        status=status,
        patch=str(patch) if isinstance(patch, str) else None,
        previous_filename=str(item["previous_filename"]) if item.get("previous_filename") else None,
        is_binary=file_binary,
    )
    return df, file_binary


class RiskEvaluationError(ValueError):
    """Raised when PR risk inputs cannot be parsed or read."""


async def _verify_pr_head_commit(
    ask: Any, address: Any, expected_commit: str,
) -> Optional[str]:
    pull_data = await ask(
        "GITHUB_GET_A_PULL_REQUEST",
        {"owner": address.owner, "repo": address.repo, "pull_number": address.number},
    )
    head = pull_data.get("head") if isinstance(pull_data, Mapping) and isinstance(pull_data.get("head"), Mapping) else {}
    live_sha = str(head.get("sha") or "").strip()
    if not live_sha or live_sha.lower() != expected_commit.lower():
        raise RiskEvaluationError(
            f"Pull request #{address.number} head commit is {live_sha[:12] or 'unknown'}, "
            f"not pinned commit {expected_commit[:12]}."
        )
    base = pull_data.get("base") if isinstance(pull_data, Mapping) and isinstance(pull_data.get("base"), Mapping) else {}
    base_sha = str(base.get("sha") or "").strip()
    return base_sha or None


async def fetch_pr_diff_with_base(
    workspace_id: UUID,
    repo: str,
    pull_number: int,
    *,
    expected_commit: Optional[str] = None,
) -> Tuple[List[DiffFile], bool, bool, Optional[str]]:
    from services.workflow_engine.checks import github

    address = parse_pull_request_url(f"https://{GITHUB_HOST}/{repo}/pull/{pull_number}")
    if address is None or address.repository != repo:
        raise RiskEvaluationError(f"{repo} is not a repository. Write it as owner/name")

    files: List[DiffFile] = []
    truncated = False
    has_binary = False
    base_sha: Optional[str] = None
    async with github.reading(workspace_id) as ask:
        if expected_commit is not None:
            base_sha = await _verify_pr_head_commit(ask, address, expected_commit)
        for page in range(1, MAX_PR_FILE_PAGES + 1):
            resp = await ask(
                LIST_PR_FILES_ACTION,
                {"owner": address.owner, "repo": address.repo, "pull_number": address.number,
                 "per_page": PR_FILES_PER_PAGE, "page": page},
            )
            raw_list = resp.get("files") if isinstance(resp, Mapping) else None
            if not isinstance(raw_list, list):
                return files, True, has_binary, base_sha
            for item in raw_list:
                if isinstance(item, Mapping):
                    df, is_bin = _parse_pr_file_item(item)
                    files.append(df)
                    has_binary = has_binary or is_bin
            if len(raw_list) < PR_FILES_PER_PAGE:
                break
            truncated = page == MAX_PR_FILE_PAGES
        if expected_commit is not None:
            base_sha = await _verify_pr_head_commit(ask, address, expected_commit) or base_sha
    return files, truncated, has_binary, base_sha


async def fetch_pr_diff_files(
    workspace_id: UUID,
    repo: str,
    pull_number: int,
    *,
    expected_commit: Optional[str] = None,
) -> Tuple[List[DiffFile], bool, bool]:
    files, truncated, has_binary, _base_sha = await fetch_pr_diff_with_base(
        workspace_id, repo, pull_number, expected_commit=expected_commit,
    )
    return files, truncated, has_binary


def _load_app_risk_context(
    workspace_id: UUID, app_ref: str,
) -> Tuple[Tuple[str, ...], Optional[int], Optional[str]]:
    db = SessionLocal()
    try:
        app = find_pdlc_app(db, workspace_id, app_ref)
        if app is None:
            raise RiskEvaluationError(f"PDLC app '{app_ref}' not found in this workspace.")
        sensitive = tuple(str(p) for p in (app.sensitive_paths or ()) if str(p).strip())
        baseline = app.main_baseline if isinstance(app.main_baseline, Mapping) else None
        main_tests = int(baseline["tests_run"]) if baseline and baseline.get("tests_run") is not None else None
        check_cmd = str(app.check_command).strip() if app.check_command else None
        return sensitive, main_tests, check_cmd
    finally:
        db.close()


def _changed_py_test_paths(diff_files: Sequence[DiffFile]) -> Tuple[str, ...]:
    paths: List[str] = []
    for df in diff_files:
        for p in _paths_of(df):
            if p.lower().endswith(".py") and _is_test_path(p) and p not in paths:
                paths.append(p)
        if len(paths) >= MAX_SEC08_AST_FILES:
            break
    return tuple(paths[:MAX_SEC08_AST_FILES])


def _base_unreadable_sec08(detail: str, fallback_cmd: Optional[str]) -> Dict[str, Any]:
    return {
        "verdict": VERDICT_ERROR,
        "passed": False,
        "escalates_to_sensitive": True,
        "base_check_cmd": fallback_cmd,
        "base_config_sha256": None,
        "pr_attempted_harness_override": False,
        "finding_codes": ["base_config_unreadable"],
        "findings": [{"code": "base_config_unreadable", "severity": "error", "path": APP_YAML_PATH, "detail": detail}],
        "elapsed_ms": 0.0,
    }


async def _load_base_provider_best_effort(
    workspace_id: UUID,
    repo: str,
    base_sha: Optional[str],
    extra_paths: Sequence[str] = (),
) -> Tuple[Optional[Any], Optional[str]]:
    if not base_sha:
        return None, None
    address = parse_pull_request_url(f"https://{GITHUB_HOST}/{repo}/pull/1")
    if address is None:
        return None, None
    from services.pdlc.base_ref_files import BaseRefError, fetch_github_base_files

    paths = tuple(dict.fromkeys([APP_YAML_PATH, *extra_paths]))
    try:
        provider = await fetch_github_base_files(
            workspace_id, address.owner, address.repo, base_sha, paths, raise_on_error=True,
        )
        return provider, None
    except BaseRefError as exc:
        return None, str(exc)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        return None, f"Failed to read base-branch files: {exc}"


async def _load_head_test_files(
    workspace_id: UUID, repo: str, head_sha: Optional[str], test_paths: Sequence[str],
) -> Optional[Dict[str, str]]:
    if not head_sha or not test_paths:
        return None
    address = parse_pull_request_url(f"https://{GITHUB_HOST}/{repo}/pull/1")
    if address is None:
        return None
    from services.pdlc.base_ref_files import fetch_github_base_files

    try:
        head_prov = await fetch_github_base_files(
            workspace_id, address.owner, address.repo, head_sha, test_paths, raise_on_error=False,
        )
        out = {p: txt for p in test_paths if (txt := head_prov.read_text(p)) is not None}
        return out or None
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return None


async def _run_live_sec08(
    workspace_id: UUID,
    repo: str,
    diff_files: Sequence[DiffFile],
    eff_base_sha: Optional[str],
    pinned_commit: Optional[str],
    check_cmd: Optional[str],
) -> Dict[str, Any]:
    test_paths = _changed_py_test_paths(diff_files)
    loaded = await _load_base_provider_best_effort(workspace_id, repo, eff_base_sha, test_paths)
    if isinstance(loaded, tuple):
        base_provider, base_read_err = loaded
    else:
        base_provider, base_read_err = loaded, None
    if base_read_err:
        return _base_unreadable_sec08(base_read_err, check_cmd)
    head_files = await _load_head_test_files(workspace_id, repo, pinned_commit, test_paths)
    return evaluate_test_integrity(
        diff_files,
        base_ref_provider=base_provider,
        base_sha=eff_base_sha,
        head_sha=pinned_commit,
        fallback_check_command=check_cmd,
        head_files=head_files,
    )


async def evaluate_pr_risk(
    workspace_id: UUID,
    *,
    app_ref: str,
    repo: str,
    pull_number: int,
    commit: Optional[str] = None,
    base_sha: Optional[str] = None,
    tests_run: Optional[int] = None,
    check_outcome: Optional[str] = None,
) -> Dict[str, Any]:
    """Fetch PR diff via workspace GitHub reader, run SEC-08, and evaluate deterministic risk."""
    pinned_commit: Optional[str] = None
    if commit is not None and str(commit).strip():
        try:
            pinned_commit = validate_commit_sha(str(commit).strip())
        except SandboxError as exc:
            raise RiskEvaluationError(str(exc)) from None
    pr_tests_run = int(tests_run) if tests_run is not None and int(tests_run) >= 0 else None
    clean_outcome = str(check_outcome).strip() if check_outcome else None
    sensitive_paths, main_tests_run, check_cmd = await asyncio.to_thread(_load_app_risk_context, workspace_id, app_ref)
    diff_files, truncated, has_binary, detected_base_sha = await fetch_pr_diff_with_base(
        workspace_id, repo, pull_number, expected_commit=pinned_commit,
    )
    eff_base_sha = str(base_sha or detected_base_sha or "").strip() or None
    sec08 = await _run_live_sec08(workspace_id, repo, diff_files, eff_base_sha, pinned_commit, check_cmd)
    result = evaluate_risk(
        diff_files,
        app_sensitive_paths=sensitive_paths,
        main_tests_run=main_tests_run,
        pr_tests_run=pr_tests_run,
        diff_truncated=truncated,
        has_binary=has_binary,
        check_outcome=clean_outcome,
        sec08_result=sec08,
    )
    return {
        "tier": result.tier,
        "is_sensitive": result.is_sensitive,
        "reasons": "\n".join(result.reasons),
        "changed_tests": "\n".join(result.changed_tests),
        "base_sha": eff_base_sha,
        "test_integrity": sec08,
    }
