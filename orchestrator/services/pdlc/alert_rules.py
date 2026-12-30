"""PRD-321 US-304: Traceable alert rules & runbook verification inside read-only no-network sandboxes.

Security invariants:
- Runs strictly inside a run-owned ``workflow_check`` sandbox with ``allow_write=False`` and
  ``egress_mode="proxy_only"`` (no outbound network).
- App-discriminated task ID prefix ``alr-`` so sandboxes never collide with ``chk-`` or ``bld-``.
- Exact 40-char commit checkout followed immediately by ``revoke_git_access`` BEFORE any script
  or custom ``alert_test_command`` executes.
- Rejects any symlink or path escaping ``/workspace`` for ``alert_rules_path`` and ``runbook_path``.
- Fails closed on zero rule files, invalid YAML/schema, missing ``promtool`` when ``*_test.yml``
  files are present, or non-zero exit from ``promtool`` / ``alert_test_command``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import posixpath
import shlex
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Dict, Mapping, Optional, Tuple, TypeVar
from uuid import UUID

from sqlalchemy.orm import Session

from core.database.database import SessionLocal
from core.models.pdlc_apps import DEFAULT_TIMEOUT_SECONDS, PdlcApp
from core.models.sandbox_sessions import OWNER_KIND_WORKFLOW_CHECK, STATUS_ACTIVE, SandboxSession
from services.native_github import find_workspace_github_app
from services.pdlc.app_check import (
    DEFAULT_CHECK_IMAGE,
    AppCheckRunningError,
    find_pdlc_app,
    redact_and_bound_log,
)
from services.pdlc.app_yaml import AppYamlError, validate_build_command, validate_relative_repo_path
from services.sandbox.manager import SandboxManager
from services.sandbox.protocol import (
    ExecJobStatus,
    SandboxError,
    SandboxPathError,
    SandboxPolicyError,
    validate_commit_sha,
)

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

ALERT_OUTCOME_PASSED = "passed"
ALERT_OUTCOME_SKIPPED = "skipped"
ALERT_OUTCOME_FAILED = "failed"
ALERT_OUTCOME_COULD_NOT_CHECK = "could not check"
DEFAULT_RUNBOOK_PATH = "docs/runbook.md"
DEFAULT_ALERT_RULES_PATH = "ops/alerts.yml"
ALL_ALERT_OUTCOMES = (
    ALERT_OUTCOME_PASSED,
    ALERT_OUTCOME_SKIPPED,
    ALERT_OUTCOME_FAILED,
    ALERT_OUTCOME_COULD_NOT_CHECK,
)
ALERT_RUNNING_MESSAGE = "Checking alert rules in sandbox"
JSON_RESULT_PREFIX = "AUTOMATOS_ALERT_RULES_JSON:"
NO_PROMTOOL_FOR_TESTS_MSG = (
    "Alert rule test files require promtool in the sandbox image or an explicit alert_test_command."
)

# Deterministic sandbox runner receiving positional args:
#   $1 = alert_rules_path (relative to repo folder)
#   $2 = runbook_path (relative to repo folder, or "")
#   $3 = require_runbook ("1" or "0")
#   $4 = custom_cmd_argv_json (JSON array of strings, or "")
#   $5 = workspace_root override (defaults to "/workspace" in sandboxes)
_ALERT_RULES_SANDBOX_SCRIPT = r"""
import json, os, re, shutil, subprocess, sys

MARKER = "AUTOMATOS_ALERT_RULES_JSON:"
DURATION_RE = re.compile(r"^([0-9]+(y|w|d|h|m|s|ms))+$")
MAX_RULE_FILES = 200
MAX_RULE_FILE_BYTES = 1024 * 1024
NO_PROMTOOL_MSG = "Alert rule test files require promtool in the sandbox image or an explicit alert_test_command."

def emit(passed, rules_checked, tests_run, runbook_found, why, extra_log=""):
    payload = {
        "passed": bool(passed),
        "rules_checked": int(rules_checked),
        "tests_run": int(tests_run),
        "runbook_found": bool(runbook_found),
        "why": str(why or ""),
    }
    if extra_log:
        print(extra_log)
    print(MARKER + json.dumps(payload, sort_keys=True))
    sys.exit(0 if passed else 1)

def _assert_inside(real_target, real_boundary, label):
    if real_target != real_boundary and not real_target.startswith(real_boundary + os.sep):
        raise ValueError(f"{label} escapes repository boundary.")

def assert_safe_cwd(cwd, ws_root, app_folder=""):
    repo_root = os.path.join(ws_root, "repo")
    if os.path.islink(repo_root):
        raise ValueError("Repository root must not be a symlink.")
    real_repo = os.path.realpath(repo_root)
    real_ws = os.path.realpath(ws_root)
    _assert_inside(real_repo, real_ws, "repo_root")
    if app_folder and app_folder != ".":
        assert_safe_relpath(repo_root, real_repo, app_folder, "folder")
    rel_cwd = os.path.relpath(cwd, repo_root)
    if rel_cwd == ".." or rel_cwd.startswith(".." + os.sep):
        raise ValueError("Working directory escapes repository root.")
    cur = repo_root
    if rel_cwd != ".":
        for part in rel_cwd.split(os.sep):
            if part in ("", "."):
                continue
            cur = os.path.join(cur, part)
            if os.path.islink(cur):
                raise ValueError(f"App folder traverses a symlink ({rel_cwd}).")
    _assert_inside(os.path.realpath(cwd), real_repo, "cwd")
    return real_repo

def assert_safe_relpath(base_dir, real_repo, rel_path, label):
    if not rel_path or rel_path.startswith("/") or "\\" in rel_path:
        raise ValueError(f"{label} must be a relative path inside the repository.")
    cur = base_dir
    for part in rel_path.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise ValueError(f"{label} escapes repository root.")
        cur = os.path.join(cur, part)
        if os.path.islink(cur):
            raise ValueError(f"{label} must not traverse or point to a symlink ({rel_path}).")
    _assert_inside(os.path.realpath(cur), real_repo, label)
    return cur

def assert_tree_contained(target, real_repo):
    if os.path.islink(target):
        raise ValueError(f"Symlink forbidden at {target}")
    _assert_inside(os.path.realpath(target), real_repo, "alert_rules_path")
    if not os.path.isdir(target):
        return
    seen = 0
    for root, dirs, files in os.walk(target, followlinks=False):
        dirs.sort()
        for d in dirs:
            p = os.path.join(root, d)
            if os.path.islink(p):
                raise ValueError(f"Symlink directory forbidden under alert_rules_path: {p}")
            _assert_inside(os.path.realpath(p), real_repo, "alert_rules_path")
        for name in sorted(files):
            p = os.path.join(root, name)
            if os.path.islink(p):
                raise ValueError(f"Symlink file forbidden under alert_rules_path: {p}")
            _assert_inside(os.path.realpath(p), real_repo, "alert_rules_path")
            seen += 1
            if seen > MAX_RULE_FILES * 5:
                raise ValueError(f"alert_rules_path contains too many files (limit {MAX_RULE_FILES * 5}).")

def collect_yaml_files(target, real_repo):
    assert_tree_contained(target, real_repo)
    if os.path.isfile(target):
        if os.path.getsize(target) > MAX_RULE_FILE_BYTES:
            raise ValueError(f"{target}: exceeds maximum rule file size ({MAX_RULE_FILE_BYTES} bytes).")
        return [target]
    if not os.path.isdir(target):
        raise ValueError(f"alert_rules_path does not exist: {target}")
    found = []
    for root, dirs, files in os.walk(target, followlinks=False):
        dirs.sort()
        for name in sorted(files):
            if not name.endswith((".yml", ".yaml")):
                continue
            p = os.path.join(root, name)
            if os.path.getsize(p) > MAX_RULE_FILE_BYTES:
                raise ValueError(f"{p}: exceeds maximum rule file size ({MAX_RULE_FILE_BYTES} bytes).")
            found.append(p)
            if len(found) > MAX_RULE_FILES:
                raise ValueError(f"Too many alert rule YAML files (limit {MAX_RULE_FILES}).")
    return found

def validate_yaml_rules(rule_files, yaml_mod):
    count = 0
    for path in rule_files:
        if os.path.getsize(path) > MAX_RULE_FILE_BYTES:
            raise ValueError(f"{path}: exceeds maximum rule file size ({MAX_RULE_FILE_BYTES} bytes).")
        with open(path, "r", encoding="utf-8") as fh:
            doc = yaml_mod.safe_load(fh.read())
        if not isinstance(doc, dict) or not isinstance(doc.get("groups"), list) or not doc["groups"]:
            raise ValueError(f"{path}: expected non-empty top-level 'groups' list.")
        for g_idx, group in enumerate(doc["groups"]):
            if not isinstance(group, dict) or not isinstance(group.get("name"), str) or not group["name"].strip():
                raise ValueError(f"{path}: group #{g_idx} missing non-empty 'name'.")
            rules = group.get("rules")
            if not isinstance(rules, list) or not rules:
                raise ValueError(f"{path}: group '{group['name']}' missing non-empty 'rules' list.")
            for r_idx, rule in enumerate(rules):
                if not isinstance(rule, dict):
                    raise ValueError(f"{path}: rule #{r_idx} in group '{group['name']}' must be a mapping.")
                has_alert = "alert" in rule
                has_record = "record" in rule
                if not has_alert and not has_record:
                    raise ValueError(f"{path}: rule #{r_idx} in group '{group['name']}' must declare 'alert' or 'record'.")
                if has_alert and (not isinstance(rule.get("alert"), str) or not rule["alert"].strip()):
                    raise ValueError(f"{path}: rule #{r_idx} in group '{group['name']}' has empty 'alert' name.")
                if has_record and (not isinstance(rule.get("record"), str) or not rule["record"].strip()):
                    raise ValueError(f"{path}: rule #{r_idx} in group '{group['name']}' has empty 'record' name.")
                expr = rule.get("expr")
                if not isinstance(expr, str) or not expr.strip():
                    raise ValueError(f"{path}: rule #{r_idx} in group '{group['name']}' missing non-empty 'expr'.")
                for_dur = rule.get("for")
                if for_dur is not None and (not isinstance(for_dur, str) or not DURATION_RE.match(for_dur.strip())):
                    raise ValueError(f"{path}: rule #{r_idx} in group '{group['name']}' has invalid Prometheus duration for={for_dur!r}.")
                for map_key in ("labels", "annotations"):
                    if map_key in rule and rule[map_key] is not None and not isinstance(rule[map_key], dict):
                        raise ValueError(f"{path}: rule #{r_idx} '{map_key}' must be a mapping.")
                count += 1
    return count

def main():
    alert_path = sys.argv[1]
    runbook_path = sys.argv[2]
    require_runbook = sys.argv[3] == "1"
    custom_cmd_json = sys.argv[4]
    ws_root = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] else "/workspace"
    app_folder = sys.argv[6] if len(sys.argv) > 6 else ""
    cwd = os.getcwd()
    runbook_found = False

    try:
        real_repo = assert_safe_cwd(cwd, ws_root, app_folder)
        if runbook_path:
            rb = assert_safe_relpath(cwd, real_repo, runbook_path, "runbook_path")
            if os.path.isfile(rb):
                runbook_found = True
            elif require_runbook:
                emit(False, 0, 0, False, f"Runbook file '{runbook_path}' not found.")
        elif require_runbook:
            emit(False, 0, 0, False, "App has no runbook_path configured.")

        target = assert_safe_relpath(cwd, real_repo, alert_path, "alert_rules_path")
        if not os.path.exists(target):
            emit(False, 0, 0, runbook_found, f"alert_rules_path '{alert_path}' not found.")

        all_files = collect_yaml_files(target, real_repo)
        test_files = [p for p in all_files if p.endswith(("_test.yml", "_test.yaml"))]
        rule_files = [p for p in all_files if p not in test_files]
        if not rule_files:
            emit(False, 0, 0, runbook_found, f"No alert rule YAML files found under '{alert_path}'.")

        yaml_mod = None
        try:
            import yaml as yaml_mod
        except ImportError:
            yaml_mod = None

        if custom_cmd_json:
            rules_checked = validate_yaml_rules(rule_files, yaml_mod) if yaml_mod is not None else len(rule_files)
            argv = json.loads(custom_cmd_json)
            res = subprocess.run(argv, capture_output=True, text=True)
            combined = "\n".join(p for p in (res.stdout.strip(), res.stderr.strip()) if p)
            if res.returncode != 0:
                emit(False, rules_checked, 0, runbook_found, f"alert_test_command failed (exit {res.returncode}).", combined)
            emit(True, rules_checked, max(len(test_files), 1), runbook_found, "", combined)

        promtool = shutil.which("promtool")
        if yaml_mod is None and promtool is None:
            emit(False, 0, 0, runbook_found, "Sandbox image lacks both PyYAML and promtool to validate alert rules.")

        rules_checked = validate_yaml_rules(rule_files, yaml_mod) if yaml_mod is not None else len(rule_files)
        logs = []
        tests_run = 0
        if promtool:
            chk = subprocess.run([promtool, "check", "rules", *rule_files], capture_output=True, text=True)
            logs.extend(p for p in (chk.stdout.strip(), chk.stderr.strip()) if p)
            if chk.returncode != 0:
                emit(False, rules_checked, 0, runbook_found, f"promtool check rules failed (exit {chk.returncode}).", "\n".join(logs))
            if test_files:
                tst = subprocess.run([promtool, "test", "rules", *test_files], capture_output=True, text=True)
                logs.extend(p for p in (tst.stdout.strip(), tst.stderr.strip()) if p)
                if tst.returncode != 0:
                    emit(False, rules_checked, len(test_files), runbook_found, f"promtool test rules failed (exit {tst.returncode}).", "\n".join(logs))
                tests_run = len(test_files)
        elif test_files:
            emit(False, rules_checked, 0, runbook_found, NO_PROMTOOL_MSG)

        emit(True, rules_checked, tests_run, runbook_found, "", "\n".join(logs))
    except Exception as exc:
        emit(False, 0, 0, runbook_found, str(exc))

if __name__ == "__main__":
    main()
""".strip()


@dataclass(frozen=True)
class _AlertPlan:
    app_id: UUID
    repository: str
    folder: str
    default_branch: str
    sandbox_image: str
    timeout_seconds: int
    credential_id: Optional[int]
    commit: str
    task_id: str
    config_fingerprint: str
    owner_kind: str
    alert_rules_path: str
    runbook_path: str
    require_runbook: bool
    argv: Tuple[str, ...]


def alert_config_fingerprint(app: PdlcApp) -> str:
    """Stable SHA-256 fingerprint over the app's effective observability & sandbox alert-check configuration."""
    payload = json.dumps(
        [
            str(app.folder or "."),
            str(app.runbook_path or ""),
            str(app.alert_rules_path or ""),
            str(app.alert_test_command or ""),
            str(app.sandbox_image or ""),
        ],
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _build_manager() -> SandboxManager:
    """Factory hook (monkeypatched in tests)."""
    return SandboxManager()


def _alert_task_id(app_id: UUID, run_id: UUID, commit: str, config_fingerprint: str) -> str:
    app_tag = app_id.hex[:8]
    run_short = run_id.hex[:12]
    return f"alr-{app_tag}-{run_short}-{commit[:12]}-{config_fingerprint[:12]}"


def _alert_answer(
    *,
    outcome: str,
    commit: str,
    rules_checked: int = 0,
    tests_run: int = 0,
    runbook_found: bool = False,
    log: str = "",
    why: str = "",
    config_fingerprint: str = "",
) -> Dict[str, Any]:
    return {
        "outcome": outcome,
        "passed": outcome in (ALERT_OUTCOME_PASSED, ALERT_OUTCOME_SKIPPED),
        "skipped": outcome == ALERT_OUTCOME_SKIPPED,
        "commit": commit,
        "rules_checked": int(rules_checked),
        "tests_run": int(tests_run),
        "runbook_found": bool(runbook_found),
        "log": redact_and_bound_log(log),
        "why": str(why or "")[:500],
        "config_fingerprint": config_fingerprint,
    }


def _could_not_check(commit: str, reason: str, *, log: str = "", config_fingerprint: str = "") -> Dict[str, Any]:
    return _alert_answer(
        outcome=ALERT_OUTCOME_COULD_NOT_CHECK,
        commit=commit,
        log=log or reason,
        why=reason,
        config_fingerprint=config_fingerprint,
    )


def _repo_cwd(folder: Optional[str]) -> str:
    try:
        clean = validate_relative_repo_path(str(folder or "."), field="folder", allow_dot=True)
    except AppYamlError as exc:
        raise SandboxError(str(exc)) from None
    return "repo" if clean == "." else posixpath.normpath(f"repo/{clean}")


def _run_sync_with_session(fn: Callable[..., _T], *args: Any) -> _T:
    sess = SessionLocal()
    try:
        return fn(sess, *args)
    finally:
        sess.close()


async def _run_db(db: Optional[Session], fn: Callable[..., _T], *args: Any) -> _T:
    if db is not None:
        return fn(db, *args)
    return await asyncio.to_thread(_run_sync_with_session, fn, *args)


@asynccontextmanager
async def _scoped_db(db: Optional[Session]) -> AsyncIterator[Session]:
    if db is not None:
        yield db
        return
    sess = await asyncio.to_thread(SessionLocal)
    try:
        yield sess
    finally:
        await asyncio.to_thread(sess.close)


def _build_alert_argv(
    alert_rules_path: str,
    runbook_path: str,
    *,
    folder: str = ".",
    require_runbook: bool,
    alert_test_command: Optional[str],
) -> Tuple[str, ...]:
    cmd_json = ""
    if alert_test_command:
        clean_cmd = validate_build_command(alert_test_command, field="alert_test_command")
        if clean_cmd:
            cmd_json = json.dumps(shlex.split(clean_cmd))
    return (
        "python3",
        "-I",
        "-c",
        _ALERT_RULES_SANDBOX_SCRIPT,
        alert_rules_path,
        runbook_path,
        "1" if require_runbook else "0",
        cmd_json,
        "/workspace",
        folder,
    )


def _make_alert_plan(
    db: Session,
    workspace_id: UUID,
    run_id: UUID,
    app: PdlcApp,
    clean_commit: str,
    owner_kind: str,
    alert_path: str,
    runbook_path: str,
    verify_runbook: bool,
    argv: Tuple[str, ...],
) -> _AlertPlan:
    found_gh = find_workspace_github_app(db, workspace_id)
    credential_id = int(found_gh[0].id) if found_gh is not None else None
    cfg_fp = alert_config_fingerprint(app)
    return _AlertPlan(
        app_id=app.id,
        repository=str(app.repository),
        folder=str(app.folder or "."),
        default_branch=str(app.default_branch or "main"),
        sandbox_image=str(app.sandbox_image or DEFAULT_CHECK_IMAGE),
        timeout_seconds=int(app.timeout_seconds or DEFAULT_TIMEOUT_SECONDS),
        credential_id=credential_id,
        commit=clean_commit,
        task_id=_alert_task_id(app.id, run_id, clean_commit, cfg_fp),
        config_fingerprint=cfg_fp,
        owner_kind=owner_kind,
        alert_rules_path=alert_path,
        runbook_path=runbook_path,
        require_runbook=verify_runbook,
        argv=argv,
    )


def _preflight_sync(
    db: Session,
    workspace_id: UUID,
    run_id: UUID,
    app_ref: str,
    clean_commit: str,
    is_fork: bool,
    require_configured: bool,
    verify_runbook: bool,
    owner_kind: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[_AlertPlan]]:
    app = find_pdlc_app(db, workspace_id, app_ref)
    if app is None:
        return _could_not_check(clean_commit, f"PDLC app '{app_ref}' not found in this workspace."), None
    if not (app.alert_rules_path or "").strip():
        outcome = ALERT_OUTCOME_FAILED if require_configured else ALERT_OUTCOME_SKIPPED
        return _alert_answer(outcome=outcome, commit=clean_commit, why="App has no alert_rules_path configured."), None
    if is_fork and not app.allow_forks:
        return _could_not_check(
            clean_commit, "Alert rules checks for fork pull requests are disabled for this app.",
        ), None
    try:
        alert_path = validate_relative_repo_path(app.alert_rules_path, field="alert_rules_path", allow_dot=False)
        runbook_path = (
            validate_relative_repo_path(app.runbook_path, field="runbook_path", allow_dot=False)
            if (app.runbook_path or "").strip()
            else ""
        )
        argv = _build_alert_argv(
            alert_path,
            runbook_path,
            folder=str(app.folder or "."),
            require_runbook=verify_runbook,
            alert_test_command=app.alert_test_command,
        )
    except AppYamlError as exc:
        return _could_not_check(clean_commit, str(exc)), None
    plan = _make_alert_plan(
        db, workspace_id, run_id, app, clean_commit, owner_kind, alert_path, runbook_path, verify_runbook, argv,
    )
    return None, plan


def _find_active_alert_session_sync(
    db: Session, workspace_id: UUID, run_id: UUID, commit: str, task_id: str, owner_kind: str,
) -> Optional[Tuple[str, Optional[str]]]:
    row = (
        db.query(SandboxSession.id, SandboxSession.active_exec_job_id)
        .filter(
            SandboxSession.workspace_id == workspace_id,
            SandboxSession.workflow_run_id == run_id,
            SandboxSession.owner_kind == owner_kind,
            SandboxSession.status == STATUS_ACTIVE,
            SandboxSession.checked_commit == commit,
            SandboxSession.task_id == task_id,
        )
        .order_by(SandboxSession.created_at.desc())
        .first()
    )
    if row is None:
        return None
    return str(row[0]), (str(row[1]) if row[1] else None)


def _update_session_fields_sync(
    db: Session, session_id: str, checked_commit: Optional[str] = None, active_exec_job_id: Optional[str] = None,
) -> None:
    row = db.query(SandboxSession).filter(SandboxSession.id == UUID(session_id)).first()
    if row is None:
        return
    if checked_commit is not None:
        row.checked_commit = checked_commit
    if active_exec_job_id is not None:
        row.active_exec_job_id = active_exec_job_id
    db.commit()


async def _destroy_best_effort(
    manager: SandboxManager, db: Optional[Session], workspace_id: UUID, session_id: str,
) -> None:
    try:
        async with _scoped_db(db) as sess:
            await manager.destroy_session(sess, workspace_id=workspace_id, session_id=session_id)
    except Exception:  # noqa: BLE001 — reaper handles stragglers
        logger.warning("Best-effort destroy failed for alert-rules sandbox %s", session_id)


def _split_stdout_payload(raw_stdout: str) -> Tuple[Optional[Mapping[str, Any]], str]:
    parsed: Optional[Mapping[str, Any]] = None
    log_lines = []
    for line in raw_stdout.splitlines():
        if not line.startswith(JSON_RESULT_PREFIX):
            log_lines.append(line)
            continue
        try:
            loaded = json.loads(line[len(JSON_RESULT_PREFIX) :])
        except ValueError:
            log_lines.append(line)
            continue
        if isinstance(loaded, Mapping):
            parsed = loaded
        else:
            log_lines.append(line)
    return parsed, "\n".join(log_lines)


def parse_alert_rules_output(commit: str, status: ExecJobStatus, *, config_fingerprint: str = "") -> Dict[str, Any]:
    """Parse structured JSON summary and bounded log from sandbox execution."""
    parsed, stdout_log = _split_stdout_payload(status.stdout or "")
    clean_log = redact_and_bound_log(stdout_log, status.stderr or "")

    if status.status in ("timed_out", "cancelled"):
        msg = "Alert rules check timed out." if status.status == "timed_out" else "Alert rules check was cancelled."
        return _could_not_check(commit, msg, log=f"{msg}\n{clean_log}".strip(), config_fingerprint=config_fingerprint)

    if parsed is None:
        if status.exit_code == 0:
            return _could_not_check(
                commit,
                "Alert rules check exited 0 without structured verification output.",
                log=clean_log,
                config_fingerprint=config_fingerprint,
            )
        return _alert_answer(
            outcome=ALERT_OUTCOME_FAILED,
            commit=commit,
            log=clean_log,
            why=f"Alert rules check failed with exit code {status.exit_code}.",
            config_fingerprint=config_fingerprint,
        )

    passed = bool(parsed.get("passed")) and status.exit_code == 0
    return _alert_answer(
        outcome=ALERT_OUTCOME_PASSED if passed else ALERT_OUTCOME_FAILED,
        commit=commit,
        rules_checked=int(parsed.get("rules_checked") or 0),
        tests_run=int(parsed.get("tests_run") or 0),
        runbook_found=bool(parsed.get("runbook_found")),
        log=clean_log,
        why="" if passed else str(parsed.get("why") or f"Alert rules check failed (exit {status.exit_code})."),
        config_fingerprint=config_fingerprint,
    )


async def _poll_or_finalize(
    manager: SandboxManager,
    db: Optional[Session],
    workspace_id: UUID,
    session_id: str,
    job_id: str,
    *,
    plan: _AlertPlan,
) -> Dict[str, Any]:
    try:
        async with _scoped_db(db) as sess:
            status = await manager.poll_exec(
                sess, workspace_id=workspace_id, session_id=session_id, job_id=job_id,
            )
    except (SandboxError, SandboxPathError) as exc:
        await _destroy_best_effort(manager, db, workspace_id, session_id)
        return _could_not_check(plan.commit, f"Sandbox polling failed: {exc}", config_fingerprint=plan.config_fingerprint)
    except BaseException:
        await _destroy_best_effort(manager, db, workspace_id, session_id)
        raise
    if status.status == "running":
        raise AppCheckRunningError(ALERT_RUNNING_MESSAGE)
    try:
        return parse_alert_rules_output(plan.commit, status, config_fingerprint=plan.config_fingerprint)
    finally:
        await _destroy_best_effort(manager, db, workspace_id, session_id)


async def _sync_and_start(
    manager: SandboxManager,
    db: Optional[Session],
    workspace_id: UUID,
    session_id: str,
    grant: Any,
    *,
    plan: _AlertPlan,
) -> Dict[str, Any]:
    try:
        cwd = _repo_cwd(plan.folder)
        async with _scoped_db(db) as sess:
            await manager.sync_repo(
                sess, workspace_id=workspace_id, session_id=session_id,
                grant=grant, base_ref=plan.default_branch, checkout_commit=plan.commit,
            )
        async with _scoped_db(db) as sess:
            await manager.revoke_git_access(sess, workspace_id=workspace_id, session_id=session_id)
        async with _scoped_db(db) as sess:
            started = await manager.start_exec(
                sess, workspace_id=workspace_id, session_id=session_id,
                argv=plan.argv, cwd=cwd, timeout_s=plan.timeout_seconds,
            )
        await _run_db(db, _update_session_fields_sync, session_id, None, started.job_id)
    except (SandboxPolicyError, SandboxPathError, SandboxError) as exc:
        await _destroy_best_effort(manager, db, workspace_id, session_id)
        return _could_not_check(plan.commit, str(exc))
    except BaseException:
        await _destroy_best_effort(manager, db, workspace_id, session_id)
        raise
    return await _poll_or_finalize(manager, db, workspace_id, session_id, started.job_id, plan=plan)


async def _provision_and_start(
    manager: SandboxManager,
    db: Optional[Session],
    workspace_id: UUID,
    run_id: UUID,
    *,
    plan: _AlertPlan,
) -> Dict[str, Any]:
    try:
        async with _scoped_db(db) as sess:
            session, grant = await manager.create_session(
                sess,
                workspace_id=workspace_id,
                task_id=plan.task_id,
                image_ref=plan.sandbox_image,
                repo=plan.repository,
                credential_id=plan.credential_id,
                allow_write=False,
                egress_mode="proxy_only",
                ttl_seconds=plan.timeout_seconds + 120,
                owner_kind=plan.owner_kind,
                workflow_run_id=run_id,
                package_mirror_url=None,
                allow_public_registries=False,
            )
            session_id = str(session.id)
    except (SandboxPolicyError, SandboxPathError, SandboxError) as exc:
        return _could_not_check(plan.commit, str(exc))

    try:
        await _run_db(db, _update_session_fields_sync, session_id, plan.commit, None)
        return await _sync_and_start(manager, db, workspace_id, session_id, grant, plan=plan)
    except AppCheckRunningError:
        raise
    except BaseException:
        await _destroy_best_effort(manager, db, workspace_id, session_id)
        raise


async def execute_alert_rules_check(
    db: Optional[Session],
    *,
    workspace_id: UUID,
    run_id: UUID,
    app_ref: str,
    commit: str,
    is_fork: bool = False,
    require_configured: bool = False,
    verify_runbook: bool = False,
    owner_kind: str = OWNER_KIND_WORKFLOW_CHECK,
    manager: Optional[SandboxManager] = None,
) -> Dict[str, Any]:
    """Run or resume polling an alert-rules check inside a read-only no-network sandbox."""
    raw_commit = str(commit or "").strip()
    try:
        clean_commit = validate_commit_sha(raw_commit)
    except SandboxError as exc:
        return _could_not_check(raw_commit, str(exc))

    early, plan = await _run_db(
        db,
        _preflight_sync,
        workspace_id,
        run_id,
        app_ref,
        clean_commit,
        is_fork,
        require_configured,
        verify_runbook,
        owner_kind,
    )
    if early is not None or plan is None:
        return early or _could_not_check(clean_commit, "Alert rules check preflight failed.")

    mgr = manager or _build_manager()
    existing = await _run_db(
        db, _find_active_alert_session_sync, workspace_id, run_id, plan.commit, plan.task_id, plan.owner_kind,
    )
    if existing is not None:
        existing_sid, existing_job = existing
        if existing_job:
            return await _poll_or_finalize(mgr, db, workspace_id, existing_sid, existing_job, plan=plan)
        await _destroy_best_effort(mgr, db, workspace_id, existing_sid)
    return await _provision_and_start(mgr, db, workspace_id, run_id, plan=plan)
