"""PRD-321 US-104: `app.check` workflow check, 5-way test outcome classification, and main baseline."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import posixpath
import re
import shlex
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.database.database import SessionLocal
from core.models.pdlc_apps import (
    DEFAULT_TIMEOUT_SECONDS,
    PDLC_LEVEL_CHECKABLE,
    PDLC_LEVEL_CONNECTED,
    PdlcApp,
)
from core.models.sandbox_sessions import (
    OWNER_KIND_WORKFLOW_CHECK,
    STATUS_ACTIVE,
    STATUS_PROVISIONING,
    SandboxSession,
)
from services.native_github import find_workspace_github_app
from services.pdlc.app_yaml import AppYamlError, validate_command_string, validate_relative_repo_path
from services.pdlc.junit import JUnitParseError, JUnitSummary, parse_junit_xml
from services.sandbox.manager import SandboxManager
from services.sandbox.protocol import (
    ExecJobStatus,
    SandboxError,
    SandboxPolicyError,
    truncate_output,
    validate_commit_sha,
)

logger = logging.getLogger(__name__)


class AppCheckRunningError(RuntimeError):
    """Raised when an async sandbox check is still running and should be polled again."""

OUTCOME_PASSED = "passed"
OUTCOME_PASSED_UNCOUNTED = "passed (uncounted)"
OUTCOME_FAILED = "failed"
OUTCOME_NO_TESTS = "no tests found"
OUTCOME_COULD_NOT_CHECK = "could not check"
# What the log of a check that could not be made begins with, when we know why.
TOOK_TOO_LONG, CANCELLED, SETUP_FAILED = "App check timed out", "App check was cancelled", "Setup command failed"
NO_COMMAND, NO_FORKS = "App has no check_command", "Pull requests from forks are disabled"
_KNOWN_CAUSES = (TOOK_TOO_LONG, CANCELLED, SETUP_FAILED, NO_COMMAND)
ALL_CHECK_OUTCOMES = (
    OUTCOME_PASSED,
    OUTCOME_PASSED_UNCOUNTED,
    OUTCOME_FAILED,
    OUTCOME_NO_TESTS,
    OUTCOME_COULD_NOT_CHECK,
)

MAX_LOG_BYTES = 8 * 1024
DEFAULT_CHECK_IMAGE = "python:3.12-slim"
PYTEST_NO_TESTS_EXIT_CODE = 5
MAX_SETUP_SYNC_TIMEOUT_S = 100
RUNNING_MESSAGE = "Running app checks in sandbox"

_SECRET_PATTERNS = (
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{16,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\b(?:glpat|glptt|gldt|glrt)-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"(?i)(private-token\s*:\s*)[^\s\"']+"),
    re.compile(r"\bgtok_[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bdckr_pat_[A-Za-z0-9._-]{8,}\b"),
    re.compile(r"\bcfut_[A-Za-z0-9._-]{8,}\b"),
    re.compile(r"\b(?:sk|pk)_(?:live|test)_[A-Za-z0-9]{12,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"x-access-token:[^\s@]+@", re.IGNORECASE),
    re.compile(r"(?i)(authorization\s*:\s*(?:bearer|basic|token)\s+)[^\s\"']+"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(r"(?i)(https?://[^/\s:@]+:)[^/\s@]+@"),
    re.compile(r"(?i)((?:password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)\s*[=:]\s*)[^\s\"'&;]+"),
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*"),
)


def _build_manager() -> SandboxManager:
    """Factory hook (monkeypatched in tests)."""
    return SandboxManager()


def redact_secrets(text: str) -> str:
    """Scrub tokens, private keys, and credentials before persisting or returning check logs."""
    cleaned = text or ""
    for pattern in _SECRET_PATTERNS:
        if pattern.groups >= 1:
            cleaned = pattern.sub(r"\1[REDACTED]", cleaned)
        else:
            cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned


def redact_and_bound_log(
    stdout: str = "",
    stderr: str = "",
    *,
    prefix: str = "",
    max_bytes: int = MAX_LOG_BYTES,
) -> str:
    """Combine, redact secrets from, and strictly bound sandbox logs to ``<= max_bytes``."""
    parts = [p for p in (prefix.strip(), (stdout or "").strip(), (stderr or "").strip()) if p]
    combined = "\n".join(parts)
    redacted = redact_secrets(combined)
    bounded, _ = truncate_output(redacted, max_bytes=max_bytes)
    return bounded


def _answer(
    *,
    outcome: str,
    commit: str,
    counted: bool = False,
    tests_run: int = 0,
    failed_count: int = 0,
    failed_tests: Iterable[str] = (),
    main_failed_tests: Iterable[str] = (),
    new_failed_tests: Iterable[str] = (),
    log: str = "",
) -> Dict[str, Any]:
    return {
        "outcome": outcome,
        "passed": outcome == OUTCOME_PASSED,
        "counted": bool(counted),
        "commit": commit,
        "tests_run": int(tests_run),
        "failed_count": int(failed_count),
        "failed_tests": "\n".join(failed_tests),
        "main_failed_tests": "\n".join(main_failed_tests),
        "new_failed_tests": "\n".join(new_failed_tests),
        "log": redact_and_bound_log(log),
    }


def _could_not_check(commit: str, reason: str) -> Dict[str, Any]:
    return _answer(outcome=OUTCOME_COULD_NOT_CHECK, commit=commit, log=reason)


def find_pdlc_app(db: Session, workspace_id: UUID, ref: str) -> Optional[PdlcApp]:
    """Resolve a workspace PDLC app by UUID, exact ``owner/repo``, or name."""
    cleaned = str(ref or "").strip()
    if not cleaned:
        return None
    try:
        app_uuid = UUID(cleaned)
    except ValueError:
        app_uuid = None
    if app_uuid is not None:
        by_id = db.query(PdlcApp).filter(PdlcApp.workspace_id == workspace_id, PdlcApp.id == app_uuid).first()
        if by_id is not None:
            return by_id
    by_repo = (
        db.query(PdlcApp)
        .filter(PdlcApp.workspace_id == workspace_id, PdlcApp.repository == cleaned)
        .order_by(PdlcApp.folder.asc())
        .first()
    )
    if by_repo is not None:
        return by_repo
    return (
        db.query(PdlcApp)
        .filter(PdlcApp.workspace_id == workspace_id, PdlcApp.name == cleaned)
        .first()
    )


_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_SHELL_PUNCT_CHARS = ";&|<>()"
_SHELL_OPERATOR_TOKENS = frozenset({"&&", "||", ";", "|", ">", ">>", "<", ">&", "<&", ">|", "(", ")"})


def _needs_shell(command: str, parts: List[str]) -> bool:
    """True when a validated sandbox command uses shell chaining, redirects, grouping, or env assignments."""
    if _ENV_ASSIGN_RE.match(parts[0]):
        return True
    lexer = shlex.shlex(command, posix=True, punctuation_chars=_SHELL_PUNCT_CHARS)
    lexer.whitespace_split = True
    lexer.commenters = ""
    return any(
        tok in _SHELL_OPERATOR_TOKENS or (all(ch in _SHELL_PUNCT_CHARS for ch in tok) and any(ch in ";&|<>" for ch in tok))
        for tok in lexer
    )


def _command_to_argv(command: str) -> Tuple[str, ...]:
    try:
        cleaned = validate_command_string(command, field="command")
    except AppYamlError as exc:
        raise SandboxError(str(exc)) from None
    if not cleaned:
        raise SandboxError("Command cannot be empty.")
    try:
        parts = shlex.split(cleaned)
        needs_shell = bool(parts) and _needs_shell(cleaned, parts)
    except ValueError as exc:
        raise SandboxError(f"Invalid command syntax: {exc}") from None
    if not parts:
        raise SandboxError("Command cannot be empty.")
    if needs_shell:
        return ("sh", "-c", cleaned)
    return tuple(parts)


def _is_pytest_command(command: Optional[str]) -> bool:
    if not command:
        return False
    lowered = command.lower()
    return "pytest" in lowered or "py.test" in lowered


def _repo_cwd(folder: Optional[str]) -> str:
    try:
        clean = validate_relative_repo_path(str(folder or "."), field="folder", allow_dot=True)
    except AppYamlError as exc:
        raise SandboxError(str(exc)) from None
    return "repo" if clean == "." else posixpath.normpath(f"repo/{clean}")


def _junit_artifact_path(folder: Optional[str], junit_report_path: Optional[str]) -> Optional[str]:
    if not junit_report_path or not str(junit_report_path).strip():
        return None
    try:
        rel = validate_relative_repo_path(str(junit_report_path), field="junit_report_path", allow_dot=False)
    except AppYamlError as exc:
        raise SandboxError(str(exc)) from None
    return posixpath.normpath(f"{_repo_cwd(folder)}/{rel}")


def _diff_against_main_baseline(
    failed_tests: Tuple[str, ...], main_baseline: Optional[Mapping[str, Any]],
) -> Tuple[List[str], List[str]]:
    raw_main = (main_baseline or {}).get("failing_tests") or ()
    main_set = {str(item) for item in raw_main if str(item)}
    on_main = [t for t in failed_tests if t in main_set]
    new_only = [t for t in failed_tests if t not in main_set]
    return on_main, new_only


def _classify_with_junit(
    commit: str,
    exit_code: Optional[int],
    junit: JUnitSummary,
    main_baseline: Optional[Mapping[str, Any]],
    log: str,
) -> Dict[str, Any]:
    on_main, new_only = _diff_against_main_baseline(junit.failed_tests, main_baseline)
    failed_total = junit.failures + junit.errors
    if failed_total > 0 or (exit_code is not None and exit_code not in (0, PYTEST_NO_TESTS_EXIT_CODE)):
        return _answer(
            outcome=OUTCOME_FAILED,
            commit=commit,
            counted=True,
            tests_run=junit.tests_run,
            failed_count=failed_total,
            failed_tests=junit.failed_tests,
            main_failed_tests=on_main,
            new_failed_tests=new_only,
            log=log,
        )
    if junit.tests_run == 0 or junit.skipped >= junit.tests_run:
        return _answer(outcome=OUTCOME_NO_TESTS, commit=commit, counted=True, tests_run=0, log=log)
    if exit_code != 0:
        return _answer(
            outcome=OUTCOME_FAILED,
            commit=commit,
            counted=True,
            tests_run=junit.tests_run,
            failed_count=failed_total,
            failed_tests=junit.failed_tests,
            main_failed_tests=on_main,
            new_failed_tests=new_only,
            log=log,
        )
    return _answer(outcome=OUTCOME_PASSED, commit=commit, counted=True, tests_run=junit.tests_run, log=log)


def classify_check_result(
    *,
    commit: str,
    status: ExecJobStatus,
    check_command: str,
    junit: Optional[JUnitSummary],
    main_baseline: Optional[Mapping[str, Any]] = None,
    extra_note: str = "",
) -> Dict[str, Any]:
    """Classify sandbox exec + optional JUnit XML into one of the 5 locked outcomes (PRD-321 §4.2)."""
    log = redact_and_bound_log(status.stdout, status.stderr, prefix=extra_note)
    if status.status in ("timed_out", "cancelled"):
        prefix = f"{TOOK_TOO_LONG if status.status == 'timed_out' else CANCELLED}."
        return _could_not_check(commit, f"{prefix}\n{log}".strip())

    exit_code = status.exit_code
    if junit is not None:
        return _classify_with_junit(commit, exit_code, junit, main_baseline, log)

    if exit_code == PYTEST_NO_TESTS_EXIT_CODE and _is_pytest_command(check_command):
        return _answer(outcome=OUTCOME_NO_TESTS, commit=commit, counted=True, tests_run=0, log=log)
    if exit_code == 0:
        return _answer(outcome=OUTCOME_PASSED_UNCOUNTED, commit=commit, counted=False, tests_run=0, log=log)
    return _answer(outcome=OUTCOME_FAILED, commit=commit, counted=False, tests_run=0, failed_count=0, log=log)


def record_main_baseline(
    db: Session, app: PdlcApp, check_answer: Mapping[str, Any],
) -> Dict[str, Any]:
    """Record main-branch baseline and promote ``connected`` -> ``checkable`` ONLY on counted pass."""
    failed_list = [line for line in str(check_answer.get("failed_tests") or "").splitlines() if line]
    log = str(check_answer.get("log") or "").lstrip()
    baseline = {
        "commit": str(check_answer.get("commit") or ""),
        "outcome": str(check_answer.get("outcome") or OUTCOME_COULD_NOT_CHECK),
        "passed": bool(check_answer.get("passed")),
        "counted": bool(check_answer.get("counted")),
        "tests_run": int(check_answer.get("tests_run") or 0),
        "failing_tests": failed_list,
        "why": next((cause for cause in _KNOWN_CAUSES if log.startswith(cause)), None),
        "settings": settings_mark(app),
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    app.main_baseline = baseline
    if app.level == PDLC_LEVEL_CONNECTED and baseline["outcome"] == OUTCOME_PASSED:
        app.level = PDLC_LEVEL_CHECKABLE
    db.flush()
    return baseline


def app_tag_of(app_id: UUID) -> str:
    """How the name of every check of this app begins."""
    return f"chk-{str(app_id).replace('-', '')[:8]}"


# What decides which of an app's tests are run, how, and whether we can count them.
_RUNS_BY = (
    "default_branch", "folder", "setup_command", "check_command", "junit_report_path", "sandbox_image", "timeout_seconds", "allow_forks",
    "package_mirror_url", "allow_public_registries")


def settings_mark(app: Optional[PdlcApp]) -> str:
    """The same for two checks that ran with the same settings. Empty for an app that is gone."""
    if app is None:
        return ""
    return hashlib.sha256(json.dumps([getattr(app, one) for one in _RUNS_BY]).encode()).hexdigest()[:16]


def settings_changed(kept: Any, app: PdlcApp) -> bool:
    """Whether the app's settings are others now than a check ran with. A check that did not keep its mark says nothing about it."""
    return bool(kept) and kept != settings_mark(app)


def _check_task_id(app_id: UUID, run_id: UUID, commit: str) -> str:
    run_tag = str(run_id).replace("-", "")[:12]
    return f"{app_tag_of(app_id)}-{commit[:12]}-{run_tag}"


def _find_active_check_session(
    db: Session,
    workspace_id: UUID,
    run_id: UUID,
    commit: str,
    task_id: str,
    *,
    owner_kind: str = OWNER_KIND_WORKFLOW_CHECK,
) -> Optional[SandboxSession]:
    return (
        db.query(SandboxSession)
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


async def _read_optional_junit(
    manager: SandboxManager,
    db: Session,
    workspace_id: UUID,
    session_id: str,
    app: PdlcApp,
) -> Tuple[Optional[JUnitSummary], str]:
    try:
        artifact_path = _junit_artifact_path(app.folder, app.junit_report_path)
    except SandboxError as exc:
        return None, f"Invalid JUnit report path ({exc})."
    if not artifact_path:
        return None, ""
    try:
        artifacts = await manager.read_artifacts(
            db, workspace_id=workspace_id, session_id=session_id, paths=[artifact_path],
        )
    except SandboxError as exc:
        logger.info("JUnit artifact '%s' unavailable: %s", artifact_path, exc)
        return None, f"JUnit report unavailable ({exc})."
    raw_xml = artifacts.get(artifact_path)
    if not raw_xml:
        return None, ""
    try:
        return parse_junit_xml(raw_xml), ""
    except JUnitParseError as exc:
        return None, f"JUnit report could not be parsed ({exc})."


async def _finalize_check(
    manager: SandboxManager,
    db: Session,
    workspace_id: UUID,
    session: SandboxSession,
    app: PdlcApp,
    commit: str,
    status: ExecJobStatus,
) -> Dict[str, Any]:
    junit: Optional[JUnitSummary] = None
    note = ""
    if status.status not in ("timed_out", "cancelled"):
        junit, note = await _read_optional_junit(manager, db, workspace_id, str(session.id), app)
    try:
        await manager.destroy_session(db, workspace_id=workspace_id, session_id=str(session.id))
    except Exception:  # noqa: BLE001 — reaper handles any straggler
        logger.warning("Failed destroying workflow_check sandbox %s after completion", session.id)
    return classify_check_result(
        commit=commit,
        status=status,
        check_command=app.check_command or "",
        junit=junit,
        main_baseline=app.main_baseline,
        extra_note=note,
    )


async def _poll_or_finalize(
    manager: SandboxManager,
    db: Session,
    workspace_id: UUID,
    session: SandboxSession,
    app: PdlcApp,
    commit: str,
) -> Dict[str, Any]:
    try:
        status = await manager.poll_exec(
            db, workspace_id=workspace_id, session_id=str(session.id), job_id=str(session.active_exec_job_id),
        )
    except SandboxError as exc:
        await _destroy_best_effort(manager, db, workspace_id, str(session.id))
        return _could_not_check(commit, f"Sandbox polling failed: {exc}")
    if status.status == "running":
        raise AppCheckRunningError(RUNNING_MESSAGE)
    return await _finalize_check(manager, db, workspace_id, session, app, commit, status)


async def _destroy_best_effort(manager: SandboxManager, db: Session, workspace_id: UUID, session_id: str) -> None:
    try:
        await manager.destroy_session(db, workspace_id=workspace_id, session_id=session_id)
    except Exception:  # noqa: BLE001 — reaper handles cleanup
        logger.warning("Best-effort destroy failed for sandbox %s", session_id)


def _sandbox_egress_for_app(app: PdlcApp) -> Tuple[str, Optional[str], bool]:
    if app.package_mirror_url or app.allow_public_registries:
        return "mirror_allowlist", app.package_mirror_url, bool(app.allow_public_registries)
    return "proxy_only", None, False


async def _provision_and_start(
    manager: SandboxManager,
    db: Session,
    workspace_id: UUID,
    run_id: UUID,
    app: PdlcApp,
    commit: str,
    *,
    task_id: str,
    owner_kind: str = OWNER_KIND_WORKFLOW_CHECK,
) -> Dict[str, Any]:
    egress_mode, mirror_url, allow_public = _sandbox_egress_for_app(app)
    found_gh = find_workspace_github_app(db, workspace_id)
    credential_id = int(found_gh[0].id) if found_gh is not None else None
    timeout_s = int(app.timeout_seconds or DEFAULT_TIMEOUT_SECONDS)
    try:
        session, grant = await manager.create_session(
            db,
            workspace_id=workspace_id,
            task_id=task_id,
            image_ref=app.sandbox_image or DEFAULT_CHECK_IMAGE,
            repo=app.repository,
            credential_id=credential_id,
            allow_write=False,
            egress_mode=egress_mode,
            ttl_seconds=timeout_s + 120,
            owner_kind=owner_kind,
            workflow_run_id=run_id,
            package_mirror_url=mirror_url,
            allow_public_registries=allow_public,
        )
    except (SandboxPolicyError, SandboxError) as exc:
        return _could_not_check(commit, str(exc))

    session.checked_commit = commit
    db.commit()
    return await _sync_setup_and_run(manager, db, workspace_id, session, grant, app, commit, timeout_s)


async def _sync_setup_and_run(
    manager: SandboxManager,
    db: Session,
    workspace_id: UUID,
    session: SandboxSession,
    grant: Any,
    app: PdlcApp,
    commit: str,
    timeout_s: int,
) -> Dict[str, Any]:
    try:
        cwd = _repo_cwd(app.folder)
        await manager.sync_repo(
            db, workspace_id=workspace_id, session_id=str(session.id),
            grant=grant, base_ref=app.default_branch, checkout_commit=commit,
        )
        # Rule 3 / US-102: revoke Git access BEFORE any untrusted repository code runs.
        await manager.revoke_git_access(db, workspace_id=workspace_id, session_id=str(session.id))
        if app.setup_command:
            setup_res = await manager.exec(
                db, workspace_id=workspace_id, session_id=str(session.id),
                argv=_command_to_argv(app.setup_command), cwd=cwd,
                timeout_s=min(timeout_s, MAX_SETUP_SYNC_TIMEOUT_S),
            )
            if setup_res.exit_code != 0:
                await _destroy_best_effort(manager, db, workspace_id, str(session.id))
                msg = redact_and_bound_log(
                    setup_res.stdout, setup_res.stderr,
                    prefix=f"{SETUP_FAILED} (exit {setup_res.exit_code}).",
                )
                return _could_not_check(commit, msg)
        started = await manager.start_exec(
            db, workspace_id=workspace_id, session_id=str(session.id),
            argv=_command_to_argv(app.check_command or ""), cwd=cwd, timeout_s=timeout_s,
        )
        session.active_exec_job_id = started.job_id
        db.commit()
    except (SandboxPolicyError, SandboxError) as exc:
        await _destroy_best_effort(manager, db, workspace_id, str(session.id))
        return _could_not_check(commit, str(exc))
    except BaseException:
        await _destroy_best_effort(manager, db, workspace_id, str(session.id))
        raise
    return await _poll_or_finalize(manager, db, workspace_id, session, app, commit)


async def execute_app_check(
    db: Session,
    *,
    workspace_id: UUID,
    run_id: UUID,
    app_ref: str,
    commit: str,
    is_fork: bool = False,
    owner_kind: str = OWNER_KIND_WORKFLOW_CHECK,
    manager: Optional[SandboxManager] = None,
    poll_only: bool = False,
) -> Optional[Dict[str, Any]]:
    """Run or resume polling an async run-owned sandbox check for ``(app_ref, commit)``."""
    raw_commit = str(commit or "").strip()
    try:
        clean_commit = validate_commit_sha(raw_commit)
    except SandboxError as exc:
        return _could_not_check(raw_commit, str(exc))

    app = find_pdlc_app(db, workspace_id, app_ref)
    if app is None:
        return _could_not_check(clean_commit, f"PDLC app '{app_ref}' not found in this workspace.")
    if is_fork and not app.allow_forks:
        return _could_not_check(clean_commit, f"{NO_FORKS} for this app.")
    if not (app.check_command or "").strip():
        return _could_not_check(clean_commit, f"{NO_COMMAND} configured.")

    mgr = manager or _build_manager()
    task_id = _check_task_id(app.id, run_id, clean_commit)
    existing = _find_active_check_session(db, workspace_id, run_id, clean_commit, task_id, owner_kind=owner_kind)
    if existing is not None:
        if existing.active_exec_job_id:
            return await _poll_or_finalize(mgr, db, workspace_id, existing, app, clean_commit)
        if poll_only:
            return None
        await _destroy_best_effort(mgr, db, workspace_id, str(existing.id))
    elif poll_only:
        return None
    return await _provision_and_start(
        mgr, db, workspace_id, run_id, app, clean_commit, task_id=task_id, owner_kind=owner_kind,
    )


def _list_active_check_sessions(workspace_id: UUID, run_id: UUID) -> List[Tuple[str, str, Optional[str]]]:
    db = SessionLocal()
    try:
        rows = (
            db.query(SandboxSession.id, SandboxSession.status, SandboxSession.active_exec_job_id)
            .filter(
                SandboxSession.workspace_id == workspace_id,
                SandboxSession.workflow_run_id == run_id,
                SandboxSession.owner_kind == OWNER_KIND_WORKFLOW_CHECK,
                SandboxSession.status.in_((STATUS_ACTIVE, STATUS_PROVISIONING)),
            )
            .all()
        )
        return [(str(r[0]), str(r[1]), str(r[2]) if r[2] else None) for r in rows]
    finally:
        db.close()


async def cancel_run_check_sandboxes(
    workspace_id: UUID, run_id: UUID, *, manager: Optional[SandboxManager] = None,
) -> int:
    """Destroy any active/provisioning ``workflow_check`` sandbox bound to ``run_id``."""
    targets = await asyncio.to_thread(_list_active_check_sessions, workspace_id, run_id)
    if not targets:
        return 0
    db = await asyncio.to_thread(SessionLocal)
    destroyed = 0
    try:
        mgr = manager or _build_manager()
        for sid, status, job_id in targets:
            if status == STATUS_ACTIVE and job_id:
                try:
                    await mgr.cancel_exec(db, workspace_id=workspace_id, session_id=sid, job_id=job_id)
                except Exception:  # noqa: BLE001 — destroy still proceeds
                    logger.debug("cancel_exec ignored during take_back for sandbox %s", sid)
            await _destroy_best_effort(mgr, db, workspace_id, sid)
            destroyed += 1
    finally:
        await asyncio.to_thread(db.close)
    return destroyed
