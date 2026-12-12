"""PRD-273 US-273-09 (§5.5 / §8-Q6) — server-side workspace move CLI.

For archives larger than the browser upload cap (``WORKSPACE_IMPORT_MAX_UPLOAD_MB``) or automated
server migrations, run inside the backend container:

    python -m scripts.workspace_move preview /path/to/file.automatos-workspace
    python -m scripts.workspace_move import  /path/to/file.automatos-workspace
    python -m scripts.workspace_move export  /path/to/out.automatos-workspace

Passphrases are accepted via ``--passphrase-stdin`` (recommended so secrets stay out of process
listings), ``--passphrase``, or an interactive prompt when stdin is a TTY.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple
from uuid import UUID, uuid4

from sqlalchemy import text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core import editions
from core.models.workspace_move import FAILED, IMPORT, READY, RUNNING, WorkspaceMoveJob
from services.workspace_move.auto_part import WorkspaceGone
from services.workspace_move.crypto import WrongPassphrase
from services.workspace_move.export import write_workspace_file
from services.workspace_move.import_jobs import ACTIVE_INDEX, FAILED_GENERIC, ImportBusy, fail_stale_imports
from services.workspace_move.importer import import_workspace_file
from services.workspace_move.preview import preview_workspace_file
from services.workspace_move.reader import ImportValidationError, PassphraseRequired
from services.workspace_move.rules import resolve_categories
from services.workspace_move.writer import ExportTooLarge

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_REFUSED = 2
MIN_PASSPHRASE_LENGTH = 12


def _open_session() -> Session:
    from core.database.database import SessionLocal

    return SessionLocal()


def _open_export_session() -> Session:
    """Open a REPEATABLE READ snapshot session so all tables export at a consistent moment."""
    db = _open_session()
    db.connection(execution_options={"isolation_level": "REPEATABLE READ"})
    return db


def _add_cli_audit(
    db: Session,
    workspace_id: UUID,
    action: str,
    explicit_user_id: Optional[int],
    attributed_user_id: Optional[int],
    **details: Any,
) -> None:
    """Attach an audit entry to ``db``'s current transaction (fail-closed on commit)."""
    from core.workspaces.audit import AuditService

    actor_type = "user" if explicit_user_id is not None else "system"
    AuditService(db).add(
        workspace_id=str(workspace_id),
        user_id=explicit_user_id,
        actor_type=actor_type,
        action=action,
        resource_type="workspace",
        resource_id=str(workspace_id),
        details={"source": "cli", "attributed_user_id": attributed_user_id, **details},
    )


def _resolve_passphrase(args: argparse.Namespace) -> Optional[str]:
    if getattr(args, "passphrase_stdin", False):
        if sys.stdin.isatty():
            return getpass.getpass("Passphrase: ") or None
        return sys.stdin.readline().rstrip("\r\n") or None
    raw = getattr(args, "passphrase", None)
    if raw:
        print(
            "Warning: --passphrase exposes the secret in process arguments; prefer --passphrase-stdin.",
            file=sys.stderr,
        )
        return str(raw)
    return None


def _parse_categories(raw: Optional[str]) -> Optional[Tuple[str, ...]]:
    if not raw or not raw.strip():
        return None
    parts = tuple(item.strip() for item in raw.split(",") if item.strip())
    return parts or None


def _resolve_workspace_id(db: Session, requested: Optional[str]) -> UUID:
    if requested:
        ws_id = UUID(requested)
        row = db.execute(
            text("SELECT id FROM workspaces WHERE id = :id AND deleted_at IS NULL"), {"id": ws_id},
        ).first()
        if row is None:
            raise ValueError(f"Active workspace {ws_id} not found.")
        return ws_id
    rows = db.execute(
        text("SELECT id FROM workspaces WHERE deleted_at IS NULL ORDER BY created_at ASC LIMIT 2")
    ).fetchall()
    if len(rows) == 1:
        return UUID(str(rows[0][0]))
    if not rows:
        raise ValueError("No active workspace found on this install.")
    raise ValueError("Multiple workspaces exist on this install. Pass --workspace-id <uuid>.")


def _resolve_importer_user(db: Session, workspace_id: UUID, requested: Optional[int]) -> Optional[int]:
    if requested is not None:
        member = db.execute(
            text(
                "SELECT u.id FROM users u "
                "JOIN workspaces w ON w.id = :ws AND w.deleted_at IS NULL "
                "LEFT JOIN workspace_members m ON m.workspace_id = w.id AND m.user_id = u.id AND m.is_active = true "
                "WHERE u.id = :uid AND (w.owner_id = u.id OR m.user_id IS NOT NULL)"
            ),
            {"ws": workspace_id, "uid": requested},
        ).scalar()
        if member is None:
            raise ValueError(f"User {requested} is not an active member of workspace {workspace_id}.")
        return int(member)
    owner = db.execute(text("SELECT owner_id FROM workspaces WHERE id = :id"), {"id": workspace_id}).scalar()
    if owner is not None:
        return int(owner)
    first_user = db.execute(text("SELECT id FROM users WHERE is_active = true ORDER BY id ASC LIMIT 1")).scalar()
    return int(first_user) if first_user is not None else None


def _claim_cli_import_job(
    db: Session,
    workspace_id: UUID,
    explicit_user_id: Optional[int],
    attributed_user_id: Optional[int],
    path: Path,
    categories: Optional[Tuple[str, ...]],
    encrypted: bool,
) -> UUID:
    """Take the partial-unique-index import lock and write a fail-closed ``started`` audit row atomically."""
    chosen = resolve_categories(categories)
    now = datetime.now(timezone.utc)
    fail_stale_imports(db, now, workspace_id)
    job_id = uuid4()
    job = WorkspaceMoveJob(
        id=job_id,
        workspace_id=workspace_id,
        kind=IMPORT,
        status=RUNNING,
        started_at=now,
        categories=list(chosen),
        encrypted=encrypted,
        requested_by=explicit_user_id,
        file_name=path.name[:255],
        size_bytes=path.stat().st_size,
        summary={"categories": {}, "reindex": {"total": 0, "completed": 0, "failed": 0, "status": "running"}},
    )
    db.add(job)
    _add_cli_audit(
        db, workspace_id, "workspace_move:import", explicit_user_id, attributed_user_id,
        event="started", job_id=str(job_id), categories=list(chosen), encrypted=encrypted,
    )
    try:
        db.commit()
    except IntegrityError as conflict:
        db.rollback()
        if getattr(getattr(conflict.orig, "diag", None), "constraint_name", None) != ACTIVE_INDEX:
            raise
        raise ImportBusy("This workspace already has an import in progress.") from conflict
    return job_id


def _assert_cli_job_running(job_id: UUID) -> None:
    """Stop the CLI import before the next category if the lock row was marked stale or failed."""
    chk_db = _open_session()
    try:
        row = chk_db.get(WorkspaceMoveJob, job_id, populate_existing=True)
        if row is None or row.status != RUNNING:
            raise RuntimeError("Import job is no longer running (lock expired or cancelled).")
    finally:
        chk_db.close()


def _finish_cli_import_job(
    job_id: UUID,
    workspace_id: UUID,
    explicit_user_id: Optional[int],
    attributed_user_id: Optional[int],
    status: str,
    *,
    summary: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
) -> None:
    """Release the CLI import lock and log the ``finished`` audit row on a fresh session."""
    values: Dict[str, Any] = {"status": status, "finished_at": datetime.now(timezone.utc), "error": error}
    if summary is not None:
        values["summary"] = summary
    close_db = _open_session()
    try:
        done = close_db.execute(
            update(WorkspaceMoveJob)
            .where(WorkspaceMoveJob.id == job_id, WorkspaceMoveJob.status == RUNNING)
            .values(**values),
            execution_options={"synchronize_session": False},
        ).rowcount
        if done:
            cats = {
                k: v.get("status")
                for k, v in ((summary or {}).get("categories") or {}).items()
                if isinstance(v, dict)
            }
            _add_cli_audit(
                close_db, workspace_id, "workspace_move:import", explicit_user_id, attributed_user_id,
                event="finished", job_id=str(job_id), status=status, categories=cats, has_error=bool(error),
            )
        close_db.commit()
    finally:
        close_db.close()


def _print_reconnect(reconnect: Dict[str, Any], heading: str) -> None:
    if not (reconnect.get("apps") or reconnect.get("channels")):
        return
    print(heading)
    if reconnect.get("apps"):
        print(f"  - Apps: {', '.join(reconnect['apps'])}")
    if reconnect.get("channels"):
        print(f"  - Channels: {', '.join(reconnect['channels'])}")


def _print_preview(preview_dict: Dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(preview_dict, indent=2))
        return
    src = preview_dict["source"]
    print(f"Workspace file: {src.get('workspace_name')} ({src.get('workspace_id')})")
    print(f"Source edition: {src.get('edition')} | Exported: {preview_dict.get('exported_at')}")
    print(f"Encrypted: {'yes' if preview_dict['encrypted'] else 'no'}")
    print("Categories & row counts:")
    for cat, count in (preview_dict["counts"].get("rows") or {}).items():
        print(f"  - {cat}: {count} rows")
    print(f"  - files: {preview_dict['counts'].get('files', 0)}")
    print(f"  - durable memories: {preview_dict['counts'].get('durable_memory', 0)}")
    print(f"  - field memories: {preview_dict['counts'].get('field_memory', 0)}")
    if preview_dict["unresolved"]:
        print("Unresolved on this install:")
        for item in preview_dict["unresolved"]:
            print(f"  - [{item['kind']}] {item['name']}: {item.get('detail', '')}")
    _print_reconnect(preview_dict["reconnect"], "Reconnect after import:")


def _print_import_summary(summary: Dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(summary, indent=2))
        return
    print("\nImport complete:")
    for cat, info in (summary.get("categories") or {}).items():
        status_label = info.get("status", "unknown")
        print(f"  - {cat}: {status_label} (inserted={info.get('inserted', 0)}, updated={info.get('updated', 0)}, skipped={info.get('skipped', 0)})")
    reindex = summary.get("reindex") or {}
    if reindex.get("total", 0) > 0:
        print(f"Re-indexing: {reindex.get('completed', 0)} of {reindex.get('total', 0)} documents (failed={reindex.get('failed', 0)})")
    _print_reconnect(summary.get("reconnect") or {}, "Reconnect on this install:")


def _prompt_if_encrypted(db: Session, path: Path, passphrase: Optional[str]) -> Optional[str]:
    if passphrase is not None:
        return passphrase
    pre = preview_workspace_file(db, path, passphrase=None)
    if not pre.passphrase_required:
        return None
    if sys.stdin.isatty():
        return getpass.getpass("Passphrase: ")
    raise PassphraseRequired()


def _cmd_preview(args: argparse.Namespace) -> int:
    path = Path(args.file)
    if not path.is_file():
        print(f"File not found: {path}", file=sys.stderr)
        return EXIT_ERROR
    passphrase = _resolve_passphrase(args)
    db = _open_session()
    try:
        result = preview_workspace_file(db, path, passphrase=passphrase)
        _print_preview(result.to_dict(), args.json)
        return EXIT_OK
    except (ImportValidationError, WrongPassphrase) as err:
        print(f"Validation failed: {err}", file=sys.stderr)
        return EXIT_REFUSED
    except OSError as err:
        print(f"Could not read archive {path}: {err}", file=sys.stderr)
        return EXIT_ERROR
    finally:
        db.close()


def _run_locked_import(
    db: Session,
    job_id: UUID,
    ws_id: UUID,
    user_id: Optional[int],
    path: Path,
    categories: Optional[Tuple[str, ...]],
    passphrase: Optional[str],
    args: argparse.Namespace,
) -> int:
    def _on_cat(cat: str, info: Dict[str, Any]) -> None:
        if not args.json:
            print(f"[{cat}] {info.get('status')} (inserted={info.get('inserted', 0)}, updated={info.get('updated', 0)})")

    def _on_reindex(progress: Dict[str, Any]) -> None:
        if not args.json and progress.get("total", 0) > 0:
            print(f"Re-indexing: {progress['completed']} of {progress['total']} documents")

    final_status, final_summary, final_error = FAILED, None, FAILED_GENERIC
    try:
        outcome = import_workspace_file(
            db, ws_id, path, importer_user_id=user_id, categories=categories,
            passphrase=passphrase, run_reindex=not args.no_reindex,
            on_category=_on_cat, on_reindex_progress=_on_reindex,
            before_category=lambda _cat: _assert_cli_job_running(job_id),
        )
        final_summary = outcome.to_summary()
        final_status = READY if outcome.all_succeeded else FAILED
        final_error = None if outcome.all_succeeded else "One or more categories failed during import."
        _print_import_summary(final_summary, args.json)
        return EXIT_OK if outcome.all_succeeded else EXIT_ERROR
    except (ImportValidationError, WrongPassphrase, ValueError) as err:
        final_error = str(err)[:500]
        print(f"Import refused: {err}", file=sys.stderr)
        return EXIT_REFUSED
    except OSError as err:
        final_error = str(err)[:500]
        print(f"Import failed reading archive: {err}", file=sys.stderr)
        return EXIT_ERROR
    finally:
        db.rollback()
        _finish_cli_import_job(
            job_id, ws_id, args.user_id, user_id, final_status, summary=final_summary, error=final_error,
        )


def _cmd_import(args: argparse.Namespace) -> int:
    if not editions.current().workspace_import:
        print("Workspace import is available on self-hosted installs only.", file=sys.stderr)
        return EXIT_REFUSED
    path = Path(args.file)
    if not path.is_file():
        print(f"File not found: {path}", file=sys.stderr)
        return EXIT_ERROR
    db = _open_session()
    try:
        ws_id = _resolve_workspace_id(db, args.workspace_id)
        user_id = _resolve_importer_user(db, ws_id, args.user_id)
        passphrase = _prompt_if_encrypted(db, path, _resolve_passphrase(args))
        categories = _parse_categories(args.categories)
        job_id = _claim_cli_import_job(db, ws_id, args.user_id, user_id, path, categories, bool(passphrase))
        return _run_locked_import(db, job_id, ws_id, user_id, path, categories, passphrase, args)
    except (ImportBusy, ImportValidationError, WrongPassphrase, ValueError) as err:
        print(f"Import refused: {err}", file=sys.stderr)
        return EXIT_REFUSED
    except OSError as err:
        print(f"Could not read archive {path}: {err}", file=sys.stderr)
        return EXIT_ERROR
    finally:
        db.close()


def _write_export_atomic(
    ws_id: UUID, user_id: Optional[int], out_path: Path,
    categories: Optional[Tuple[str, ...]], passphrase: Optional[str],
) -> Dict[str, Any]:
    """Stream export from a REPEATABLE READ snapshot into a 0600 temp file and atomically replace."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    export_db = _open_export_session()
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=out_path.parent, prefix=".workspace-move-", suffix=".tmp", delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            result = write_workspace_file(
                export_db, ws_id, tmp, categories=categories, passphrase=passphrase,
                exported_by=f"user:{user_id}" if user_id is not None else "cli",
            )
        os.replace(tmp_path, out_path)
        tmp_path = None
        return result.summary
    finally:
        export_db.rollback()
        export_db.close()
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _cmd_export(args: argparse.Namespace) -> int:
    out_path = Path(args.file)
    passphrase = _resolve_passphrase(args)
    if passphrase is not None and len(passphrase) < MIN_PASSPHRASE_LENGTH:
        print(f"Passphrase must be at least {MIN_PASSPHRASE_LENGTH} characters.", file=sys.stderr)
        return EXIT_REFUSED
    categories = _parse_categories(args.categories)
    db = _open_session()
    try:
        ws_id = _resolve_workspace_id(db, args.workspace_id)
        user_id = _resolve_importer_user(db, ws_id, args.user_id)
        chosen = resolve_categories(categories)
        _add_cli_audit(
            db, ws_id, "workspace_move:export", args.user_id, user_id,
            categories=list(chosen), encrypted=bool(passphrase),
        )
        db.commit()
        summary = _write_export_atomic(ws_id, args.user_id, out_path, categories, passphrase)
        if args.json:
            print(json.dumps({"file": str(out_path), "summary": summary}, indent=2))
        else:
            print(f"Exported workspace {ws_id} -> {out_path}")
            print(f"Summary: {json.dumps(summary)}")
        return EXIT_OK
    except (ValueError, ExportTooLarge, WorkspaceGone, OSError) as err:
        print(f"Export failed: {err}", file=sys.stderr)
        return EXIT_ERROR
    finally:
        db.close()


def _add_passphrase_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--passphrase", default=None, help="Archive passphrase (or use --passphrase-stdin).")
    group.add_argument("--passphrase-stdin", action="store_true", help="Read passphrase from stdin.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.workspace_move",
        description="Export, preview, or import an Automatos workspace archive.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prev = sub.add_parser("preview", help="Validate and preview a .automatos-workspace file.")
    p_prev.add_argument("file", help="Path to the .automatos-workspace archive.")
    _add_passphrase_args(p_prev)
    p_prev.add_argument("--json", action="store_true", help="Output JSON.")

    p_imp = sub.add_parser("import", help="Import a .automatos-workspace file into this self-hosted install.")
    p_imp.add_argument("file", help="Path to the .automatos-workspace archive.")
    p_imp.add_argument("--workspace-id", default=None, help="Target workspace UUID (optional on single-workspace local installs).")
    p_imp.add_argument("--user-id", type=int, default=None, help="Target importing user ID (defaults to workspace owner).")
    p_imp.add_argument("--categories", default=None, help="Comma-separated categories to import (Auto is always included).")
    _add_passphrase_args(p_imp)
    p_imp.add_argument("--no-reindex", action="store_true", help="Skip synchronous RAG document re-indexing.")
    p_imp.add_argument("--json", action="store_true", help="Output JSON summary.")

    p_exp = sub.add_parser("export", help="Export a workspace to a .automatos-workspace file.")
    p_exp.add_argument("file", help="Destination path for the .automatos-workspace archive.")
    p_exp.add_argument("--workspace-id", default=None, help="Source workspace UUID.")
    p_exp.add_argument("--user-id", type=int, default=None, help="User ID recorded as exporter.")
    p_exp.add_argument("--categories", default=None, help="Comma-separated categories to export.")
    _add_passphrase_args(p_exp)
    p_exp.add_argument("--json", action="store_true", help="Output JSON summary.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    handlers = {"preview": _cmd_preview, "import": _cmd_import, "export": _cmd_export}
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
