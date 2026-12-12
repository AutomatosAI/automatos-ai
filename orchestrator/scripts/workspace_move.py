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
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from core import editions
from core.models.workspace_move import ACTIVE_STATUSES, IMPORT, WorkspaceMoveJob
from services.workspace_move.auto_part import WorkspaceGone
from services.workspace_move.crypto import WrongPassphrase
from services.workspace_move.export import write_workspace_file
from services.workspace_move.import_jobs import fail_stale_imports
from services.workspace_move.importer import import_workspace_file
from services.workspace_move.preview import preview_workspace_file
from services.workspace_move.reader import ImportValidationError, PassphraseRequired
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


def _audit(db: Session, workspace_id: UUID, action: str, user_id: Optional[int], **details: Any) -> None:
    from core.workspaces.audit import AuditService

    AuditService(db).log(
        workspace_id=str(workspace_id), user_id=user_id, action=action,
        resource_type="workspace", resource_id=str(workspace_id), details={"source": "cli", **details},
    )


def _resolve_passphrase(args: argparse.Namespace) -> Optional[str]:
    if getattr(args, "passphrase_stdin", False):
        return sys.stdin.readline().rstrip("\r\n") or None
    raw = getattr(args, "passphrase", None)
    return str(raw) if raw else None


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
        exists = db.execute(text("SELECT id FROM users WHERE id = :id"), {"id": requested}).scalar()
        if exists is None:
            raise ValueError(f"User {requested} not found.")
        return int(exists)
    owner = db.execute(text("SELECT owner_id FROM workspaces WHERE id = :id"), {"id": workspace_id}).scalar()
    if owner is not None:
        return int(owner)
    first_user = db.execute(text("SELECT id FROM users WHERE is_active = true ORDER BY id ASC LIMIT 1")).scalar()
    return int(first_user) if first_user is not None else None


def _check_no_active_import(db: Session, workspace_id: UUID) -> None:
    from datetime import datetime, timezone

    fail_stale_imports(db, datetime.now(timezone.utc), workspace_id)
    active = (
        db.query(WorkspaceMoveJob.id)
        .filter(
            WorkspaceMoveJob.workspace_id == workspace_id,
            WorkspaceMoveJob.kind == IMPORT,
            WorkspaceMoveJob.status.in_(ACTIVE_STATUSES),
        )
        .first()
    )
    if active is not None:
        raise ValueError("This workspace already has an import in progress.")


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
    finally:
        db.close()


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
        _check_no_active_import(db, ws_id)
        passphrase = _prompt_if_encrypted(db, path, _resolve_passphrase(args))
        categories = _parse_categories(args.categories)

        def _on_cat(cat: str, info: Dict[str, Any]) -> None:
            if not args.json:
                print(f"[{cat}] {info.get('status')} (inserted={info.get('inserted', 0)}, updated={info.get('updated', 0)})")

        def _on_reindex(progress: Dict[str, Any]) -> None:
            if not args.json and progress.get("total", 0) > 0:
                print(f"Re-indexing: {progress['completed']} of {progress['total']} documents")

        outcome = import_workspace_file(
            db, ws_id, path, importer_user_id=user_id, categories=categories,
            passphrase=passphrase, run_reindex=not args.no_reindex,
            on_category=_on_cat, on_reindex_progress=_on_reindex,
        )
        _audit(db, ws_id, "workspace_move:import", user_id, categories=list(outcome.categories.keys()),
               all_succeeded=outcome.all_succeeded)
        _print_import_summary(outcome.to_summary(), args.json)
        return EXIT_OK if outcome.all_succeeded else EXIT_ERROR
    except (ImportValidationError, WrongPassphrase, ValueError) as err:
        print(f"Import refused: {err}", file=sys.stderr)
        return EXIT_REFUSED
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
        summary = _write_export_atomic(ws_id, user_id, out_path, categories, passphrase)
        _audit(db, ws_id, "workspace_move:export", user_id, encrypted=bool(passphrase))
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
