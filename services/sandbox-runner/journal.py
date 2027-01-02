"""PRD-328 US-202: Host-side crash-safe .atif-e.jsonl journal writer for sandbox-runner.

Journals are written on the runner's own state directory (NEVER inside the
untrusted sandbox container) with ``0600`` permissions, retained for a bounded
15-minute post-destroy TTL so orchestrator's reaper can still harvest them
after an OOM-kill or idle reap, and served via ``O_NOFOLLOW`` + regular-file
verification + 10 MiB hard cap.
"""
from __future__ import annotations

import json
import os
import re
import stat
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
MAX_JOURNAL_BYTES = 10 * 1024 * 1024
POST_DESTROY_TTL_SECONDS = 900

_SECRET_RE = re.compile(
    r"(?:sk-(?:ant-|proj-|or-v1-)?[A-Za-z0-9_-]{16,}"
    r"|\b(?:ak_srv|ak_pub|amd|ams|gtok|amw)_[A-Za-z0-9._-]{8,}\b"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"
    r"|-----BEGIN [A-Z0-9 ]{0,32}PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]{0,32}PRIVATE KEY-----|$))"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _scrub(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED]", text) if text else text


def validate_session_id(session_id: str) -> str:
    cleaned = (session_id or "").strip()
    if not SESSION_ID_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid session_id: {session_id!r}")
    return cleaned


class HostJournalStore:
    """Host-side `.atif-e.jsonl` store with 0600 permissions and post-destroy grace TTL."""

    def __init__(
        self,
        base_dir: Optional[Path] = None,
        *,
        enabled: bool = True,
        post_destroy_ttl_s: int = POST_DESTROY_TTL_SECONDS,
    ) -> None:
        root = base_dir or Path(os.environ.get("SANDBOX_JOURNAL_DIR") or Path(tempfile.gettempdir()) / "automatos-sandbox-journals")
        self._base_dir = root.resolve()
        self._base_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self._base_dir, 0o700)
        self._enabled = enabled
        self._ttl_s = max(1, int(post_destroy_ttl_s))
        self._seq: Dict[str, int] = {}
        self._destroyed_at: Dict[str, float] = {}

    def _journal_path(self, session_id: str) -> Path:
        safe_id = validate_session_id(session_id)
        return self._base_dir / f"{safe_id}.atif-e.jsonl"

    def _append_line(self, session_id: str, payload: Dict[str, Any]) -> None:
        if not self._enabled:
            return
        path = self._journal_path(session_id)
        is_new = not path.exists()
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(path), flags, 0o600)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_size >= MAX_JOURNAL_BYTES:
                return
            if is_new and st.st_size == 0:
                meta = json.dumps({"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": "events"}}, separators=(",", ":"))
                os.write(fd, (meta + "\n").encode("utf-8"))
            line = _scrub(json.dumps(payload, separators=(",", ":"), ensure_ascii=False))
            os.write(fd, (line + "\n").encode("utf-8"))
        finally:
            os.close(fd)

    def _next_event_id(self, session_id: str) -> str:
        n = self._seq.get(session_id, 0)
        self._seq[session_id] = n + 1
        return f"ev-{n}"

    def record_session_start(self, session_id: str, *, title: str = "Sandbox session") -> None:
        self._append_line(session_id, {
            "type": "event",
            "session_id": f"sbx-{session_id}",
            "trajectory_id": f"traj-sbx-{session_id}",
            "event": {"event_id": self._next_event_id(session_id), "timestamp": _utc_now(), "trajectory": {"title": _scrub(title), "status": "running"}},
        })

    def record_action_start(self, session_id: str, *, action_id: str, tool_name: str, arguments: Dict[str, Any]) -> None:
        self._append_line(session_id, {
            "type": "event",
            "session_id": f"sbx-{session_id}",
            "trajectory_id": f"traj-sbx-{session_id}",
            "event": {
                "event_id": self._next_event_id(session_id),
                "timestamp": _utc_now(),
                "step": {
                    "source": "agent",
                    "content": [{"type": "action", "action_id": action_id}],
                    "actions": [{"action_id": action_id, "type": "tool", "name": tool_name, "arguments": arguments}],
                },
            },
        })

    def record_action_end(
        self, session_id: str, *, action_id: str, output_text: str, errored: bool = False, exit_code: Optional[int] = None
    ) -> None:
        ev_action: Dict[str, Any] = {
            "action_id": action_id,
            "errored": bool(errored),
            "output": [{"type": "text", "text": _scrub(output_text[:8192])}],
            "end_time": _utc_now(),
        }
        if errored:
            ev_action["error"] = {"code": f"EXIT_{exit_code}" if exit_code is not None else "EXEC_ERROR", "message": _scrub(output_text[:512] or "Command failed")}
        self._append_line(session_id, {
            "type": "event",
            "session_id": f"sbx-{session_id}",
            "trajectory_id": f"traj-sbx-{session_id}",
            "event": {"event_id": self._next_event_id(session_id), "timestamp": _utc_now(), "action": ev_action},
        })

    def mark_destroyed(self, session_id: str, *, status: str = "completed") -> None:
        self._append_line(session_id, {
            "type": "event",
            "session_id": f"sbx-{session_id}",
            "trajectory_id": f"traj-sbx-{session_id}",
            "event": {"event_id": self._next_event_id(session_id), "timestamp": _utc_now(), "trajectory": {"status": status}},
        })
        self._destroyed_at[session_id] = time.monotonic()
        self.sweep_expired()

    def read_journal(self, session_id: str) -> Optional[str]:
        """Read host-side `.atif-e.jsonl` using O_NOFOLLOW, regular-file check & 10 MiB cap."""
        path = self._journal_path(session_id)
        if not path.exists():
            return None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(path), flags)
        except OSError:
            return None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                return None
            raw = os.read(fd, MAX_JOURNAL_BYTES)
            return raw.decode("utf-8", errors="replace")
        finally:
            os.close(fd)

    def sweep_expired(self) -> int:
        now = time.monotonic()
        expired = [sid for sid, ts in list(self._destroyed_at.items()) if now - ts >= self._ttl_s]
        removed = 0
        for sid in expired:
            self._destroyed_at.pop(sid, None)
            self._seq.pop(sid, None)
            try:
                p = self._journal_path(sid)
                if p.exists():
                    p.unlink()
                    removed += 1
            except (OSError, ValueError):
                continue
        return removed
