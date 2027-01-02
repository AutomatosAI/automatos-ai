"""PRD-328 US-202: Zero-dependency stdlib ATIF v2.0 .atif-e.jsonl writer for cli-host.

Uses Python 3.9+ stdlib only (preserving cli-host's zero-dependency contract),
enforces ``0600`` file permissions, flushes unbuffered lines immediately after
every step/action event, and scrubs common secret patterns pre-write.
"""
from __future__ import annotations

import json
import os
import re
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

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


class CliHostAtifJournal:
    """Append-only `.atif-e.jsonl` writer (0600 permissions, unbuffered line flush)."""

    def __init__(self, path: Path, *, session_id: str, trajectory_id: Optional[str] = None) -> None:
        self.path = Path(path)
        self.session_id = session_id
        self.trajectory_id = trajectory_id or f"traj-cli-{session_id}"
        self._seq = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_header()

    def _next_id(self) -> str:
        eid = f"ev-{self._seq}"
        self._seq += 1
        return eid

    def _write_raw(self, payload: Dict[str, Any]) -> None:
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(self.path), flags, 0o600)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise OSError("Refusing to write journal to non-regular file")
            line = _scrub(json.dumps(payload, separators=(",", ":"), ensure_ascii=False))
            os.write(fd, (line + "\n").encode("utf-8"))
        finally:
            os.close(fd)

    def _ensure_header(self) -> None:
        if not self.path.exists() or self.path.stat().st_size == 0:
            self._write_raw({"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": "events"}})

    def start(self, *, title: str, agent_name: str = "automatos-cli-host") -> None:
        self._write_raw({
            "type": "event",
            "session_id": self.session_id,
            "trajectory_id": self.trajectory_id,
            "event": {
                "event_id": self._next_id(),
                "timestamp": _utc_now(),
                "trajectory": {"title": _scrub(title), "status": "running", "agent": {"name": agent_name}},
            },
        })

    def action_start(self, *, action_id: str, tool_name: str, arguments: Optional[Dict[str, Any]] = None) -> None:
        self._write_raw({
            "type": "event",
            "session_id": self.session_id,
            "trajectory_id": self.trajectory_id,
            "event": {
                "event_id": self._next_id(),
                "timestamp": _utc_now(),
                "step": {
                    "source": "agent",
                    "content": [{"type": "action", "action_id": action_id}],
                    "actions": [{"action_id": action_id, "type": "tool", "name": tool_name, "arguments": arguments or {}}],
                },
            },
        })

    def action_end(self, *, action_id: str, output_text: str, errored: bool = False) -> None:
        act: Dict[str, Any] = {
            "action_id": action_id,
            "errored": bool(errored),
            "output": [{"type": "text", "text": _scrub(output_text[:8192])}],
            "end_time": _utc_now(),
        }
        if errored:
            act["error"] = {"code": "TOOL_ERROR", "message": _scrub(output_text[:512] or "Tool failed")}
        self._write_raw({
            "type": "event",
            "session_id": self.session_id,
            "trajectory_id": self.trajectory_id,
            "event": {"event_id": self._next_id(), "timestamp": _utc_now(), "action": act},
        })

    def finish(self, *, status: str = "completed") -> None:
        self._write_raw({
            "type": "event",
            "session_id": self.session_id,
            "trajectory_id": self.trajectory_id,
            "event": {"event_id": self._next_id(), "timestamp": _utc_now(), "trajectory": {"status": status}},
        })
