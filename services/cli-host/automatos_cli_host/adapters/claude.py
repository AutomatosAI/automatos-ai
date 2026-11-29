"""Claude Code — the native tier (design §3): its own ``--settings`` hooks and a
real ``--append-system-prompt-file``. Everything Claude-specific that used to sit
in ``session.py`` / ``claude_settings.py`` / ``policy.py`` lives here now,
moved, not rewritten:

* the per-session ``settings.json`` passed with ``--settings`` — the hooks and,
  unless the host runs with ``--no-session-sandbox``, Claude Code's own Bash
  sandbox (``sandbox.py``); nothing in ``~/.claude`` is edited; the file is per
  session and disposable;
* the trust decision: ``~/.claude.json`` → ``projects[<cwd>].hasTrustDialogAccepted``,
  and the same for the ticket folder the launch adds with ``--add-dir``
  — registering a directory with the host IS the operator's trust decision; we
  record it where Claude Code reads it (munder ``config.ts:790-822``),
  backup-first, atomic, touching nothing else;
* the onboarding probe (read-only: has the operator ever run ``claude``?);
* the tool map — which of Claude's tools read, write, run a shell;
* the transcript: ``~/.claude/projects/<cwd-key>/<session_id>.jsonl``.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional

from ..filelock import lock_exclusive
from ..permission_modes import plan_text
from ..presets import CliPreset
from ..sandbox import claude_settings, unavailable_reason
from ..session_files import host_config_dir
from ..transcript import last_assistant_text, read_usage, transcript_path
from .base import LaunchContext, Prepared, PresetAdapter, Refusal, ToolClass, ToolIntent, hook_command

log = logging.getLogger("automatos.cli_host.adapters.claude")

FILE_READ_TOOLS = frozenset({"Read", "Glob", "Grep", "LS"})
FILE_WRITE_TOOLS = frozenset({"Edit", "Write", "MultiEdit", "NotebookEdit"})
SHELL_TOOLS = frozenset({"Bash"})
WEB_TOOLS = frozenset({"WebFetch", "WebSearch"})
# Claude Code 2.1.32x reads a page only through its built-in ``web-fetch`` subagent:
# a direct WebFetch answers "not available directly in this context — use the Agent
# tool with subagent_type: web-fetch". Denying every Agent call (13 Nov 2026) left the
# News agent's digests resting on search snippets, with no page ever opened. That one
# subagent is a web read; each call it makes still comes through this gate. Every
# other subagent stays UNKNOWN, which the policy denies.
SUBAGENT_TOOLS = frozenset({"Agent", "Task"})
WEB_SUBAGENTS = frozenset({"web-fetch"})
# ToolSearch only fetches a deferred tool's schema; the tool it loads is still judged
# per call. Denying it (night 1, 2026-09-18) meant the bridge's own mcp__automatos__*
# tools could never be loaded — sessions could not submit_report or update_ticket.
BENIGN_TOOLS = frozenset({"TodoWrite", "TodoRead", "AskUserQuestion", "ToolSearch"})
PLAN_TOOLS = frozenset({"ExitPlanMode"})
_PATH_KEYS = ("file_path", "notebook_path", "path")


def subject_of_input(tool_input: Any) -> Optional[str]:
    """The one thing a Claude tool call is about — a command, a path, a pattern.
    Never the whole tool input."""
    if not isinstance(tool_input, dict):
        return None
    for key in ("command", "file_path", "notebook_path", "path", "pattern", "url", "query"):
        value = tool_input.get(key)
        if value:
            return str(value)[:200]
    return None


# ── settings + trust (Claude Code's own state) ──────────────────────────────

def build_settings(preset: CliPreset, *, python: Optional[str] = None,
                   sandbox: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The per-session settings document: one command hook per lifecycle event,
    all pointing at the host's shim, and the ``sandbox`` block when given."""
    cmd = hook_command(python)
    hooks: Dict[str, Any] = {}
    for event in sorted(preset.hook_events):
        entry: Dict[str, Any] = {"hooks": [{"type": "command", "command": cmd, "timeout": preset.hook_timeout(event)}]}
        if event in ("PreToolUse", "PostToolUse", "PermissionRequest"):
            entry["matcher"] = "*"
        hooks[event] = [entry]
    return {"hooks": hooks, "sandbox": sandbox} if sandbox else {"hooks": hooks}


def write_settings(preset: CliPreset, path: Path, *, python: Optional[str] = None,
                   sandbox: Optional[Dict[str, Any]] = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    document = build_settings(preset, python=python, sandbox=sandbox)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    os.chmod(path, 0o600)
    return path


MCP_CONFIG_FILENAME = "mcp.json"
MCP_SERVER_NAME = "automatos"
# How Claude Code names a tool from that server, in the model's tool list and in
# every hook payload the gate reads.
MCP_TOOL_PREFIX = f"mcp__{MCP_SERVER_NAME}__"


def build_mcp_config(session_tools: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """Claude Code's MCP config for THIS ticket's Automatos tools, or ``None``
    when the claim offered none (an older backend — the session runs as before).

    An HTTP server with a static bearer header: the token is the ticket's own,
    minted at claim and dead when the ticket ends. Never in argv, never in the
    environment — a file mode 0600 beside the ticket.

    The token is written LITERALLY. Claude Code reads ``${VAR}`` in a header
    value from the environment and silently substitutes an EMPTY string for any
    variable whose name looks like a credential (``TOKEN``, ``SECRET``, ``KEY``,
    ``AUTH``, …) — a ``${SESSION_TOKEN}`` here would arrive as ``Bearer `` and
    every call would 401 with nothing to show why."""
    if not isinstance(session_tools, Mapping):
        return None
    url = str(session_tools.get("url") or "").strip()
    token = str(session_tools.get("token") or "").strip()
    if not url or not token:
        return None
    return {
        "mcpServers": {
            MCP_SERVER_NAME: {
                "type": "http",
                "url": url,
                "headers": {"Authorization": f"Bearer {token}"},
            }
        }
    }


def write_mcp_config(path: Path, session_tools: Optional[Mapping[str, Any]]) -> Optional[Path]:
    """Write the config and return its path; ``None`` when there is nothing to
    write (and any file from an earlier attempt is removed, so a stale token
    cannot linger beside a ticket)."""
    document = build_mcp_config(session_tools)
    if document is None:
        try:
            path.unlink()
        except OSError:
            pass
        return None
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Created 0600, not chmod'd to 0600 afterwards. Writing then chmod'ing leaves
    # the token world-readable for the window between the two calls, and keeps a
    # previous file's wider mode until the chmod lands.
    body = json.dumps(document, indent=2) + "\n"
    try:
        path.unlink()            # never inherit an existing file's mode
    except OSError:
        pass
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(body)
    except Exception:
        try:
            path.unlink()
        except OSError:
            pass
        raise
    return path


def claude_state_path(home: Optional[Path] = None) -> Path:
    return (home or Path.home()) / ".claude.json"


def read_claude_state(home: Optional[Path] = None) -> Dict[str, Any]:
    p = claude_state_path(home)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def has_completed_onboarding(home: Optional[Path] = None) -> bool:
    """Read-only: whether the operator has run Claude Code interactively at least
    once. A fresh install shows onboarding dialogs no supervised session can answer."""
    return bool(read_claude_state(home).get("hasCompletedOnboarding"))


def is_directory_trusted(cwd: Path, home: Optional[Path] = None) -> bool:
    projects = read_claude_state(home).get("projects") or {}
    entry = projects.get(str(cwd)) if isinstance(projects, dict) else None
    return bool(isinstance(entry, dict) and entry.get("hasTrustDialogAccepted"))


# #838: every session records trust with a read-modify-write of ~/.claude.json,
# and sessions start on threads of their own. Two starting together both read
# the old file, the last replace won, and the other folder's trust was gone —
# its ``claude --worktree`` refused to start ("Workspace trust not yet
# accepted"). One writer at a time: a lock for this process's threads, and an
# lock on a file beside it for any other process that follows the protocol.
_TRUST_LOCK = threading.Lock()
TRUST_WRITE_ATTEMPTS = 3


@contextmanager
def _trust_write_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _TRUST_LOCK:
        fd = os.open(str(path.with_name(path.name + ".automatos-lock")), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            lock_exclusive(fd)
            yield
        finally:
            os.close(fd)  # closing the descriptor releases the lock


def record_directory_trust(cwd: Path, home: Optional[Path] = None) -> bool:
    """Record the operator's registration decision where Claude Code reads it.

    Returns True when the file was changed. Backup-first (``.claude.json.automatos-bak``),
    atomic replace, and ONLY the one flag under ``projects[<cwd>]`` is touched.
    Serialised (#838), and read back after each write: a writer outside the
    lock (a running ``claude`` saving its own state) can replace the file in
    between, so the flag is written again, up to ``TRUST_WRITE_ATTEMPTS`` times.
    """
    if is_directory_trusted(cwd, home):
        return False
    path = claude_state_path(home)
    for _ in range(TRUST_WRITE_ATTEMPTS):
        with _trust_write_lock(path):
            if not is_directory_trusted(cwd, home):
                _write_trust(path, cwd, home)
        if is_directory_trusted(cwd, home):
            return True
    return False


def _write_trust(path: Path, cwd: Path, home: Optional[Path]) -> None:
    """The one read-modify-write, under ``_trust_write_lock``."""
    state = read_claude_state(home)
    projects = state.get("projects")
    if not isinstance(projects, dict):
        projects = {}
    entry = projects.get(str(cwd))
    entry = dict(entry) if isinstance(entry, dict) else {}
    entry["hasTrustDialogAccepted"] = True
    projects = dict(projects)
    projects[str(cwd)] = entry
    new_state = dict(state)
    new_state["projects"] = projects

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        shutil.copy2(path, path.with_name(path.name + ".automatos-bak"))
    fd, tmp = tempfile.mkstemp(prefix=".claude.json.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(new_state, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        if path.exists():
            os.chmod(tmp, os.stat(path).st_mode & 0o777)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ── the adapter ─────────────────────────────────────────────────────────────

class ClaudeAdapter(PresetAdapter):
    def logged_in(self):
        return None if has_completed_onboarding() else super().logged_in()

    def detect(self) -> Dict[str, Any]:
        out = super().detect()
        out["onboarded"] = has_completed_onboarding() if out["path"] else False
        return out

    def preflight(self) -> Optional[Refusal]:
        """The base checks, then the sandbox: a host that sandboxes sessions and
        cannot is not served — said on the ticket and in the fleet view, never a
        session that starts and dies (``failIfUnavailable``) or runs unsandboxed."""
        refusal = super().preflight()
        if refusal is not None:
            return refusal
        reason = unavailable_reason(self.sandbox)
        return Refusal("claude_sandbox_unavailable", reason) if reason else None

    def _sandbox_settings(self, ctx: LaunchContext) -> Optional[Dict[str, Any]]:
        """The session's ``sandbox`` block: what the gate refuses to name (F042 —
        the platform's secrets, this host's state, the dev-box token file among them)
        the sandbox refuses to open. A dev-box session also reaches GitHub."""
        if self.sandbox is None or not self.sandbox.enabled:
            return None
        from ..policy import platform_secret_roots  # policy imports the adapters' base
        off_limits = (ctx.state_dir,) if ctx.state_dir else ()
        return claude_settings(self.sandbox, secret_roots=platform_secret_roots(), off_limits=off_limits,
                               github=ctx.dev_box)

    def prepare(self, ctx: LaunchContext) -> Prepared:
        """The session's settings.json (``--settings``: hooks, and the sandbox
        unless the host turned it off), the folder-trust decision recorded where
        Claude reads it, and — when the claim offered Automatos tools — an
        ``mcp.json`` beside it (PRD-245 W1). Both in the host-only config folder,
        never the session folder the session's own tools may read and edit.

        The settings file never names an MCP server: that is a separate file, so
        ``--strict-mcp-config`` still means "this server and nothing else" and the
        operator's own servers never reach an unattended ticket."""
        config_dir = host_config_dir(ctx.session_dir)
        settings_path = write_settings(self.preset, config_dir / "settings.json", sandbox=self._sandbox_settings(ctx))
        record_directory_trust(ctx.cwd)
        if self.preset.add_dir_flag:
            # Claude Code 2.1.326 asks before it adds a folder it has never been
            # trusted in, and nobody is at the keyboard to answer: the launch
            # stalls until the host gives up. The host made this ticket folder.
            record_directory_trust(ctx.session_dir)
            if not is_directory_trusted(ctx.session_dir):
                log.warning("task %s: %s is still not trusted in Claude Code's state; the launch may stop on "
                            "Claude Code's trust question", ctx.task_id, ctx.session_dir)
        args = ["--settings", str(settings_path)]
        mcp_path = write_mcp_config(config_dir / MCP_CONFIG_FILENAME, ctx.session_tools)
        if mcp_path is not None and self.preset.mcp_config_flag:
            args += [self.preset.mcp_config_flag, str(mcp_path)]
        return Prepared(args=args)

    def tool_intent(self, tool_name: str, tool_input: Mapping[str, Any]) -> ToolIntent:
        ti = tool_input if isinstance(tool_input, Mapping) else {}
        if tool_name.startswith(MCP_TOOL_PREFIX):
            # ``mcp__automatos__board_summary`` → the bare name the policy checks
            # against this ticket's own list. Every OTHER mcp__* tool falls
            # through to UNKNOWN below, which the policy denies.
            return ToolIntent(tool=tool_name, cls=ToolClass.PLATFORM,
                              command=tool_name[len(MCP_TOOL_PREFIX):])
        if tool_name in FILE_WRITE_TOOLS or tool_name in FILE_READ_TOOLS:
            paths = tuple(str(ti[k]) for k in _PATH_KEYS if ti.get(k))
            cls = ToolClass.FILE_WRITE if tool_name in FILE_WRITE_TOOLS else ToolClass.FILE_READ
            # F042: what a search reads THROUGH — Grep's glob, Glob's pattern — so
            # a "glob: .env" over a folder holding the platform is judged too.
            globs = tuple(str(ti[k]) for k in (("glob",) if tool_name == "Grep" else ("pattern",) if tool_name == "Glob" else ())
                          if ti.get(k))
            return ToolIntent(tool=tool_name, cls=cls, paths=paths, globs=globs)
        if tool_name in SHELL_TOOLS:
            return ToolIntent(tool=tool_name, cls=ToolClass.SHELL, command=str(ti.get("command") or ""))
        if tool_name in WEB_TOOLS:
            return ToolIntent(tool=tool_name, cls=ToolClass.WEB, paths=tuple(str(ti[k]) for k in ("url", "query") if ti.get(k)))
        if tool_name in SUBAGENT_TOOLS and str(ti.get("subagent_type") or "") in WEB_SUBAGENTS:
            return ToolIntent(tool=tool_name, cls=ToolClass.WEB)
        if tool_name in BENIGN_TOOLS:
            return ToolIntent(tool=tool_name, cls=ToolClass.BENIGN)
        if tool_name in PLAN_TOOLS:
            # The plan is the call's subject: the card shows its start (plan.md keeps it whole).
            return ToolIntent(tool=tool_name, cls=ToolClass.PLAN, command=plan_text(ti) or None)
        return ToolIntent(tool=tool_name, cls=ToolClass.UNKNOWN)

    def read_usage(self, transcript: Path) -> Dict[str, Any]:
        return read_usage(transcript)

    def last_text(self, transcript: Path) -> Optional[str]:
        return last_assistant_text(transcript)

    def transcript_path(self, cwd: str, session_id: str, home: Optional[Path] = None) -> Optional[Path]:
        return transcript_path(cwd, session_id, home)

    def record_trust(self, cwd: Path, home: Optional[Path] = None) -> bool:
        return record_directory_trust(cwd, home)


__all__ = [
    "BENIGN_TOOLS", "ClaudeAdapter", "FILE_READ_TOOLS", "FILE_WRITE_TOOLS", "MCP_CONFIG_FILENAME",
    "MCP_SERVER_NAME", "MCP_TOOL_PREFIX", "SHELL_TOOLS", "SUBAGENT_TOOLS", "WEB_SUBAGENTS", "WEB_TOOLS",
    "build_mcp_config", "write_mcp_config",
    "build_settings", "claude_state_path", "has_completed_onboarding", "is_directory_trusted",
    "read_claude_state", "record_directory_trust", "subject_of_input", "write_settings",
]
