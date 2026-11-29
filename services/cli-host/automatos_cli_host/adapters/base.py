"""The adapter contract (CLI adapter design §4.2) — seven methods, all defaulted.

``PresetAdapter`` implements everything from the preset alone; a CLI subclasses
only for what its preset cannot express (where its config home lives, a
translating ``normalize_event``/``render_response``, a different transcript).

Above this seam nothing knows which CLI runs: ``session.py`` asks the adapter to
preflight, prepare, build argv, translate each hook in and each reply out, say
what a tool call *does* (``ToolIntent``, what the policy gates on), and read the
usage at the end.
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..env import resolve_binary
from ..sandbox import SessionSandbox
from ..presets import (
    PROMPT_FLAG, PROMPT_POSITIONAL, CliPreset,
)


class ToolClass(Enum):
    FILE_READ = "file_read"
    FILE_WRITE = "file_write"
    SHELL = "shell"
    WEB = "web"
    BENIGN = "benign"
    # PRD-245 W1: an Automatos tool, reached over the loopback MCP bridge. Allowed
    # by NAME against the ticket's own list — the backend enforces the scope, the
    # gate enforces the surface. Every other MCP tool stays UNKNOWN (denied).
    PLATFORM = "platform"
    # The session presents its plan and asks to start work (Plan mode, permission_modes.py).
    PLAN = "plan"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ToolIntent:
    """What a tool call DOES, not what it is called — the policy's whole input."""
    tool: str
    cls: ToolClass
    paths: Tuple[str, ...] = ()       # everything the call would touch
    command: Optional[str] = None     # the shell command, if any
    globs: Tuple[str, ...] = ()       # file-name patterns a search reads through (Grep's glob, Glob's pattern)

    @property
    def subject(self) -> Optional[str]:
        """The one thing the call is about, for the ticket's live log — never the
        whole tool input."""
        value = self.command or (self.paths[0] if self.paths else None)
        return str(value)[:200] if value else None


@dataclass(frozen=True)
class Reply:
    """The bus's answer to a hook, before the adapter renders it for the CLI."""
    kind: str                         # allow | deny | block | context | none
    reason: str = ""
    context: str = ""

    @staticmethod
    def allow() -> "Reply":
        return Reply("allow")

    @staticmethod
    def deny(reason: str) -> "Reply":
        return Reply("deny", reason=reason)

    @staticmethod
    def with_context(text: str) -> "Reply":
        return Reply("context", context=text)

    @staticmethod
    def none() -> "Reply":
        return Reply("none")


@dataclass
class LaunchContext:
    """Everything a launch needs, gathered by the session before spawn."""
    cwd: Path
    session_dir: Path
    ticket_path: Path
    system_prompt_path: Path
    task_id: str
    session_id: str
    resume_session_id: Optional[str] = None
    model: Optional[str] = None
    worktree_name: Optional[str] = None
    agent_id: Optional[str] = None
    state_dir: Optional[Path] = None  # the host's state dir — per-agent config homes live under it
    hook_command: str = ""            # the shim invocation the CLI's hook config points at
    # PRD-245 W1: the Automatos tools this ticket may call — ``{"names": [...],
    # "url": "http://127.0.0.1:8000/api/v1/session-tools/mcp", "token": "…"}``, from
    # the claim. ``None`` = the backend offered none (an older backend, or the
    # bridge off), and the session runs exactly as it did before.
    session_tools: Optional[Dict[str, Any]] = None
    # Plan mode (permission_modes.py): start in the CLI's own plan mode, when it has one.
    plan_first: bool = False
    # The folders the gate grants besides the working folder — the session dir and,
    # when it is elsewhere, the ticket's deliverables folder (PRD-253: a CLI with a
    # path check of its own is told the same folders).
    extra_dirs: Tuple[Path, ...] = ()
    # The host's hook socket: a CLI that runs its hooks inside its own sandbox must
    # let them reach it (F234, Copilot).
    hook_socket: Optional[Path] = None
    # Dev-box mode (dev_box.py): this session carries the GitHub token, so its sandbox reaches GitHub too.
    dev_box: bool = False


@dataclass(frozen=True)
class Refusal:
    """Why a session must not start: the ticket's ``exit_reason`` and the sentence."""
    code: str
    message: str


@dataclass
class Prepared:
    """What ``prepare()`` produced: environment additions (a config home, …),
    argv fragments (a settings file, a trust bypass, …), and any adapter-owned
    paths (e.g. a plugin bundle in the session's host-only config folder) to shred at turn end."""
    env: Dict[str, str] = field(default_factory=dict)
    args: List[str] = field(default_factory=list)
    cleanup_paths: Tuple[Path, ...] = ()


class PresetAdapter:
    """The default adapter: everything the preset can say, said once here."""

    preset: CliPreset

    def __init__(self, preset: CliPreset, binary: Optional[str] = None,
                 sandbox: Optional[SessionSandbox] = None) -> None:
        self.preset = preset
        self._binary = binary  # an explicit --cli-binary path; None = the operator's PATH
        # The host's session sandbox (``sandbox.py``); None = not a session (the
        # operator's own terminal) or a host started with --no-session-sandbox.
        self.sandbox = sandbox

    # ── identity ────────────────────────────────────────────────────────────
    @property
    def id(self) -> str:
        return self.preset.id

    def resolve_binary(self) -> Optional[str]:
        """The runnable binary, or None. An explicit ``--cli-binary`` path is checked
        like a PATH lookup — a path that does not run is "missing", never "present"."""
        if self._binary:
            return resolve_binary(self._binary)
        return resolve_binary(self.preset.binary)

    def version(self) -> Optional[str]:
        binary = self.resolve_binary()
        if not binary:
            return None
        try:
            out = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=15, check=False)
            return (out.stdout or out.stderr or "").strip().split("\n")[0][:80] or None
        except (OSError, subprocess.SubprocessError):
            return None

    def logged_in(self) -> Optional[Refusal]:
        """None = logged in with the operator's own plan; else why not. The preset's
        probe, interpreted by the adapter. The base knows no probe: a CLI without
        one is never served (nothing to check = not safe to spend on)."""
        probe = self.preset.auth_probe
        if probe is None:
            return Refusal(f"{self.preset.id}_no_login_check", f"{self.preset.label}: no login check is implemented for this CLI")
        return Refusal(probe.code, probe.refusal)

    def preflight(self) -> Optional[Refusal]:
        """None = ready. Otherwise the code + operator-facing sentence that land on
        the ticket: binary missing, or logged in the wrong way."""
        if not self.resolve_binary():
            return Refusal(f"{self.preset.id}_missing",
                           self.preset.install_hint or f"{self.preset.label} is not installed on this machine")
        return self.logged_in()

    def refuse_here(self, cwd: Path) -> Optional[Refusal]:
        """Why THIS ticket's folder cannot run a gated session, when the CLI can tell
        before spawn (PRD-253: a repository whose own settings switch every hook
        off). The base knows no such setting."""
        return None

    def detect(self) -> Dict[str, Any]:
        """What the host announces for this CLI: present, version, served (= preflight
        would pass) and, when not, why. Never a credential."""
        binary = self.resolve_binary()
        refusal = self.preflight()
        return {
            "path": binary,
            "version": self.version() if binary else None,
            "served": refusal is None,
            "reason": refusal.message if refusal else None,
            "tier": self.preset.tier,
        }

    # ── launch ──────────────────────────────────────────────────────────────
    def prepare(self, ctx: LaunchContext) -> Prepared:
        """Write what the session needs before spawn. The base writes nothing: a
        CLI with hooks must say where its hook config lives."""
        return Prepared()

    def launch_args(self, ctx: LaunchContext, prepared: Prepared) -> List[str]:
        """Full argv from the preset. The positional prompt is a short pointer —
        nothing sensitive in argv."""
        p = self.preset
        resuming = bool(ctx.resume_session_id)
        worktree = bool(ctx.worktree_name and p.worktree_args) and not (resuming and p.worktree_excludes_resume)
        args: List[str] = [self.resolve_binary() or p.binary]
        args += self._session_args(ctx.resume_session_id, ctx.session_id, worktree=worktree)
        if p.cwd_flag:
            args += [p.cwd_flag, str(ctx.cwd)]
        args += list(p.plan_stance if ctx.plan_first and p.plan_stance else p.ungated_stance)
        if p.system_prompt_flag:
            args += [p.system_prompt_flag, str(ctx.system_prompt_path)]
        args += list(prepared.args)
        args += list(p.required_args)
        if p.add_dir_flag:
            args += [p.add_dir_flag, str(ctx.session_dir)]
        args += self._name_args(ctx.task_id, resuming)
        if ctx.model and p.model_flag:
            args += [p.model_flag, str(ctx.model)]
        if worktree:
            args += list(p.worktree_args)
            if p.worktree_takes_name:
                args.append(ctx.worktree_name)   # Claude names the worktree; Codex manages its own
        return args + self._prompt_args(ctx.ticket_path)

    def terminal_args(self, binary: str, *, session_id: str, resume: bool,
                      system_prompt_path: Optional[Path], model: Optional[str], task_id: Optional[str]) -> List[str]:
        """The interactive command for a Runtime Canvas terminal: exactly what the
        operator gets by typing the CLI in that folder, plus the agent's soul when
        the CLI can take one on the command line. Nothing that assumes nobody is
        at the keyboard."""
        p = self.preset
        args: List[str] = [binary, *self._session_args(session_id if resume else None, session_id)]
        if system_prompt_path is not None and p.system_prompt_flag:
            args += [p.system_prompt_flag, str(system_prompt_path)]
        args += self._name_args(task_id, resume)
        if model and p.model_flag:
            args += [p.model_flag, str(model)]
        return args

    def _session_args(self, resume_id: Optional[str], session_id: str, *, worktree: bool = False) -> List[str]:
        """Continue ``resume_id``, else start ``session_id``. F236: a CLI that takes no
        id beside a worktree (Copilot) mints its own, and SessionStart reports it."""
        p = self.preset
        if resume_id:
            if p.resume_subcommand:
                return [p.resume_subcommand, resume_id]
            return [p.resume_flag, resume_id] if p.resume_flag else []
        if p.session_id_flag and not (worktree and p.session_id_excludes_worktree):
            return [p.session_id_flag, session_id]
        return []

    def _name_args(self, task_id: Any, resuming: bool) -> List[str]:
        """How the session shows in the CLI's own UI. F236: Copilot names only a new
        session, and refuses --name beside --resume."""
        p = self.preset
        if not (task_id and p.name_flag) or (resuming and p.name_excludes_resume):
            return []
        return [p.name_flag, f"automatos #{task_id}"]

    def _prompt_args(self, ticket_path: Path) -> List[str]:
        """The turn's opening pointer, the way the CLI takes it."""
        p = self.preset
        pointer = f"Work the Automatos ticket described in {ticket_path}. Read it first."
        if p.initial_prompt == PROMPT_POSITIONAL:
            return [pointer]
        if p.initial_prompt == PROMPT_FLAG:
            return [p.initial_prompt_flag or "", pointer]
        return []   # PROMPT_TYPE_INTO_TUI: the pointer is typed after boot by whoever drives the TUI (not this host, today)

    # ── the bus ─────────────────────────────────────────────────────────────
    def normalize_event(self, raw: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        """Raw hook payload → the bus shape. Identity when the CLI is Claude-shaped;
        ``None`` = an event this CLI emits that the bus does not model (dropped)."""
        event = raw.get("hook_event_name")
        if isinstance(event, str) and event and event not in self.preset.hook_events:
            return None   # this CLI emits it, the bus does not model it
        return dict(raw)

    def render_response(self, event: str, reply: Reply) -> Optional[Dict[str, Any]]:
        """The bus's reply → what THIS CLI reads on the hook's stdout. The base
        renders the Claude wire shape (Claude and Codex). ``None`` = write nothing."""
        if reply.kind == "none":
            return None
        if reply.kind == "context" and event == "UserPromptSubmit":
            return {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": reply.context}}
        if event == "PermissionRequest":
            if reply.kind == "deny":
                return {"hookSpecificOutput": {"hookEventName": "PermissionRequest",
                                               "decision": {"behavior": "deny", "message": reply.reason}}}
            return None
        if event == "PreToolUse":
            if reply.kind == "allow":
                return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "allow"}}
            if reply.kind == "deny":
                return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                               "permissionDecisionReason": reply.reason}}
        if reply.kind == "block":
            return {"decision": "block", "reason": reply.reason}
        return None

    def offline_deny(self, event: str, reason: str) -> Optional[Dict[str, Any]]:
        """What the shim writes on its own when the host is unreachable: a deny in
        this CLI's shape for the held events — never a prompt nobody watches."""
        if event not in self.preset.hold_events:
            return None
        return self.render_response(event, Reply.deny(reason))

    # ── tools ───────────────────────────────────────────────────────────────
    def tool_intent(self, tool_name: str, tool_input: Mapping[str, Any]) -> ToolIntent:
        """The base knows no tools: everything is UNKNOWN (denied by the policy)."""
        return ToolIntent(tool=tool_name, cls=ToolClass.UNKNOWN)

    # ── the record ──────────────────────────────────────────────────────────
    def read_usage(self, transcript: Path) -> Dict[str, Any]:
        """Normalized token counts for ``llm_usage``; never a price."""
        return {}

    def last_text(self, transcript: Path) -> Optional[str]:
        return None

    def record_notes(self, transcript: Path) -> List[str]:
        """What the record says the operator should know about this turn (PRD-253
        S2.1: Copilot's Automatos tools refused by an organisation's MCP policy)."""
        return []

    def transcript_path(self, cwd: str, session_id: str, home: Optional[Path] = None) -> Optional[Path]:
        return None

    def transcript_exists(self, cwd: Path, session_id: str, home: Optional[Path] = None) -> bool:
        p = self.transcript_path(str(cwd), session_id, home)
        return bool(p and p.exists())

    def config_home_for(self, state_dir: Path, agent_id: Any) -> Optional[Path]:
        """The agent's own config home on this host, for a CLI whose home is per
        agent (Codex, GitHub Copilot); None for a CLI that keeps the operator's."""
        return None

    def use_config_home(self, home: Path) -> None:
        """Read this session's record from ``home`` — the Canvas terminal resumes the
        agent's session in its own home. The base keeps no home."""

    def record_trust(self, cwd: Path, home: Optional[Path] = None) -> bool:
        """Record the operator's registration decision where the CLI reads it, if
        the CLI has such a dialog. Backup-first, minimal. False = nothing to do."""
        return False


def hook_command(python: Optional[str] = None) -> str:
    """The hook command every preset's config points at: this interpreter, this
    package's shim module."""
    import json
    import sys
    return f"{json.dumps(python or sys.executable)} -m automatos_cli_host.hook_shim"


__all__ = [
    "LaunchContext", "Prepared", "PresetAdapter", "Refusal", "Reply", "ToolClass", "ToolIntent", "hook_command",
]
