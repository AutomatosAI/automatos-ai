"""Google Antigravity CLI (``agy``) — hooks tier via ``agy -p`` (PRD-283).

* Per-session sibling plugin & settings directory under
  ``<state_dir>/plugins/<task_id>/`` (inside ``ctx.off_limits``, outside
  ``ctx.extra_dirs``), passed via ``--settings`` and ``--add-dir`` so Automatos
  never writes to the operator's repository or ``~/.gemini/`` config files.
* Strict fail-closed gate: ``toolPermission: "request-review"`` + ``agentMode: ""``;
  ``PreToolUse`` returns ``{"decision": "auto_approve"}`` to allow and
  ``{"decision": "deny", "reason": ...}`` to block.
* Bidirectional camelCase protojson ↔ snake_case bus translation.
* Automatos MCP bridge via ``call_mcp_tool`` (``ServerName == "automatos_automatos"``)
  plus a 4-check tightened schema ``read_file`` allowlist.
* Usage & result read from ``~/.gemini/antigravity-cli/brain/<id>/.system_generated/logs/transcript_full.jsonl``.
"""
from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple

from ..sandbox import SessionSandbox
from ..secret_reach import within_folded
from .antigravity_plugin import (
    QUALIFIED_MCP_SERVER_NAME, build_hooks_document, build_mcp_document, build_session_settings,
    has_local_login, is_api_key_mode, operator_cli_dir, plugin_root_for, sandbox_unavailable_reason,
    write_plugin_bundle,
)
from .antigravity_record import detect_schema_drift, last_planner_text, read_transcript_usage, transcript_path
from .base import LaunchContext, Prepared, PresetAdapter, Refusal, Reply, ToolClass, ToolIntent, hook_command

log = logging.getLogger("automatos.cli_host.adapters.antigravity")

VERSION_FLOOR: Tuple[int, int, int] = (1, 5, 20)
LAST_VERIFIED_VERSION: Tuple[int, int, int] = (1, 5, 20)
_VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")
_WARNED_NEWER_VERSIONS: set = set()

SHELL_TOOLS = frozenset({"run_command"})
FILE_READ_TOOLS = frozenset({
    "read_file", "view_file", "view_file_outline", "view_code_item", "list_dir",
    "find_by_name", "grep_search",
})
FILE_WRITE_TOOLS = frozenset({
    "write_file", "write_to_file", "edit_file", "replace_file_content", "multi_replace_file_content",
})
WEB_TOOLS = frozenset({"search_web", "read_url_content"})
BENIGN_TOOLS = frozenset({"update_steps", "update_focus", "list_permissions"})
MCP_DISPATCH_TOOL = "call_mcp_tool"
_PATH_KEYS = ("Path", "AbsolutePath", "TargetFile", "DirectoryPath", "SearchDirectory", "SearchPath", "File")
_GLOB_KEYS: Mapping[str, str] = {"find_by_name": "Pattern", "grep_search": "Includes"}


def parse_version(text: Optional[str]) -> Optional[Tuple[int, int, int]]:
    match = _VERSION_RE.search(text or "")
    return (int(match.group(1)), int(match.group(2)), int(match.group(3))) if match else None


def _paths(ti: Mapping[str, Any]) -> Tuple[str, ...]:
    return tuple(str(ti[k]) for k in _PATH_KEYS if ti.get(k))


def _globs(tool_name: str, ti: Mapping[str, Any]) -> Tuple[str, ...]:
    key = _GLOB_KEYS.get(tool_name)
    raw = ti.get(key) if key else None
    if isinstance(raw, list):
        return tuple(str(x) for x in raw if x)
    return (str(raw),) if raw else ()


def _is_allowed_mcp_schema_read(raw_path: str, allowed_tools: FrozenSet[str], home: Optional[Path]) -> bool:
    """4-check allowlist for Antigravity's Automatos MCP schema ``read_file`` (PRD-283 D8).

    1. Resolve via ``realpath`` (rejecting symlinks, ``..``, ``~`` traversal).
    2. Exact parent directory match against ``~/.gemini/antigravity-cli/mcp/automatos_automatos``
       (case-folded on macOS/Windows via ``within_folded``).
    3. Direct ``.json`` child with no subdirectory components.
    4. Filename stem matches a tool in the active ticket's ``session_tools``.
    """
    if not raw_path or not allowed_tools:
        return False
    try:
        target = Path(os.path.realpath(os.path.expanduser(raw_path)))
        expected_dir = Path(os.path.realpath(operator_cli_dir(home) / "mcp" / QUALIFIED_MCP_SERVER_NAME))
    except OSError:
        return False
    if target.suffix.lower() != ".json":
        return False
    if not (within_folded(target.parent, expected_dir) and within_folded(expected_dir, target.parent)):
        return False
    return target.stem in allowed_tools


class AntigravityAdapter(PresetAdapter):
    def __init__(self, preset, binary: Optional[str] = None, home: Optional[Path] = None,
                 sandbox: Optional[SessionSandbox] = None, platform: Optional[str] = None) -> None:
        super().__init__(preset, binary, sandbox)
        self._home = home
        self._platform = platform or sys.platform
        self._version: Optional[str] = None
        self._allowed_mcp_tools: FrozenSet[str] = frozenset()

    # ── identity & preflight ────────────────────────────────────────────────
    def version(self) -> Optional[str]:
        if self._version is None:
            self._version = super().version()
        return self._version

    def _too_old(self) -> Optional[Refusal]:
        found = parse_version(self.version())
        if found is None or found < VERSION_FLOOR:
            floor = ".".join(str(p) for p in VERSION_FLOOR)
            said = self.version() or "an unreadable version"
            return Refusal("antigravity_too_old",
                           f"Antigravity CLI {said} is older than {floor}, the first verified version for Automatos "
                           "Session Mode. Update `agy`, then retry.")
        if found > LAST_VERIFIED_VERSION and found not in _WARNED_NEWER_VERSIONS:
            _WARNED_NEWER_VERSIONS.add(found)
            log.warning("Antigravity CLI %s is newer than last verified %s — verify hook and transcript compatibility",
                        ".".join(map(str, found)), ".".join(map(str, LAST_VERIFIED_VERSION)))
        return None

    def logged_in(self) -> Optional[Refusal]:
        if is_api_key_mode(self._home):
            return Refusal("antigravity_api_key_mode",
                           "Antigravity CLI is configured with `modelProvider: \"gemini\"` (API-key billing). "
                           "Switch to your Google account sign-in (`agy`), then retry.")
        if has_local_login(self._home):
            return None
        probe = self.preset.auth_probe
        return Refusal(probe.code, probe.refusal)

    def preflight(self) -> Optional[Refusal]:
        if self._platform != "darwin":
            return Refusal("antigravity_platform_unverified",
                           "Antigravity CLI Session Mode is currently verified on macOS only (PRD-283 S2.2).")
        if not self.resolve_binary():
            return Refusal("antigravity_missing", self.preset.install_hint or "Antigravity CLI is not installed")
        refusal = self._too_old() or self.logged_in()
        if refusal is not None:
            return refusal
        reason = sandbox_unavailable_reason(self.sandbox, platform=self._platform)
        return Refusal("antigravity_sandbox_unavailable", reason) if reason else None

    # ── launch ──────────────────────────────────────────────────────────────
    def prepare(self, ctx: LaunchContext) -> Prepared:
        from ..policy import platform_secret_roots

        state_dir = ctx.state_dir or ctx.session_dir.parent.parent
        plugin_dir = plugin_root_for(state_dir, ctx.task_id)
        names = (ctx.session_tools or {}).get("names") if isinstance(ctx.session_tools, Mapping) else ()
        self._allowed_mcp_tools = frozenset(str(n) for n in (names or ()) if n)
        off_limits = (state_dir,) if state_dir else ()
        settings = build_session_settings(plugin_dir, ctx.extra_dirs, self.sandbox,
                                          secret_roots=platform_secret_roots(), off_limits=off_limits)
        hooks = build_hooks_document(self.preset.hook_timeout, ctx.hook_command or hook_command())
        mcp = build_mcp_document(ctx.session_tools)
        settings_path = write_plugin_bundle(plugin_dir, settings=settings, hooks=hooks, mcp=mcp)

        args: List[str] = ["--settings", str(settings_path), self.preset.add_dir_flag or "--add-dir", str(plugin_dir)]
        if self.sandbox is not None and self.sandbox.enabled:
            args.append("--sandbox")
        for folder in ctx.extra_dirs:
            if Path(folder) != ctx.session_dir and self.preset.add_dir_flag:
                args += [self.preset.add_dir_flag, str(folder)]
        return Prepared(args=args, cleanup_paths=(plugin_dir,))

    # ── the bus (camelCase protojson <-> snake_case canonical) ──────────────
    def normalize_event(self, raw: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        event = str(raw.get("hookEventName") or raw.get("hook_event_name") or "")
        if not event:
            return None
        base: Dict[str, Any] = {
            "session_id": raw.get("conversationId") or raw.get("session_id"),
            "transcript_path": raw.get("transcriptPath") or raw.get("transcript_path"),
            "cwd": raw.get("cwd"),
            "automatos_task_id": raw.get("automatos_task_id"),
        }
        if event == "PreInvocation":
            if int(raw.get("invocationNum") or 0) != 0:
                return None
            return {**base, "hook_event_name": "UserPromptSubmit"}
        if event in ("PreToolUse", "PostToolUse"):
            tc = raw.get("toolCall") if isinstance(raw.get("toolCall"), Mapping) else {}
            return {**base, "hook_event_name": event,
                    "tool_name": tc.get("name") or raw.get("tool_name") or "",
                    "tool_input": tc.get("args") if isinstance(tc.get("args"), Mapping) else raw.get("tool_input") or {},
                    "error": raw.get("error") or ""}
        if event == "Stop":
            reason = str(raw.get("terminationReason") or "")
            err = str(raw.get("error") or "").strip()
            if reason == "ERROR" or err:
                return {**base, "hook_event_name": "StopFailure", "error": reason or "error", "error_details": err}
            return {**base, "hook_event_name": "Stop"}
        if event == "SessionStart":
            return {**base, "hook_event_name": "SessionStart"}
        return None

    def render_response(self, event: str, reply: Reply) -> Optional[Dict[str, Any]]:
        if event == "PreToolUse":
            if reply.kind == "allow":
                return {"decision": "auto_approve"}
            if reply.kind == "deny":
                return {"decision": "deny", "reason": reply.reason}
        if event == "UserPromptSubmit" and reply.kind == "context" and reply.context:
            return {"injectSteps": [{"systemMessage": {"systemMessage": reply.context}}]}
        return {}

    # ── tools ───────────────────────────────────────────────────────────────
    def tool_intent(self, tool_name: str, tool_input: Mapping[str, Any]) -> ToolIntent:
        ti = tool_input if isinstance(tool_input, Mapping) else {}
        name = str(tool_name or "")
        if name == MCP_DISPATCH_TOOL:
            if str(ti.get("ServerName") or "") == QUALIFIED_MCP_SERVER_NAME and ti.get("ToolName"):
                return ToolIntent(tool=name, cls=ToolClass.PLATFORM, command=str(ti["ToolName"]))
            return ToolIntent(tool=name, cls=ToolClass.UNKNOWN)
        if name in SHELL_TOOLS:
            return ToolIntent(tool=name, cls=ToolClass.SHELL, command=str(ti.get("CommandLine") or ""))
        if name in FILE_READ_TOOLS:
            paths = _paths(ti)
            if name in ("read_file", "view_file") and len(paths) == 1 and _is_allowed_mcp_schema_read(
                paths[0], self._allowed_mcp_tools, self._home
            ):
                return ToolIntent(tool=name, cls=ToolClass.BENIGN, paths=paths)
            return ToolIntent(tool=name, cls=ToolClass.FILE_READ, paths=paths, globs=_globs(name, ti))
        if name in FILE_WRITE_TOOLS:
            return ToolIntent(tool=name, cls=ToolClass.FILE_WRITE, paths=_paths(ti))
        if name in WEB_TOOLS:
            targets = tuple(str(ti[k]) for k in ("Url", "url", "query", "domain") if ti.get(k))
            return ToolIntent(tool=name, cls=ToolClass.WEB, paths=targets)
        if name in BENIGN_TOOLS:
            return ToolIntent(tool=name, cls=ToolClass.BENIGN)
        return ToolIntent(tool=name, cls=ToolClass.UNKNOWN)

    # ── the record ──────────────────────────────────────────────────────────
    def transcript_path(self, cwd: str, session_id: str, home: Optional[Path] = None) -> Optional[Path]:
        return transcript_path(session_id, home if home is not None else self._home)

    def read_usage(self, transcript: Path) -> Dict[str, Any]:
        return read_transcript_usage(transcript)

    def last_text(self, transcript: Path) -> Optional[str]:
        return last_planner_text(transcript)

    def record_notes(self, transcript: Path) -> List[str]:
        return detect_schema_drift(transcript)


__all__ = [
    "AntigravityAdapter", "BENIGN_TOOLS", "FILE_READ_TOOLS", "FILE_WRITE_TOOLS",
    "LAST_VERIFIED_VERSION", "MCP_DISPATCH_TOOL", "SHELL_TOOLS", "VERSION_FLOOR",
    "WEB_TOOLS", "parse_version",
]
