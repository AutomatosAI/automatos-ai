"""PRD-328 US-102: AutomatosActionNormalizer & cross-harness canonical overlay.

EXP-074 proved upstream ``BuiltinActionNormalizer`` returns ``None`` for
Automatos's ``workspace_*`` and ``shell_exec`` tool names. This normalizer maps
Automatos-native and external CLI tool names onto official ATIF v2.0
``CanonicalAction`` fields while preserving any adapter-populated ``cwd`` and
``exit_code`` values.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional

from services.trajectories.atif_v2 import Action, CanonicalAction, TrajectoryDocument

_SHELL_TOOLS = frozenset({
    "workspace_exec",
    "shell_exec",
    "sandbox_exec",
    "run_command",
    "bash",
    "shell",
    "terminal",
    "exec_command",
})
_READ_TOOLS = frozenset({"workspace_read_file", "read_file", "read", "view_file", "cat_file"})
_WRITE_TOOLS = frozenset({
    "workspace_write_file",
    "workspace_edit_file",
    "write_file",
    "edit_file",
    "edit",
    "write",
    "str_replace_editor",
    "apply_patch",
})
_SEARCH_TOOLS = frozenset({
    "workspace_search_files",
    "workspace_grep",
    "workspace_list_dir",
    "grep",
    "glob",
    "find_files",
    "search_files",
    "websearch",
    "search_web",
})
_WEB_FETCH_TOOLS = frozenset({"webfetch", "web_fetch", "fetch_url", "read_url_content"})
_SUBAGENT_TOOLS = frozenset({"invoke_subagent", "delegate_task", "task", "spawn_subagent"})
_MESSAGE_TOOLS = frozenset({"send_message", "post_message", "send_email"})


def _first_str(args: Mapping[str, Any], *keys: str) -> Optional[str]:
    for key in keys:
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return None


def _norm_shell(action: Action, args: Mapping[str, Any]) -> CanonicalAction:
    existing = dict(action.canonical.shell_command) if (action.canonical and action.canonical.shell_command) else {}
    cmd = _first_str(args, "command", "CommandLine", "cmd", "script") or existing.get("command") or ""
    cwd = _first_str(args, "cwd", "workdir", "working_dir") or existing.get("cwd")
    exit_code = args.get("exit_code")
    if exit_code is None:
        exit_code = existing.get("exit_code")
    payload: Dict[str, Any] = {"command": cmd}
    if cwd:
        payload["cwd"] = cwd
    if isinstance(exit_code, int):
        payload["exit_code"] = exit_code
    return CanonicalAction(type="shell_command", shell_command=payload)


def _norm_read(_action: Action, args: Mapping[str, Any]) -> CanonicalAction:
    path = _first_str(args, "path", "file_path", "Path", "AbsolutePath", "filename") or ""
    return CanonicalAction(type="file_read", file_read={"scope": "workspace", "path": path})


def _norm_write(_action: Action, args: Mapping[str, Any]) -> CanonicalAction:
    path = _first_str(args, "path", "file_path", "Path", "TargetFile", "filename") or ""
    payload: Dict[str, Any] = {"scope": "workspace", "path": path}
    diff = _first_str(args, "diff", "patch")
    if diff:
        payload["diff"] = diff
    return CanonicalAction(type="file_write", file_write=payload)


def _norm_search(_action: Action, args: Mapping[str, Any]) -> CanonicalAction:
    query = _first_str(args, "query", "pattern", "Query", "glob", "regex") or ""
    return CanonicalAction(type="search", search={"query": query})


def _norm_web_fetch(_action: Action, args: Mapping[str, Any]) -> CanonicalAction:
    url = _first_str(args, "url", "Url", "uri") or ""
    return CanonicalAction(type="web_fetch", web_fetch={"url": url})


def _norm_subagent(_action: Action, args: Mapping[str, Any]) -> CanonicalAction:
    agent_name = _first_str(args, "role", "Role", "target_agent", "agent", "TypeName") or "subagent"
    payload: Dict[str, Any] = {"agent_name": agent_name}
    prompt = _first_str(args, "prompt", "Prompt", "title")
    if prompt:
        payload["prompt"] = prompt
    return CanonicalAction(type="subagent", subagent=payload)


def _norm_message(_action: Action, args: Mapping[str, Any]) -> CanonicalAction:
    recipient = _first_str(args, "recipient", "Recipient", "to", "channel")
    payload: Dict[str, Any] = {"recipients": [recipient] if recipient else []}
    return CanonicalAction(type="message_send", message_send=payload)


_DISPATCH: tuple[tuple[frozenset[str], Callable[[Action, Mapping[str, Any]], CanonicalAction]], ...] = (
    (_SHELL_TOOLS, _norm_shell),
    (_READ_TOOLS, _norm_read),
    (_WRITE_TOOLS, _norm_write),
    (_SEARCH_TOOLS, _norm_search),
    (_WEB_FETCH_TOOLS, _norm_web_fetch),
    (_SUBAGENT_TOOLS, _norm_subagent),
    (_MESSAGE_TOOLS, _norm_message),
)


class AutomatosActionNormalizer:
    """Map Automatos and common CLI tool calls onto ATIF v2.0 CanonicalAction overlays."""

    def normalize(self, action: Action) -> Optional[CanonicalAction]:
        lowered = (action.name or "").strip().lower()
        if not lowered:
            return None
        args: Mapping[str, Any] = action.arguments if isinstance(action.arguments, Mapping) else {}
        for tool_names, builder in _DISPATCH:
            if lowered in tool_names:
                return builder(action, args)
        return None


def normalize_document_actions(
    doc: TrajectoryDocument,
    normalizer: Optional[AutomatosActionNormalizer] = None,
    *,
    overwrite: bool = False,
) -> int:
    """Populate missing ``Action.canonical`` overlays without clobbering adapter fields."""
    norm = normalizer or AutomatosActionNormalizer()
    updated = 0
    for traj in doc.trajectories:
        for step in traj.steps:
            for act in step.actions or []:
                if act.canonical is not None and not overwrite:
                    continue
                cand = norm.normalize(act)
                if cand is not None:
                    act.canonical = cand
                    updated += 1
    return updated
