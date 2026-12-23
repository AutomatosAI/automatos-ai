"""Antigravity per-session ephemeral plugin, settings, and operator probes (PRD-283 D2, D6, D7).

All host control files for a turn live inside ``<state_dir>/sessions/.host-config/<task_id>/``
(mode ``0700``), which sits under ``ctx.off_limits`` and is NEVER added to
``ctx.extra_dirs``:

* ``settings.json`` (mode ``0600``) — passed via ``--settings`` (never saved by
  ``agy``), pinning ``agentMode: ""`` + ``toolPermission: "request-review"`` and
  denying ``read_file(<plugin_dir>)`` in the OS terminal sandbox.
* ``.agents/plugins/automatos/plugin.json``
* ``.agents/plugins/automatos/hooks.json`` (mode ``0600``) — all five lifecycle
  events under one ``"automatos-cli-host-gate"`` key.
* ``.agents/plugins/automatos/mcp_config.json`` (mode ``0600``, created with
  ``O_CREAT | O_EXCL``) — Streamable HTTP MCP server with the ticket's bearer token.

Automatos never writes to the operator's repository or to ``~/.gemini/`` config files.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from ..sandbox import CREDENTIAL_PATHS, SessionSandbox
from ..secret_reach import secret_files as platform_secret_files
from ..session_files import HOST_CONFIG_DIRNAME, host_config_dir
from .copilot_home import write_private
from .copilot_sandbox import deny_all_but

PLUGIN_NAME = "automatos"
MCP_SERVER_NAME = "automatos"
# Antigravity namespaces a plugin's MCP server as ``<plugin_name>_<server_name>``.
QUALIFIED_MCP_SERVER_NAME = f"{PLUGIN_NAME}_{MCP_SERVER_NAME}"
HOOK_KEY = "automatos-cli-host-gate"
SETTINGS_FILENAME = "settings.json"
PLUGIN_MANIFEST_FILENAME = "plugin.json"
HOOKS_FILENAME = "hooks.json"
MCP_CONFIG_FILENAME = "mcp_config.json"
REQUIRED_HOOK_EVENTS: Tuple[str, ...] = ("SessionStart", "PreInvocation", "PreToolUse", "PostToolUse", "Stop")
GROUPED_HOOK_EVENTS = frozenset({"PreToolUse", "PostToolUse"})
CLI_DATA_SUBDIR = Path(".gemini") / "antigravity-cli"
API_KEY_PROVIDER = "gemini"


def operator_cli_dir(home: Optional[Path] = None) -> Path:
    """The operator's Antigravity CLI data dir (``~/.gemini/antigravity-cli``)."""
    return (home or Path.home()) / CLI_DATA_SUBDIR


def read_operator_settings(home: Optional[Path] = None) -> Dict[str, Any]:
    """Read-only view of ``~/.gemini/antigravity-cli/settings.json`` (``{}`` if absent)."""
    path = operator_cli_dir(home) / SETTINGS_FILENAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def is_api_key_mode(home: Optional[Path] = None) -> bool:
    """True when the operator configured ``modelProvider: "gemini"`` (API-key billing)."""
    provider = str(read_operator_settings(home).get("modelProvider") or "").strip().lower()
    return provider == API_KEY_PROVIDER


def has_local_login(home: Optional[Path] = None) -> bool:
    """Offline check for a locally initialised Antigravity CLI installation (PRD-283 O1).

    Never reads any credential value: OAuth tokens live in the OS keyring, while
    first-run sign-in creates ``installation_id`` (and ``jetski_state.pbtxt``) in
    ``~/.gemini/antigravity-cli/``. Expired tokens are caught at runtime by
    ``turn_end.sign_in_failure`` (``authentication required``).
    """
    cli_dir = operator_cli_dir(home)
    return (cli_dir / "installation_id").is_file()


_APPARMOR_SKIP_SUFFIXES = (
    ".dpkg-old", ".dpkg-new", ".dpkg-dist", ".dpkg-bak", ".rpmnew", ".rpmsave", ".ucf-old", ".ucf-dist",
)
_APPARMOR_VAR_RE = re.compile(r"@\{[A-Za-z0-9_]+\}")
_USERNS_ALLOW_RE = re.compile(r"^\s*(?:allow\s+)?userns(?:\s+[^,]+)?\s*,")


def _read_sysctl(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _profile_matches_binary(header: str, resolved_binary: str, home: str) -> bool:
    expanded = header.replace("@{HOME}", home)
    try:
        tokens = set(shlex.split(expanded))
    except ValueError:
        tokens = {tok.strip('"') for tok in expanded.split()}
    return resolved_binary in tokens


def _file_grants_userns(text: str, resolved_binary: str, home: str) -> bool:
    """True when a top-level profile for ``resolved_binary`` directly grants ``userns``."""
    in_match = False
    depth = 0
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        expanded = line.replace("@{HOME}", home)
        brace_view = _APPARMOR_VAR_RE.sub("", expanded)
        body = expanded
        if depth == 0 and "{" in brace_view:
            header, body = brace_view.split("{", 1)
            in_match = _profile_matches_binary(header, resolved_binary, home)
        next_depth = max(0, depth + brace_view.count("{") - brace_view.count("}"))
        # Only rules directly inside the matched top-level profile (depth == 1, or single-line
        # ``profile ... { userns, }`` transitioning 0 -> 0) apply to the binary; nested child
        # profiles / hats (depth >= 2) do not grant userns to the parent.
        in_top_level = in_match and (
            (depth == 0 and "{" in brace_view and next_depth <= 1)
            or (depth == 1 and next_depth <= 1)
        )
        if in_top_level and _USERNS_ALLOW_RE.match(body):
            return True
        depth = next_depth
        if depth == 0:
            in_match = False
    return False


def _has_apparmor_userns_profile(binary: Optional[str], apparmor_dir: Path = Path("/etc/apparmor.d")) -> bool:
    """Static preflight check for a ``userns`` profile on ``os.path.realpath(binary)``.

    AppArmor attaches profiles to the resolved executable path (not symlinks). Reading
    ``/etc/apparmor.d`` cannot prove ``apparmor_parser -r`` has loaded the profile because
    ``/sys/kernel/security/apparmor/profiles`` is root-only; runtime post-spawn verification
    of ``/proc/<pid>/attr/apparmor/current`` is tracked as a follow-up.
    """
    if not binary or not apparmor_dir.is_dir():
        return False
    resolved_binary = os.path.realpath(binary)
    home = str(Path.home())
    try:
        entries = list(apparmor_dir.iterdir())
    except OSError:
        return False
    for entry in entries:
        if entry.name.startswith(".") or entry.name.endswith(_APPARMOR_SKIP_SUFFIXES) or not entry.is_file():
            continue
        try:
            text = entry.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if _file_grants_userns(text, resolved_binary, home):
            return True
    return False


def _linux_sandbox_unavailable_reason(
    binary: Optional[str], *, proc_sys: Path = Path("/proc/sys"), apparmor_dir: Path = Path("/etc/apparmor.d")
) -> Optional[str]:
    """Verify Linux unprivileged user namespaces for Antigravity's built-in ``exebox`` sandbox."""
    max_ns = _read_sysctl(proc_sys / "user" / "max_user_namespaces")
    if max_ns is None:
        return ("Antigravity's terminal sandbox requires Linux unprivileged user namespaces, but "
                "`/proc/sys/user/max_user_namespaces` could not be read. Verify user namespaces are enabled, "
                "or start the CLI host with `--no-session-sandbox` on an already-isolated host.")
    try:
        max_ns_int = int(max_ns)
    except ValueError:
        max_ns_int = 0
    if max_ns_int <= 0:
        return ("Antigravity's terminal sandbox needs unprivileged user namespaces on Linux "
                "(user.max_user_namespaces = 0). Raise it via sysctl, or start the CLI host with "
                "`--no-session-sandbox` on an already-isolated host.")
    if _read_sysctl(proc_sys / "kernel" / "unprivileged_userns_clone") == "0":
        return ("Antigravity's terminal sandbox needs unprivileged user namespaces on Linux "
                "(kernel.unprivileged_userns_clone = 0). Enable them (`sudo sysctl -w "
                "kernel.unprivileged_userns_clone=1`), or start the CLI host with `--no-session-sandbox` "
                "on an already-isolated host.")
    if (
        _read_sysctl(proc_sys / "kernel" / "apparmor_restrict_unprivileged_userns") == "1"
        and not _has_apparmor_userns_profile(binary, apparmor_dir)
    ):
        target = os.path.realpath(binary) if binary else "agy"
        return ("Antigravity's terminal sandbox is blocked by AppArmor on this Linux host "
                "(kernel.apparmor_restrict_unprivileged_userns = 1). Add an AppArmor profile granting "
                f"`userns` to `{target}` and load it (`sudo apparmor_parser -r /etc/apparmor.d/agy`) "
                "(or run `sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0`), "
                "or start the CLI host with `--no-session-sandbox` on an already-isolated host.")
    return None


def sandbox_unavailable_reason(
    sandbox: Optional[SessionSandbox], *, platform: Optional[str] = None, binary: Optional[str] = None
) -> Optional[str]:
    """None when the host can run ``agy --sandbox`` (or sandboxing is off); else why not."""
    if sandbox is None or not sandbox.enabled:
        return None
    plat = platform or sys.platform
    if plat == "darwin":
        if shutil.which("sandbox-exec") or os.path.exists("/usr/bin/sandbox-exec"):
            return None
        return ("Antigravity's terminal sandbox needs `sandbox-exec` on macOS. Install Xcode Command Line Tools, "
                "or start the CLI host with `--no-session-sandbox` on an already-isolated host.")
    if plat == "linux":
        return _linux_sandbox_unavailable_reason(binary)
    return ("Antigravity's terminal sandbox has not yet been verified on this platform (PRD-283 S2.2). "
            "Start the CLI host with `--no-session-sandbox` on an already-isolated host.")


def plugin_root_for(state_dir: Path, task_id: str) -> Path:
    """The session's host-only config folder, ``<state_dir>/sessions/.host-config/<task_id>``
    (``session_files.host_config_dir``) — inside ``off_limits``, outside ``extra_dirs``."""
    tid = str(task_id or "").strip()
    if not tid or "/" in tid or "\\" in tid or tid in (".", "..") or ".." in tid:
        raise ValueError(f"invalid task_id for plugin root: {task_id!r}")
    base = (Path(state_dir) / "sessions" / HOST_CONFIG_DIRNAME).resolve()
    target = host_config_dir(Path(state_dir).resolve() / "sessions" / tid).resolve()
    if target.parent != base:
        raise ValueError(f"plugin root escapes the host config folder: {task_id!r}")
    return target


def _hook_handler(cmd: str, event_name: str, timeout: int) -> Dict[str, Any]:
    return {"type": "command", "command": f"{cmd} --event {event_name}", "timeout": int(timeout)}


def build_hooks_document(timeout_for, cmd: str) -> Dict[str, Any]:
    """Build ``hooks.json`` with all five required Antigravity events under one key."""
    spec: Dict[str, Any] = {"enabled": True}
    for agy_event in REQUIRED_HOOK_EVENTS:
        bus_event = "UserPromptSubmit" if agy_event == "PreInvocation" else agy_event
        timeout = int(timeout_for(bus_event) or 60)
        handler = _hook_handler(cmd, agy_event, timeout)
        if agy_event in GROUPED_HOOK_EVENTS:
            spec[agy_event] = [{"matcher": "*", "hooks": [handler]}]
        else:
            spec[agy_event] = [handler]
    missing = [ev for ev in REQUIRED_HOOK_EVENTS if ev not in spec]
    if missing:
        raise RuntimeError(f"Antigravity hooks.json missing required events: {missing}")
    return {HOOK_KEY: spec}


def build_mcp_document(session_tools: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """Streamable HTTP MCP server entry carrying this ticket's bearer token, or None."""
    if not isinstance(session_tools, Mapping):
        return None
    url = str(session_tools.get("url") or "").strip()
    token = str(session_tools.get("token") or "").strip()
    if not url or not token:
        return None
    return {
        "mcpServers": {
            MCP_SERVER_NAME: {
                "url": url,
                "headers": {"Authorization": f"Bearer {token}"},
            }
        }
    }


def _canonical_variants(path: Path) -> Tuple[str, ...]:
    expanded = Path(os.path.expanduser(str(path)))
    resolved = expanded.resolve()
    return (str(resolved),) if str(resolved) == str(expanded) else (str(resolved), str(expanded))


def _deny_rules(plugin_dir: Path, secret_roots: Sequence[Path], off_limits: Sequence[Path],
                granted: Sequence[Path] = ()) -> list:
    """``permissions.deny`` entries compiled into Antigravity's OS sandbox (PRD-283 D2/D8)."""
    seen: Dict[str, None] = {}
    def _add(p: Path) -> None:
        for variant in _canonical_variants(p):
            seen[f"read_file({variant})"] = None

    _add(plugin_dir)
    for cred in CREDENTIAL_PATHS:
        _add(Path(cred))
    from ..policy import _is_secret_name

    for root in secret_roots:
        resolved = Path(root).expanduser().resolve()
        for name in (".env", ".env.local", ".env.production", ".env.development", ".credential_key"):
            _add(resolved / name)
        for found in platform_secret_files(resolved, _is_secret_name):
            _add(found)
    granted_resolved = tuple(Path(g).expanduser().resolve() for g in granted)
    for folder in off_limits:
        resolved = Path(folder).expanduser().resolve()
        denied = deny_all_but(resolved, granted_resolved) if granted_resolved else [resolved]
        for target in denied:
            _add(target)
        for name in ("host.json", "agent-github-token", "sessions.json", "allowlist.json", "agents"):
            _add(resolved / name)
        _add(resolved / "sessions" / HOST_CONFIG_DIRNAME)
    return list(seen)


def build_session_settings(plugin_dir: Path, extra_dirs: Sequence[Path], sandbox: Optional[SessionSandbox],
                           secret_roots: Sequence[Path] = (), off_limits: Sequence[Path] = (),
                           granted: Sequence[Path] = ()) -> Dict[str, Any]:
    """Session-only ``settings.json`` passed via ``--settings`` (never saved by ``agy``).

    ``<cwd>`` is intentionally omitted from ``trustedWorkspaces`` (PRD-283 D2).
    """
    sandbox_on = bool(sandbox and sandbox.enabled)
    resolved_plugin = Path(plugin_dir).expanduser().resolve()
    trusted = [str(resolved_plugin), *(str(d) for d in extra_dirs if str(d) != str(resolved_plugin))]
    permissions: Dict[str, Any] = {"deny": _deny_rules(resolved_plugin, secret_roots, off_limits, granted=granted)}
    if sandbox_on and sandbox and sandbox.allowed_domains:
        permissions["allow"] = [f"read_url({domain})" for domain in sandbox.allowed_domains]
    return {
        "agentMode": "",
        "toolPermission": "request-review",
        "enableTerminalSandbox": sandbox_on,
        "artifactReviewPolicy": "always-proceed",
        "notifications": False,
        "showTips": False,
        "showFeedbackSurvey": False,
        "disableSlashCommands": True,
        "trustedWorkspaces": trusted,
        "permissions": permissions,
    }


def write_plugin_bundle(plugin_dir: Path, *, settings: Mapping[str, Any], hooks: Mapping[str, Any],
                        mcp: Optional[Mapping[str, Any]]) -> Path:
    """Write ``settings.json`` and ``.agents/plugins/automatos/{plugin,hooks,mcp_config}.json``."""
    plugin_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(plugin_dir, 0o700)
    settings_path = write_private(plugin_dir / SETTINGS_FILENAME, settings)
    bundle_dir = plugin_dir / ".agents" / "plugins" / PLUGIN_NAME
    bundle_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_private(bundle_dir / PLUGIN_MANIFEST_FILENAME, {"name": PLUGIN_NAME})
    hooks_entry = hooks.get(HOOK_KEY) if isinstance(hooks, Mapping) else None
    if not isinstance(hooks_entry, Mapping) or not all(ev in hooks_entry for ev in REQUIRED_HOOK_EVENTS):
        raise RuntimeError("refusing to write incomplete Antigravity hooks.json")
    write_private(bundle_dir / HOOKS_FILENAME, hooks)
    mcp_path = bundle_dir / MCP_CONFIG_FILENAME
    if mcp is not None:
        write_private(mcp_path, mcp)
    elif mcp_path.exists():
        mcp_path.unlink()
    return settings_path


__all__ = [
    "CLI_DATA_SUBDIR", "HOOK_KEY", "HOOKS_FILENAME", "MCP_CONFIG_FILENAME", "MCP_SERVER_NAME",
    "PLUGIN_MANIFEST_FILENAME", "PLUGIN_NAME", "QUALIFIED_MCP_SERVER_NAME", "REQUIRED_HOOK_EVENTS",
    "SETTINGS_FILENAME", "build_hooks_document", "build_mcp_document", "build_session_settings",
    "has_local_login", "is_api_key_mode", "operator_cli_dir", "plugin_root_for",
    "read_operator_settings", "sandbox_unavailable_reason", "write_plugin_bundle",
]
