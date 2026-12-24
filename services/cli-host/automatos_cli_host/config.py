"""Host configuration — flags and environment, resolved once.

Everything the host needs to know about ITS machine and the backend it serves:

* ``--url`` / ``AUTOMATOS_URL``      — the local edition's API (default loopback:8000)
* ``--dir`` / ``AUTOMATOS_CLI_HOST_DIR`` — the host's state directory
  (token, allowlist, process table; files are ``0600``)
* ``--allow DIR`` (repeatable)      — directories sessions may work in; the
  Makefile passes ``./workspaces`` so the compose default works out of the box
* ``--pair CODE``                   — pair with the one-time code from Settings
* ``--name``                        — how this host appears in the fleet
* ``--once``                        — one claim/run cycle then exit (tests, cron)
* ``--max-sessions``                — 0 = no cap (owner decision Q5)
* ``--cli-binary ID=PATH`` (repeatable) / ``AUTOMATOS_CLI_BINARIES`` — an explicit
  binary for one CLI (``claude=/opt/homebrew/bin/claude``); default = the
  operator's login-shell PATH, per CLI (design §7)
* ``--no-session-sandbox``          — run Claude Code and GitHub Copilot sessions without
  their OS sandbox (``sandbox.py``, ``adapters/copilot_sandbox.py``); for a host
  that is already isolated (a VM, a container, a dedicated user with no credentials)
* ``--session-allow-domain HOST`` (repeatable) — a host sandboxed commands may
  reach, on top of the package registries
* ``--dev-box``                     — this machine is the owner's development machine:
  Claude Code sessions commit, push their own branch and open pull requests with
  the GitHub token in ``<dir>/agent-github-token`` (``dev_box.py``); off by default

No secrets are ever taken from flags or the environment: the host token is
minted by the backend at pairing and lives only in the state directory, and the
dev-box token is a file the owner puts there.
"""
from __future__ import annotations

import argparse
import os
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .permission_modes import PERMISSION_MODES, UNLISTED_BASH_MODES
from .presets import MAX_HOLD_SECONDS
from .sandbox import DEFAULT_ALLOWED_DOMAINS, SessionSandbox

DEFAULT_URL = "http://127.0.0.1:8000"
DEFAULT_STATE_DIR = Path.home() / ".automatos" / "cli-host"
DEFAULT_POLL_SECONDS = 5.0
DEFAULT_HEARTBEAT_SECONDS = 30.0
DEFAULT_EVENT_FLUSH_SECONDS = 5.0
DEFAULT_SESSION_TIMEOUT_SECONDS = 4 * 3600
# How long a permission card waits for a human before the session gives up.
DEFAULT_ASK_TIMEOUT_SECONDS = 3600.0
DEFAULT_STARTUP_TIMEOUT_SECONDS = 180.0
DEFAULT_CLAIM_BATCH = 5
# Dev-box mode: the GitHub token sessions push with, mode 0600, in the state directory.
DEV_BOX_TOKEN_FILENAME = "agent-github-token"


@dataclass
class HostConfig:
    url: str = DEFAULT_URL
    state_dir: Path = DEFAULT_STATE_DIR
    allow_dirs: List[Path] = field(default_factory=list)
    # Where a ticket with no folder runs (<root>/sessions/<ticket>): the deliverables
    # root compose mounts as the workspace root. None = the first registered root.
    default_root: Optional[Path] = None
    pair_code: Optional[str] = None
    name: str = field(default_factory=lambda: socket.gethostname() or "cli-host")
    once: bool = False
    max_sessions: int = 0  # 0 = unlimited
    poll_seconds: float = DEFAULT_POLL_SECONDS
    heartbeat_seconds: float = DEFAULT_HEARTBEAT_SECONDS
    event_flush_seconds: float = DEFAULT_EVENT_FLUSH_SECONDS
    session_timeout_seconds: float = DEFAULT_SESSION_TIMEOUT_SECONDS
    # A permission card is answered by a PERSON, who is not necessarily at the
    # desk: night 1 (2026-09-18) expired every hold raised while Gerard was away,
    # at two minutes, while a question grant gets 24 hours. An hour is long
    # enough to come back from lunch and short enough that a session does not
    # hold a slot overnight.
    ask_timeout: float = DEFAULT_ASK_TIMEOUT_SECONDS
    # manual | edits | plan | auto — every session on this host, whatever the ticket says;
    # None = the agent's or the workspace's mode, carried by the claim (permission_modes.py).
    permission_mode: Optional[str] = None
    session_sandbox: SessionSandbox = field(default_factory=SessionSandbox)  # sandbox.py
    startup_timeout_seconds: float = DEFAULT_STARTUP_TIMEOUT_SECONDS
    claim_batch: int = DEFAULT_CLAIM_BATCH
    cli_binaries: Dict[str, str] = field(default_factory=dict)  # per-CLI explicit path; default = the user's PATH
    use_worktrees: bool = True
    verbose: bool = False
    # PRD-239 S7: the Canvas terminal — the operator's own shell served on the
    # loopback. 0 = an ephemeral port (announced in the host's capabilities).
    terminal_enabled: bool = True
    terminal_port: int = 0
    # Dev-box mode (dev_box.py): Claude Code sessions publish their own work with the
    # GitHub token in ``dev_box_token_path``. Off = sessions never push, as before.
    dev_box: bool = False

    # service actions (PRD-235 W3): install | uninstall | status | restart | nudge | None (= run)
    service_action: Optional[str] = None

    @property
    def token_path(self) -> Path:
        return self.state_dir / "host.json"

    @property
    def dev_box_token_path(self) -> Path:
        return self.state_dir / DEV_BOX_TOKEN_FILENAME

    @property
    def pid_path(self) -> Path:
        return self.state_dir / "host.pid"

    @property
    def allowlist_path(self) -> Path:
        return self.state_dir / "allowlist.json"

    @property
    def process_table_path(self) -> Path:
        return self.state_dir / "sessions.json"

    @property
    def refused_results_dir(self) -> Path:
        return self.state_dir / "refused-results"

    @property
    def socket_path(self) -> Path:
        return self.state_dir / "hooks.sock"

    @property
    def sessions_dir(self) -> Path:
        return self.state_dir / "sessions"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="automatos-cli-host",
        description="Run Automatos tickets as your own Claude Code sessions on this machine.",
    )
    p.add_argument("--url", default=os.environ.get("AUTOMATOS_URL", DEFAULT_URL),
                   help=f"local edition API (default {DEFAULT_URL})")
    p.add_argument("--dir", default=os.environ.get("AUTOMATOS_CLI_HOST_DIR", str(DEFAULT_STATE_DIR)),
                   help="host state directory (token, allowlist, process table)")
    p.add_argument("--allow", action="append", default=[], metavar="DIR",
                   help="a directory sessions may work in (repeatable); registered directories only")
    p.add_argument("--default-root", default=None, metavar="DIR",
                   help="where a ticket with no folder runs (<DIR>/sessions/<ticket>); registered too. "
                        "make cli-host passes the deliverables root. Default: the first registered directory")
    p.add_argument("--pair", default=None, metavar="CODE",
                   help="pair this host with the one-time code from Settings → Session mode")
    p.add_argument("--name", default=None, help="how this host appears in the fleet")
    p.add_argument("--once", action="store_true", help="one claim/run cycle, then exit")
    p.add_argument("--max-sessions", type=int, default=0,
                   help="concurrent sessions (0 = no cap, the default)")
    p.add_argument("--cli-binary", action="append", default=[], metavar="ID=PATH",
                   help="an explicit binary for one CLI, e.g. claude=/opt/homebrew/bin/claude (repeatable; "
                        "default: the one on your login-shell PATH). Env: AUTOMATOS_CLI_BINARIES=claude=/p,codex=/q")
    p.add_argument("--no-worktrees", action="store_true",
                   help="run sessions in the registered directory itself instead of a git worktree")
    p.add_argument("--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS)
    _add_session_args(p)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--no-terminal", action="store_true",
                   help="do not serve the Canvas terminal (your own shell on 127.0.0.1 for the browser on this machine)")
    p.add_argument("--terminal-port", type=int, default=0,
                   help="fixed loopback port for the Canvas terminal (default: an ephemeral port, announced to the backend)")
    _add_service_args(p)
    return p


def _add_session_args(p: argparse.ArgumentParser) -> None:
    """What a session may do, and how long the host waits on it."""
    p.add_argument("--session-timeout", type=float, default=DEFAULT_SESSION_TIMEOUT_SECONDS,
                   help="wall-clock cap per session turn, seconds")
    p.add_argument("--permission-mode", choices=PERMISSION_MODES, default=None,
                   help="every session on this host runs in this mode, whatever its agent or workspace says "
                        "(default: theirs, set on Settings → Session mode): manual asks for every edit and "
                        "unlisted command, edits runs edits, plan approves a plan first, auto runs unlisted "
                        "commands too. Never-allowed commands are refused in every mode")
    # Replaced by --permission-mode (allow = auto, ask = edits); parsed until 2026-12-31
    # so a service installed with it still starts (permission_modes.UNLISTED_BASH_MODES).
    p.add_argument("--unlisted-bash", choices=tuple(UNLISTED_BASH_MODES), default=None, help=argparse.SUPPRESS)
    p.add_argument("--no-session-sandbox", action="store_true",
                   help="run Claude Code and GitHub Copilot sessions WITHOUT their OS sandbox: build and test commands then run with "
                        "your full user rights, home directory and network. Only on a host that is already "
                        "isolated (a VM, a container, a dedicated user with no credentials)")
    p.add_argument("--session-allow-domain", action="append", default=[], metavar="HOST",
                   help="a host sandboxed session commands may reach, on top of the package registries "
                        f"({', '.join(DEFAULT_ALLOWED_DOMAINS)}); repeatable")
    p.add_argument("--dev-box", action="store_true",
                   help="this machine is your development machine: Claude Code sessions commit, push their own "
                        f"branch and open pull requests with the GitHub token in <dir>/{DEV_BOX_TOKEN_FILENAME} "
                        "(mode 0600). Pushing to the default and release branches, merging and access stay refused")
    p.add_argument("--ask-timeout", type=float, default=DEFAULT_ASK_TIMEOUT_SECONDS,
                   help=("seconds a session waits for the operator to answer a permission card before "
                         f"denying (default {int(DEFAULT_ASK_TIMEOUT_SECONDS)}); inside a turn never more than "
                         f"{int(MAX_HOLD_SECONDS)}, the longest a CLI's hook waits"))
    p.add_argument("--startup-timeout", type=float, default=DEFAULT_STARTUP_TIMEOUT_SECONDS,
                   help="seconds to wait for a session to report SessionStart (login screens and dialogs never do)")


def _add_service_args(p: argparse.ArgumentParser) -> None:
    """Run, stop or restart this host as a login service."""
    svc = p.add_mutually_exclusive_group()
    svc.add_argument("--install", dest="service_action", action="store_const", const="install",
                     help="run this host as a login service (launchd on macOS, systemd --user on Linux) with these arguments")
    svc.add_argument("--uninstall", dest="service_action", action="store_const", const="uninstall",
                     help="remove the login service")
    svc.add_argument("--service-status", dest="service_action", action="store_const", const="status",
                     help="is the login service installed and running?")
    svc.add_argument("--restart-service", dest="service_action", action="store_const", const="restart",
                     help="restart the login service now")
    svc.add_argument("--nudge", dest="service_action", action="store_const", const="nudge",
                     help="ask the running host to drain and restart (SIGHUP) — `make up` does this after a rebuild")


def parse_cli_binaries(flags: List[str], env_value: Optional[str] = None) -> Dict[str, str]:
    """``ID=PATH`` pairs from the repeatable flag and the comma-separated env var;
    flags win over the environment. A pair without ``=`` or an empty side is refused."""
    out: Dict[str, str] = {}
    pairs = [x.strip() for x in (env_value or "").split(",") if x.strip()] + list(flags or [])
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"--cli-binary expects ID=PATH, got {pair!r}")
        cli_id, path = pair.split("=", 1)
        cli_id, path = cli_id.strip().lower(), path.strip()
        if not cli_id or not path:
            raise SystemExit(f"--cli-binary expects ID=PATH, got {pair!r}")
        out[cli_id] = path
    return out


def parse_args(argv: Optional[List[str]] = None) -> HostConfig:
    ns = build_parser().parse_args(argv)
    cfg = HostConfig(
        url=ns.url.rstrip("/"),
        state_dir=Path(ns.dir).expanduser(),
        allow_dirs=[Path(d).expanduser() for d in ns.allow],
        default_root=Path(ns.default_root).expanduser() if ns.default_root else None,
        pair_code=ns.pair,
        once=ns.once,
        max_sessions=max(0, ns.max_sessions),
        poll_seconds=max(1.0, ns.poll_seconds),
        session_timeout_seconds=max(60.0, ns.session_timeout),
        ask_timeout=max(5.0, ns.ask_timeout),
        permission_mode=ns.permission_mode or UNLISTED_BASH_MODES.get(ns.unlisted_bash or ""),
        session_sandbox=SessionSandbox(
            enabled=not ns.no_session_sandbox,
            allowed_domains=tuple(dict.fromkeys((*DEFAULT_ALLOWED_DOMAINS, *ns.session_allow_domain))),
        ),
        startup_timeout_seconds=max(10.0, ns.startup_timeout),
        cli_binaries=parse_cli_binaries(ns.cli_binary, os.environ.get("AUTOMATOS_CLI_BINARIES")),
        use_worktrees=not ns.no_worktrees,
        verbose=ns.verbose,
        service_action=ns.service_action,
        terminal_enabled=not ns.no_terminal,
        terminal_port=max(0, min(65535, int(ns.terminal_port or 0))),
        dev_box=ns.dev_box,
    )
    if ns.name:
        cfg.name = ns.name
    return cfg
