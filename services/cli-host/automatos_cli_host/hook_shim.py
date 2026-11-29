"""The hook shim — what Claude Code runs on every lifecycle event.

Reads the hook payload from stdin, forwards it to the host over the loopback
Unix socket (``AUTOMATOS_HOST_SOCK``, set in the session's environment by the
host), prints the host's one-line JSON answer to stdout, exits 0. On Windows the
host is a named pipe instead, and ``AUTOMATOS_HOST_KEY`` is set: both ends prove
they hold that key (``hook_pipe.py``) before the payload moves.

Fail posture: for the two events where silence would hand control to the CLI's
own permission prompt (``PreToolUse``, ``PermissionRequest``) an unreachable
host is a DENY with a reason — never a prompt nobody watches. For every other
event silence is fine (exit 0, no output).

CLI adapter design §5: the shim is the same file for every CLI — it forwards
bytes and answers bytes; translation happens in the host, in the adapter. Its
ONE per-CLI fact is the shape of that offline deny, picked by ``AUTOMATOS_CLI``
(set in the session's environment by the host) from the table below. Nothing
else here knows which CLI is running.

Standard library only; it must start fast — the CLI waits for it.
"""
from __future__ import annotations

import json
import os
import socket
import struct
import sys

_GATED_EVENTS = ("PreToolUse", "PermissionRequest")
_CONNECT_TIMEOUT = 3.0
# The keyed channel's connect, host check, handshake and send must finish in this
# long, or the call is denied: a hook the CLI times out lets the tool run.
_HANDSHAKE_SECONDS = 5.0
NOT_CONFIGURED = "Automatos CLI host socket is not configured"
UNREACHABLE_MARK = "Automatos CLI host is unreachable"
NOT_THE_HOST_MARK = "Automatos hook socket is not the host's"
UNREACHABLE = f"{UNREACHABLE_MARK} — call denied"
NOT_THE_HOST = f"the {NOT_THE_HOST_MARK} — call denied"
# F234: a CLI that runs its hooks inside its own sandbox (Copilot) is granted the
# socket path read-write so they can reach the host — which would also let a
# sandboxed command unlink it and bind its own. So the process at the other end
# must be the host (``AUTOMATOS_HOST_PID``, set in the session's environment).
_SOL_LOCAL, _LOCAL_PEERPID = 0, 0x002          # macOS <sys/un.h>
_PIPE_PREFIX = "\\\\.\\pipe\\"                    # hook_pipe.PIPE_PREFIX, without importing the host


class _NotTheHost(Exception):
    """The other end of the channel is not the process that started this session."""


def _deny_claude_shaped(event: str, reason: str) -> dict:
    """The Claude Code wire shape — Codex reads the same one."""
    if event == "PermissionRequest":
        return {"hookSpecificOutput": {"hookEventName": "PermissionRequest",
                                       "decision": {"behavior": "deny", "message": reason}}}
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                   "permissionDecision": "deny",
                                   "permissionDecisionReason": reason}}


def _deny_decision_reason(event: str, reason: str) -> dict:
    """Decision/reason wire shape used by Antigravity (PRD-283)."""
    return {"decision": "deny", "reason": reason}


# The offline deny per CLI id. An unknown id gets the Claude shape —
# the shim must always answer SOMETHING that is a refusal.
_OFFLINE_DENY = {
    "claude": _deny_claude_shaped,
    "codex": _deny_claude_shaped,
    "copilot": _deny_claude_shaped,   # Copilot reads Claude-format hook output (PRD-253)
    "antigravity": _deny_decision_reason,  # Antigravity reads {decision, reason} (PRD-283)
}
# CLIs whose hook contract expects explicit ``{}`` JSON on stdout for non-gated events
# rather than empty output (PRD-283 S0.1).
_EXPLICIT_EMPTY_CLIS = frozenset({"antigravity"})


def _cli_id() -> str:
    return (os.environ.get("AUTOMATOS_CLI") or "claude").strip().lower()


def _deny(event: str, reason: str) -> str:
    render = _OFFLINE_DENY.get(_cli_id(), _deny_claude_shaped)
    return json.dumps(render(event, reason))


def _write_non_gated_empty() -> None:
    if _cli_id() in _EXPLICIT_EMPTY_CLIS:
        sys.stdout.write("{}")


def _argv_event(argv) -> str:
    """The event a hook entry names on its own command line (``--event <Name>``).

    Design §5 ``event_name_source: argv``: some CLIs send a payload with no event
    name in it — Copilot's ``permissionRequest`` and ``notification`` hooks exist
    only in its camelCase format (PRD-253 S0.4) — so the entry the adapter writes
    says which event it is. A name in the payload always wins."""
    if "--event" in argv:
        i = argv.index("--event")
        return argv[i + 1] if i + 1 < len(argv) else ""
    return ""


def _payload(raw: str, argv) -> dict:
    """The hook payload from stdin — the event named on the command line when the
    payload carries none — tagged with this session's ticket."""
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except ValueError:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    if not payload.get("hook_event_name"):
        event_name = payload.get("hookEventName") or _argv_event(argv)
        if event_name:
            payload["hook_event_name"] = event_name
    payload.setdefault("automatos_task_id", os.environ.get("AUTOMATOS_TASK_ID"))
    return payload


def _peer_pid(s: socket.socket) -> int:
    """The PID at the other end of ``s``; 0 when the platform cannot tell, or a PID
    namespace hides it (Linux's sandbox bind-mounts the socket, which a sandboxed
    command cannot unlink)."""
    try:
        if sys.platform == "darwin":
            return int.from_bytes(s.getsockopt(_SOL_LOCAL, _LOCAL_PEERPID, 4), sys.byteorder, signed=True)
        if hasattr(socket, "SO_PEERCRED"):
            return struct.unpack("3i", s.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))[0]
    except OSError:
        return 0
    return 0


def _is_the_host(s: socket.socket) -> bool:
    """The socket's peer is the host that started this session, when it said so."""
    expected = (os.environ.get("AUTOMATOS_HOST_PID") or "").strip()
    peer = _peer_pid(s) if expected else 0
    return peer <= 0 or str(peer) == expected


def _pipe_server_pid(handle: int):
    """The PID serving a named pipe; None when Windows cannot say (treated as not the host)."""
    import ctypes
    from ctypes import wintypes

    pid = wintypes.ULONG(0)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    if not kernel32.GetNamedPipeServerProcessId(wintypes.HANDLE(handle), ctypes.byref(pid)):
        return None
    return int(pid.value)


def _keyed_peer_is_the_host(conn, family: str) -> bool:
    expected = (os.environ.get("AUTOMATOS_HOST_PID") or "").strip()
    if not expected:
        return True
    if family == "AF_PIPE":
        server = _pipe_server_pid(conn.fileno())       # a pipe connection's fileno() is its handle
        return server is not None and str(server) == expected
    with socket.socket(fileno=os.dup(conn.fileno())) as s:
        return _is_the_host(s)


def _give_up(event: str) -> None:
    """The keyed channel stalled before the payload went: deny now, never let the CLI time out."""
    if event in _GATED_EVENTS:
        sys.stdout.write(_deny(event, UNREACHABLE))
    else:
        _write_non_gated_empty()
    sys.stdout.flush()
    os._exit(0)


def _ask_keyed(address: str, key_hex: str, payload: dict, wait: float) -> str:
    """One payload over the keyed channel: Windows' named pipe (a Unix socket in tests).

    The host's process is checked before the handshake, so nothing, not even a
    challenge answer, goes to anything else."""
    import threading
    from multiprocessing import AuthenticationError
    from multiprocessing.connection import Client, answer_challenge, deliver_challenge

    family = "AF_PIPE" if address.startswith(_PIPE_PREFIX) else "AF_UNIX"
    key = bytes.fromhex(key_hex)
    deadline = threading.Timer(_HANDSHAKE_SECONDS, _give_up, args=(payload.get("hook_event_name") or "",))
    deadline.daemon = True
    deadline.start()
    try:
        with Client(address, family=family) as conn:
            if not _keyed_peer_is_the_host(conn, family):
                raise _NotTheHost()
            try:
                answer_challenge(conn, key)
                deliver_challenge(conn, key)
            except AuthenticationError as exc:    # it does not hold the host's key
                raise _NotTheHost() from exc
            conn.send_bytes(json.dumps(payload).encode("utf-8"))
            deadline.cancel()                     # the hold for the operator's answer has its own wait
            if not conn.poll(wait):
                raise TimeoutError("the host did not answer")
            return conn.recv_bytes().decode("utf-8", "replace").strip()
    finally:
        deadline.cancel()


def _ask_unix(sock_path: str, payload: dict, wait: float) -> str:
    """One payload over the host's Unix socket, one line back."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(_CONNECT_TIMEOUT)
        s.connect(sock_path)
        if not _is_the_host(s):           # nothing is sent to an impostor
            raise _NotTheHost()
        s.settimeout(wait)
        s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                raise EOFError("host closed hook socket before completing response")
            buf += chunk
    return buf.decode("utf-8", "replace").strip()


def _fail_closed(event: str, reason: str) -> None:
    if event in _GATED_EVENTS:
        sys.stdout.write(_deny(event, reason))
    else:
        _write_non_gated_empty()


def main(argv=None) -> int:
    payload = _payload(sys.stdin.read(), sys.argv[1:] if argv is None else argv)
    event = payload.get("hook_event_name") or ""
    sock_path = os.environ.get("AUTOMATOS_HOST_SOCK")
    if not sock_path:
        # The operator's own terminal (the Runtime Canvas, AUTOMATOS_TERMINAL) opens an
        # agent's session in the agent's home, where these hooks are installed: someone
        # is at the keyboard, so the CLI's own prompts apply. Anywhere else a missing
        # socket is a misconfigured session: deny.
        if not (event in _GATED_EVENTS and os.environ.get("AUTOMATOS_TERMINAL")):
            _fail_closed(event, NOT_CONFIGURED)
        return 0

    # The host may hold PreToolUse while the approvals inbox answers; wait as
    # long as the hook's own timeout allows (the host answers before that).
    wait = float(os.environ.get("AUTOMATOS_HOOK_WAIT_SECONDS", "560"))
    key = os.environ.get("AUTOMATOS_HOST_KEY")
    try:
        answer = _ask_keyed(sock_path, key, payload, wait) if key else _ask_unix(sock_path, payload, wait)
    except _NotTheHost:                   # nothing was sent to an impostor
        _fail_closed(event, NOT_THE_HOST)
        return 0
    except (OSError, EOFError, ValueError, socket.timeout):
        _fail_closed(event, UNREACHABLE)
        return 0
    if not answer:
        _fail_closed(event, UNREACHABLE)
        return 0
    if answer != "{}":
        sys.stdout.write(answer)
    elif _cli_id() in _EXPLICIT_EMPTY_CLIS:
        sys.stdout.write("{}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
