"""The host loop: pair once, then heartbeat · claim · run · report, forever.

* Refuses to serve anything but a LOCAL edition backend with session mode on.
* Pairs with the one-time code from Settings → Session mode; the token it gets
  back is the only secret it keeps (``~/.automatos/cli-host/host.json``, 0600).
* Each claimed ticket runs in its own thread as a supervised interactive
  session (``session.py``); hook events are shipped in batches, and the
  backend's answer carries control (``cancel``).
* On start, any process left in the table by a previous host run is killed:
  the pseudo-terminal that kept it alive died with that host, and the backend
  requeues the ticket when its lease lapses. Nothing is re-attached blind.
"""
from __future__ import annotations

import logging
import queue
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import dev_box
from . import state
from . import usage_limit
from . import __version__
from .allowlist import NotAllowed, choose_default_root, session_deliverables_dir
from .api import BackendClient, BackendError
from .config import HostConfig, parse_args
from .hook_server import hook_server_for
from .policy import protection_summary
from .refused_results import RefusedResults
from .lifecycle import install_signal_handlers, watch_restart_requests
from .procs import pid_alive
from .capabilities import host_capabilities
from .session import Session
from .session_files import sweep_stale_credentials
from .terminal_server import MAX_TERMINALS, TerminalServer
from .uploads import upload_deliverables

log = logging.getLogger("automatos.cli_host")


RESTART_EXIT_CODE = 75  # EX_TEMPFAIL: "bring me back" — the service manager restarts non-zero exits
CAPABILITIES_TTL_SECONDS = 60.0  # re-detect the CLIs (installed? logged in?) this often


def source_fingerprint() -> str:
    """A cheap identity of the host's own code on disk (path, size, mtime of
    every module). When it changes under a running host — a branch switch, a
    pull, a rebuild — the host drains and exits so it comes back on the new
    code. No hashing of file contents: this runs every heartbeat."""
    import hashlib
    root = Path(__file__).resolve().parent
    h = hashlib.sha1()
    # rglob: the adapters live in a subpackage — a changed adapter must restart
    # the host exactly like a changed session.py does.
    for f in sorted(root.rglob("*.py")):
        st = f.stat()
        h.update(f"{f.relative_to(root)}:{st.st_size}:{int(st.st_mtime)}\n".encode())
    return h.hexdigest()[:16]


class HostRefused(RuntimeError):
    """The host will not run against this backend / configuration."""


def check_backend(api: BackendClient) -> Dict[str, Any]:
    """The backend must have session mode, and it must be enabled.

    A newer backend says whether it has session mode (``/health`` ``session_mode``). An older one
    reports only its ``edition``; session mode was the local edition's alone, so the edition still
    decides for it."""
    health = api.health()
    edition = health.get("edition")
    session_mode = health.get("session_mode")
    if session_mode is None:
        if edition is None:
            raise HostRefused("the backend does not report its edition — update Automatos to a build with PRD-234 S1b")
        session_mode = edition == "local"
    if not session_mode:
        raise HostRefused(f"refusing to serve a '{edition}' edition backend: session mode is local-only (PRD-234 §Terms)")
    if not health.get("cli_runtime_enabled"):
        raise HostRefused("session mode is off on this backend — set CLI_RUNTIME_ENABLED=true in .env and restart the stack")
    return health



class Host:
    def __init__(self, cfg: HostConfig):
        self.cfg = cfg
        self.api = BackendClient(cfg.url)
        self.identity: Optional[Dict[str, Any]] = None
        self.hooks = hook_server_for(cfg.socket_path)
        self.sessions: Dict[str, Session] = {}
        self.threads: Dict[str, threading.Thread] = {}
        self.pending_results: Dict[str, Dict[str, Any]] = {}
        self.refused_results = RefusedResults(cfg.refused_results_dir)
        self.final_events: Dict[str, List[Dict[str, Any]]] = {}   # a finished session's last events, sent before its result
        self.allow_roots: List[str] = []
        self.default_root: Optional[str] = None
        self.stop = threading.Event()
        self._last_heartbeat = 0.0
        self._backend_up = True              # the last heartbeat was taken
        self._last_flush = 0.0
        self._claimed_once = False
        self._capabilities: Optional[Dict[str, Any]] = None
        self._capabilities_at = 0.0
        self._announced_parked: set = set()
        # PRD-235 W3: drift → drain → restart
        self._source_fingerprint = source_fingerprint()
        self._backend_contract: Optional[str] = None
        self.draining: Optional[str] = None  # the reason, once a restart is requested
        self.stopping: Optional[str] = None  # F015: why the host is stopping, told to every session it ends
        self.exit_code = 0
        # PRD-239 S7: the Canvas terminal (the operator's own shell on the loopback)
        self.terminal: Optional[TerminalServer] = None
        # PRD-239 S7 v2: TerminalOpened/TerminalClosed per ticket, shipped with the
        # session events (same endpoint, same batches).
        self.terminal_events: "queue.Queue[tuple]" = queue.Queue()
        # F083: CLIs out of their plan's usage window — cli → (until epoch, the
        # honest line, until ISO). No claims for them until then.
        self.limited: Dict[str, tuple] = {}

    # ── setup ───────────────────────────────────────────────────────────────
    def prepare(self) -> None:
        self.cfg.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        check_backend(self.api)
        saved = state.load_allowlist(self.cfg.allowlist_path)
        for d in self.cfg.allow_dirs:
            resolved = str(Path(d).expanduser().resolve())
            if resolved not in saved:
                saved.append(resolved)
        # The default root (--default-root, the deliverables root) is allowed too
        # and is where a ticket with no folder runs; else the first registered one.
        try:
            saved, self.default_root = choose_default_root(
                saved, str(self.cfg.default_root) if self.cfg.default_root else None,
            )
        except NotAllowed as exc:
            raise HostRefused(str(exc)) from None
        state.save_allowlist(self.cfg.allowlist_path, saved)
        self.allow_roots = saved

        # PRD-239 S7: start the terminal before the first capabilities announce so
        # the backend learns the port at pairing / on the first heartbeat.
        if self.cfg.terminal_enabled:
            self.terminal = TerminalServer(
                self.allow_roots, self.default_root, port=self.cfg.terminal_port,
                workspace_id=lambda: str((self.identity or {}).get("workspace_id") or ""),
                # PRD-239 S7 v2: the Runtime Canvas launches the agent's own CLI
                # session in the PTY; its open/close reach the ticket as events.
                cli_binaries=self.cfg.cli_binaries, sessions_dir=self.cfg.sessions_dir,
                on_event=self._terminal_event,
            )
            log.info("terminal server on 127.0.0.1:%s (the Canvas terminal)", self.terminal.start())

        self.identity = state.load_host_identity(self.cfg.token_path)
        if self.identity and self.identity.get("url") not in (None, self.cfg.url):
            log.warning("host was paired with %s, now talking to %s", self.identity.get("url"), self.cfg.url)
        if self.identity is None:
            if not self.cfg.pair_code:
                raise HostRefused("this host is not paired — get a code from Settings → Session mode and run: make cli-host PAIR=<code>")
            paired = self.api.pair(self.cfg.pair_code, self.cfg.name, self.capabilities())
            state.save_host_identity(
                self.cfg.token_path, host_id=paired["host_id"], token=paired["token"],
                workspace_id=paired.get("workspace_id", ""), url=self.cfg.url,
            )
            self.identity = state.load_host_identity(self.cfg.token_path)
            log.info("paired as host %s", paired["host_id"])
        self.api.token = self.identity["token"]
        self._reap_previous_run()
        self.hooks.start()

    def capabilities(self) -> Dict[str, Any]:
        """What the host announces. Re-detected every CAPABILITIES_TTL_SECONDS: a
        CLI the operator installs or logs into (``codex login``) while the host
        runs becomes ``served`` on the next heartbeat, no restart (design §8.2)."""
        paused = self._active_limits()   # first: a window that reopened invalidates the cache
        now = time.time()
        if self._capabilities is None or now - self._capabilities_at > CAPABILITIES_TTL_SECONDS:
            caps = host_capabilities(self.cfg)
            # PRD-239 S7: where the Canvas terminal listens (loopback only).
            caps["terminal_port"] = self.terminal.port if self.terminal is not None else None
            caps["max_terminals"] = MAX_TERMINALS if self.terminal is not None else 0
            if self.allow_roots:
                caps["allow_dirs"] = self._announced_dirs(caps["allow_dirs"])
            self._capabilities = caps
            self._capabilities_at = now
        if not paused:
            return self._capabilities
        # F083: a CLI out of its usage window is not served until it reopens — the
        # backend's claim filter reads ``providers`` — and says so, honestly.
        caps = self._capabilities
        clis = {cli: dict(info) for cli, info in caps.get("clis", {}).items()}
        for cli, (_, reason, _) in paused.items():
            clis[cli] = {**clis.get(cli, {}), "served": False, "reason": reason}
        return {**caps, "clis": clis,
                "providers": [p for p in caps.get("providers", []) if p not in paused],
                "paused": {cli: reason for cli, (_, reason, _) in paused.items()}}

    def _announced_dirs(self, given: List[str]) -> List[str]:
        """What ``prepare`` enforces (folders saved by earlier runs and the default root too), and beside it this
        run's folders by the absolute names they were ``given``: the backend compares absolute paths as text, and a
        person writes a folder under a symlink by the name it has there. A name that does not lead to an enforced
        folder (a ``..`` after a symlink, taken out of the text) is left out."""
        root = [str(self.cfg.default_root)] if self.cfg.default_root else []
        named = [os.path.abspath(folder) for folder in (*given, *root)]
        led_to = [name for name in named if os.path.realpath(name) in self.allow_roots]
        return list(dict.fromkeys([*led_to, *self.allow_roots]))

    # ── F083: usage limits ───────────────────────────────────────────────────
    def _pause_cli(self, cli: str, until_iso: Optional[str], reason: str, stated: bool = True) -> None:
        """Stop claiming this CLI's tickets until its window reopens, and tell the
        backend on the very next tick (a fresh heartbeat carries the capabilities
        its claim filter reads). ``stated``: the CLI said when it resets. A stated
        reset always replaces the pause held, so a wrong long pause is corrected by
        the next screen. Only the short re-check (no stated time) leaves a later
        held pause standing: the other slot's session ending on the same limit
        must not cut a days-long pause to 15 minutes."""
        try:
            from datetime import datetime

            until = (datetime.fromisoformat(until_iso).timestamp() if until_iso
                     else time.time() + usage_limit.RECHECK_SECONDS)
        except ValueError:
            until = time.time() + usage_limit.RECHECK_SECONDS
        held = self.limited.get(cli)
        if not stated and held is not None and held[0] >= until:
            log.info("%s usage limit seen again — the pause stands: %s", cli, held[1])
            return
        self.limited[cli] = (until, reason, until_iso)
        self._capabilities = None
        self._last_heartbeat = 0.0
        log.warning("%s — no new %s tickets until then", reason, cli)

    def _active_limits(self) -> Dict[str, tuple]:
        now = time.time()
        for cli, (until, _, _) in list(self.limited.items()):
            if until <= now:
                self.limited.pop(cli, None)
                self._capabilities = None
                self._last_heartbeat = 0.0
                log.info("%s usage window reopened — claiming its tickets again", cli)
        return dict(self.limited)

    def _release_limited(self, ticket: Dict[str, Any], limit: tuple) -> None:
        """A ticket claimed for a CLI that is paused (claimed before the backend
        heard) goes straight back — nothing spawned, no attempt spent."""
        task_id = str(ticket.get("task_id"))
        _, reason, until_iso = limit
        self.pending_results[task_id] = {
            "attempt": ticket.get("attempt"), "status": "usage_limit", "error": reason, "resets_at": until_iso,
            "result_text": "", "usage": {}, "files_touched": [], "permission_denials": [],
            "exit_reason": "usage_limit",
        }
        log.info("task %s released — %s", task_id, reason)

    def _reap_previous_run(self) -> None:
        table = state.load_process_table(self.cfg.process_table_path)
        if sys.platform == "win32":   # each session's job object ended with the host that started it (conpty.py)
            table = {}
        for task_id, entry in table.items():
            pid = entry.get("pid")
            if isinstance(pid, int) and pid_alive(pid):
                log.warning("killing orphan session process %s for task %s from a previous host run", pid, task_id)
                try:
                    os.killpg(entry.get("pgid") or pid, signal.SIGTERM)
                except OSError:
                    pass
        state.save_process_table(self.cfg.process_table_path, {})
        state_dir = getattr(self.cfg, "state_dir", None) or self.cfg.process_table_path.parent
        sweep_stale_credentials(state_dir)

    # ── loop ────────────────────────────────────────────────────────────────
    def run_forever(self) -> int:
        host_id = self.identity["host_id"]
        log.info("CLI host %s (v%s) serving %s — directories: %s", host_id, __version__, self.cfg.url, ", ".join(self.allow_roots))
        log.info("%s", protection_summary())       # F042: a host with no checkout says so
        if self.cfg.dev_box:
            dev_box.log_summary(self.cfg)                  # dev-box mode: is the GitHub token there?
        state.write_pid(self.cfg.pid_path)
        try:
            while not self.stop.is_set():
                now = time.time()
                try:
                    if self.draining and not self.sessions and not self.pending_results:
                        log.info("drained — exiting for restart (%s)", self.draining)
                        self.exit_code = RESTART_EXIT_CODE
                        break
                    if self.hooks.ensure_listening():
                        log.warning("hook socket %s had vanished — re-bound it (a previous host's shutdown?)", self.cfg.socket_path)
                    if now - self._last_heartbeat >= self.cfg.heartbeat_seconds:
                        self._heartbeat(host_id)
                        self._last_heartbeat = now
                    self._claim_and_start(host_id)
                    if now - self._last_flush >= self.cfg.event_flush_seconds:
                        self._flush_events(host_id)
                        self._last_flush = now
                    self._reap_finished(host_id)
                    self._retry_results(host_id)
                except Exception:  # noqa: BLE001 — the loop outlives any single tick's failure
                    # A backend restart or a bug in one tick must never take the
                    # host down with running sessions attached; log, keep serving.
                    log.exception("host tick failed — continuing")
                if self.cfg.once and self._claimed_once and not self.sessions and not self.pending_results:
                    return 0
                time.sleep(self.cfg.poll_seconds if not self.sessions else min(1.0, self.cfg.poll_seconds))
        finally:
            # F015: night 1 recorded these as `cancelled` by nobody for no reason.
            # The host stopping is not the operator's cancel — each ticket goes back
            # to the queue saying which host stopped and why.
            why = self.stopping or f"the CLI host on {socket.gethostname()} stopped"
            for s in self.sessions.values():
                s.request_cancel(host_reason=why)
            for t in self.threads.values():
                t.join(timeout=15)
            self._flush_events(host_id)
            self._reap_finished(host_id)
            self.hooks.stop()
            if self.terminal is not None:
                self.terminal.stop()
            state.clear_pid(self.cfg.pid_path)
        return self.exit_code

    def request_restart(self, reason: str) -> None:
        """Stop claiming, let running sessions finish, then exit for the service
        manager to bring the host back — on new code, or a new backend contract."""
        if self.draining:
            return
        self.draining = reason
        log.warning("restart requested (%s) — no new claims; %d session(s) still running",
                    reason, len(self.sessions))

    def _check_drift(self, out: Dict[str, Any]) -> None:
        contract = out.get("host_contract")
        if contract:
            if self._backend_contract is None:
                self._backend_contract = contract
            elif contract != self._backend_contract:
                self.request_restart("the backend's host contract changed (app rebuilt)")
        expected = out.get("expected_host_version")
        if expected and expected != __version__:
            log.warning("backend expects host v%s, this is v%s — update the checkout (git pull) and restart",
                        expected, __version__)
        if source_fingerprint() != self._source_fingerprint:
            self.request_restart("the host's own code changed on disk")

    def _heartbeat(self, host_id: str) -> None:
        running = [{"task_id": int(tid), "session_id": s.session_id, "attempt": s.attempt}
                   for tid, s in self.sessions.items()]
        try:
            out = self.api.heartbeat(host_id, self.capabilities(), running)
        except BackendError as exc:
            self._backend_up = False
            log.warning("heartbeat failed: %s", exc)
            return
        self._backend_up = True
        self._check_drift(out)
        # PRD-239 S7: terminal grants the operator asked for since the last beat.
        if self.terminal is not None:
            admitted = self.terminal.admit(out.get("terminal_grants") or [])
            if admitted:
                log.info("terminal: %d grant(s) admitted", admitted)
        for stale in out.get("stale") or []:
            s = self.sessions.get(str(stale))
            if s is not None:
                log.info("task %s is no longer ours — stopping its session", stale)
                s.request_cancel()

    def _free_slots(self) -> int:
        if self.cfg.max_sessions <= 0:
            return self.cfg.claim_batch
        return max(0, self.cfg.max_sessions - len(self.sessions))

    def _claim_and_start(self, host_id: str) -> None:
        if self.draining:
            return
        free = self._free_slots()
        if free <= 0 or (self.cfg.once and self._claimed_once):
            return
        try:
            claimed = self.api.claim(host_id, min(free, self.cfg.claim_batch))
        except BackendError as exc:
            log.warning("claim failed: %s", exc)
            return
        self._claimed_once = True
        for held in claimed["parked"]:
            key = str(held.get("task_id"))
            if key not in self._announced_parked:
                self._announced_parked.add(key)
                log.info("task %s (%s) is waiting for the operator: %s — approve it in the Command Center and it comes back",
                         key, held.get("title"), held.get("reason"))
        paused = self._active_limits()
        for ticket in claimed["tasks"]:
            limit = paused.get(str(ticket.get("provider") or ""))
            if limit is not None:
                self._release_limited(ticket, limit)
                continue
            self._start(ticket)

    def _start(self, ticket: Dict[str, Any]) -> None:
        task_id = str(ticket.get("task_id"))
        session = Session(ticket, self.cfg, self.allow_roots, self.cfg.socket_path, default_root=self.default_root,
                          workspace_id=str((self.identity or {}).get("workspace_id") or ""))
        session.hook_env = self.hooks.session_env()
        self.sessions[task_id] = session
        self.hooks.register(task_id, session.handle_hook)

        def _runner() -> None:
            outcome = session.run()
            if outcome.status == "usage_limit":
                self._pause_cli(session.cli, outcome.resets_at, outcome.error or f"paused: {session.cli} usage limit",
                                stated=outcome.reset_stated)
            self._upload(ticket, outcome)   # #848: before the result, which names the files by their paths
            self.pending_results[task_id] = self.refused_results.sendable(
                task_id, outcome.as_result_payload(session.attempt))

        t = threading.Thread(target=_runner, name=f"session-{task_id}", daemon=True)
        self.threads[task_id] = t
        t.start()
        self._record_process(task_id, session)
        log.info("task %s claimed (agent %s, provider %s)", task_id, ticket.get("agent_name"), ticket.get("provider"))

    def _upload(self, ticket: Dict[str, Any], outcome: Any) -> List[str]:
        """#848: a backend that shares no folder with this host (a cluster) gets the
        session's deliverables before its result; a paused or stopped run sends none."""
        if outcome.status in ("usage_limit", "host_stopped"):
            return []
        folder = session_deliverables_dir(self.default_root, str(ticket.get("task_id")))
        return upload_deliverables(self.api, self.identity["host_id"], ticket, folder, outcome.files_touched)

    def _record_process(self, task_id: str, session: Session) -> None:
        # The pid is known only after spawn; record a placeholder now and the pid on flush.
        table = state.load_process_table(self.cfg.process_table_path)
        table[task_id] = {"pid": session.proc.pid if session.proc else None, "pgid": session.pgid,
                          "session_id": session.session_id, "attempt": session.attempt,
                          "started_at": session.started_at}
        state.save_process_table(self.cfg.process_table_path, table)

    def _terminal_event(self, task_id: str, event: str, payload: Dict[str, Any]) -> None:
        self.terminal_events.put((str(task_id), {"hook_event_name": event, **payload}))

    def _flush_terminal_events(self, host_id: str) -> None:
        batches: Dict[str, List[Dict[str, Any]]] = {}
        while not self.terminal_events.empty():
            task_id, ev = self.terminal_events.get_nowait()
            batches.setdefault(task_id, []).append(ev)
        for task_id, batch in batches.items():
            try:
                self.api.events(host_id, int(task_id), batch)
            except (BackendError, ValueError) as exc:
                log.warning("terminal events for ticket %s failed (%s) — dropped", task_id, exc)

    def _flush_events(self, host_id: str) -> None:
        self._flush_terminal_events(host_id)
        for task_id, session in list(self.sessions.items()):
            batch: List[Dict[str, Any]] = []
            while not session.events.empty() and len(batch) < 200:
                batch.append(session.events.get_nowait())
            if session.proc is not None:
                table = state.load_process_table(self.cfg.process_table_path)
                if table.get(task_id, {}).get("pid") != session.proc.pid:
                    table[task_id] = {**table.get(task_id, {}), "pid": session.proc.pid, "pgid": session.pgid}
                    state.save_process_table(self.cfg.process_table_path, table)
            try:
                out = self.api.events(host_id, int(task_id), batch)
            except BackendError as exc:
                log.warning("events for task %s failed (%s) — will retry", task_id, exc)
                for ev in batch:
                    session.events.put(ev)
                continue
            if "cancel" in (out.get("control") or []):
                session.request_cancel()
            # PRD-235 W2 S3: answers to the session's permission questions.
            for d in out.get("decisions") or []:
                if isinstance(d, dict) and d.get("request_id") is not None:
                    session.resolve_ask(str(d["request_id"]), bool(d.get("approved")))

    def _reap_finished(self, host_id: str) -> None:
        for task_id, thread in list(self.threads.items()):
            if thread.is_alive():
                continue
            self.threads.pop(task_id, None)
            session = self.sessions.pop(task_id, None)
            self.hooks.unregister(task_id)
            if session is not None:
                self._flush_session_events(host_id, task_id, session)
            table = state.load_process_table(self.cfg.process_table_path)
            table.pop(task_id, None)
            state.save_process_table(self.cfg.process_table_path, table)
        self._retry_results(host_id)

    def _flush_session_events(self, host_id: str, task_id: str, session: Session) -> None:
        """A finished session's last events are kept until the backend takes them."""
        batch: List[Dict[str, Any]] = []
        while not session.events.empty():
            batch.append(session.events.get_nowait())
        if batch:
            self.final_events[task_id] = [*self.final_events.get(task_id, []), *batch]
        self._send_final_events(host_id, task_id)

    def _send_final_events(self, host_id: str, task_id: str) -> bool:
        """PRD-253 Wave P: a session's result never overtakes its last events. The
        Plan card rides on them (a ``PlanReady`` event the backend files before the
        result parks the ticket on it) and so do the turn's last tool calls; a
        backend restarting just then dropped them, and the result still landed.
        False while the backend has not taken them — the result waits, and both
        retry. A batch the backend refuses outright (4xx) is dropped."""
        batch = self.final_events.get(task_id)
        if not batch:
            return True
        try:
            self.api.events(host_id, int(task_id), batch)
        except BackendError as exc:
            if exc.status == 0 or exc.status >= 500:
                log.warning("final events for task %s not accepted yet (%s) — retrying", task_id, exc)
                return False
            log.error("final events for task %s refused (%s) — dropping", task_id, exc)
        self.final_events.pop(task_id, None)
        return True

    def _retry_results(self, host_id: str) -> None:
        for task_id, payload in list(self.pending_results.items()):
            if self.refused_results.is_waiting(task_id) and not self.stop.is_set():
                continue       # a stopping host tries once more: it has no later
            if not self._send_final_events(host_id, task_id):
                continue
            try:
                out = self.api.result(host_id, int(task_id), payload)
            except BackendError as exc:
                self._result_not_taken(task_id, payload, exc)
                continue
            self._drop_result(task_id)
            log.info("task %s → %s (applied=%s)", task_id, out.get("status"), out.get("applied"))

    def _result_not_taken(self, task_id: str, payload: Dict[str, Any], exc: BackendError) -> None:
        """Keep the result for the next try, send a short error in its place, or drop it."""
        following = None if exc.status in (401, 403, 404) else self.refused_results.next_payload(
            task_id, payload, exc.status, backend_up=self._backend_up, leaving=bool(self.draining or self.cfg.once))
        if following is None:
            log.error("result for task %s rejected (%s) — dropping", task_id, exc)
            self._drop_result(task_id)
        elif following is payload:
            log.warning("result for task %s not accepted yet (%s) — retrying", task_id, exc)
        else:
            log.error("result for task %s refused (%s) — the ticket gets an error instead: %s", task_id, exc, following["error"])
            self.pending_results[task_id] = following

    def _drop_result(self, task_id: str) -> None:
        self.pending_results.pop(task_id, None)
        self.refused_results.forget(task_id)


def _service_command(cfg: HostConfig) -> int:
    """``--install`` / ``--uninstall`` / ``--service-status`` / ``--restart-service`` / ``--nudge``."""
    from . import service
    action = cfg.service_action
    try:
        if action == "install":
            if not cfg.allow_dirs:
                log.error("give the service its directories: --allow <dir> (make cli-host-install registers ./workspaces)")
                return 2
            path = service.install(cfg)
            print(f"installed {path}\nthe host now starts at login and restarts itself; log: {cfg.state_dir / 'host.log'}")
            return 0
        if action == "uninstall":
            sys.stdout.write(("removed" if service.uninstall(cfg) else "no service was installed") + "\n")
            return 0
        if action == "status":
            st = service.status(cfg)
            print(f"{st['manager']}: installed={st['installed']} running={st['running']} pid={st['pid']} unit={st['unit']}")
            return 0 if st["running"] else 1
        if action == "restart":
            ok = service.restart(cfg)
            print("restarting" if ok else "no running service to restart")
            return 0 if ok else 1
        if action == "nudge":
            ok = service.nudge(cfg)
            print("host asked to drain and restart" if ok else "no running host (no pid file)")
            return 0 if ok else 1
    except RuntimeError as exc:
        log.error("%s", exc)
        return 2
    return 2


def main(argv: Optional[List[str]] = None) -> int:
    cfg = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if cfg.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if cfg.service_action:
        return _service_command(cfg)
    host = Host(cfg)
    try:
        host.prepare()
    except HostRefused as exc:
        log.error("%s", exc)
        return 2
    except BackendError as exc:
        log.error("backend error: %s", exc)
        return 3

    install_signal_handlers(host)
    watch_restart_requests(host, cfg.state_dir)
    return host.run_forever()


if __name__ == "__main__":
    sys.exit(main())
