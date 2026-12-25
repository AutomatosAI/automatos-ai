"""The host loop against a fake backend: preflight, pairing, claim, events, result."""
from __future__ import annotations

import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import pytest

from automatos_cli_host import state
from automatos_cli_host.config import HostConfig
from automatos_cli_host.host import Host, HostRefused

from conftest import FAKE_CLAUDE


class FakeBackend:
    """The S1a contract, in-process. Records everything the host sends."""

    def __init__(self, workdir: Path, edition="local", enabled=True):
        self.workdir = workdir
        self.edition = edition
        self.enabled = enabled
        self.upload = None            # #848: the claim's ``upload`` (a cluster: no shared folder)
        self.uploads = {}
        self.calls = []
        self.claimed = False
        self.result = None
        self.events = []
        self.token = "tok-" + uuid.uuid4().hex
        backend = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # quiet
                pass

            def _json(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _body(self):
                n = int(self.headers.get("Content-Length") or 0)
                return json.loads(self.rfile.read(n) or b"{}") if n else {}

            def do_GET(self):
                backend.calls.append(("GET", self.path))
                if self.path == "/health":
                    return self._json(200, {"status": "healthy", "edition": backend.edition,
                                            "session_mode": backend.edition == "local",
                                            "cli_runtime_enabled": backend.enabled})
                return self._json(404, {"detail": "nope"})

            def do_PUT(self):
                n = int(self.headers.get("Content-Length") or 0)
                self._json(*backend.take_upload(self.path, self.headers, self.rfile.read(n) if n else b""))

            def do_POST(self):
                body = self._body()
                backend.calls.append(("POST", self.path, body, self.headers.get("X-CLI-Host-Token")))
                if self.path == "/api/v1/cli-hosts/pair":
                    if body.get("code") != "ABCD-2345":
                        return self._json(401, {"detail": "invalid or expired pairing code"})
                    return self._json(200, {"host_id": "h1", "workspace_id": "w1", "token": backend.token})
                if self.headers.get("X-CLI-Host-Token") != backend.token:
                    return self._json(401, {"detail": "invalid or missing CLI host token"})
                if self.path == "/api/v1/cli-hosts/h1/heartbeat":
                    return self._json(200, {"reattached": [], "stale": [], "server_time": "t"})
                if self.path == "/api/v1/cli-hosts/h1/claim":
                    if backend.claimed:
                        return self._json(200, {"tasks": [], "parked": [{"task_id": 43, "title": "held", "reason": "Awaiting human approval (grant #1)"}]})
                    backend.claimed = True
                    return self._json(200, {"tasks": [{
                        "task_id": 42, "attempt": 1, "session_id": str(uuid.uuid4()), "agent_name": "Dwight",
                        "title": "Say hi", "prompt": "OBJECTIVE: hello", "cwd": str(backend.workdir),
                        "model": None, "allowed_tools": [], "provider": "claude", "workspace_id": "w1",
                        **({"upload": backend.upload} if backend.upload else {}),
                    }]})
                if self.path == "/api/v1/cli-hosts/h1/tasks/42/events":
                    backend.events.extend(body.get("events") or [])
                    return self._json(200, {"status": "in_progress", "lease_renewed": True, "control": []})
                if self.path == "/api/v1/cli-hosts/h1/tasks/42/result":
                    backend.result = body
                    return self._json(200, {"applied": True, "status": "done"})
                return self._json(404, {"detail": f"unknown {self.path}"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def take_upload(self, path, headers, data):
        """#848: ``PUT …/tasks/42/files?path=…`` — record the file; ``(status, body)``."""
        self.calls.append(("PUT", path, len(data), headers.get("X-CLI-Host-Token")))
        route, _, query = path.partition("?")
        if headers.get("X-CLI-Host-Token") != self.token:
            return 401, {"detail": "invalid or missing CLI host token"}
        if route != "/api/v1/cli-hosts/h1/tasks/42/files":
            return 404, {"detail": f"unknown {route}"}
        rel = parse_qs(query)["path"][0]
        self.uploads[rel] = data
        return 200, {"path": rel, "workspace_path": f"sessions/42/{rel}", "size": len(data)}

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def _cfg(short_tmp, url, **over):
    base = dict(url=url, state_dir=short_tmp / "state", allow_dirs=[short_tmp / "ws"], pair_code="ABCD-2345",
                name="test-host", once=True, cli_binaries={"claude": str(FAKE_CLAUDE)}, use_worktrees=False,
                poll_seconds=1.0, heartbeat_seconds=1.0, event_flush_seconds=0.5, session_timeout_seconds=120)
    base.update(over)
    return HostConfig(**base)


def test_once_cycle_pairs_claims_runs_and_reports(short_tmp, fake_home, env_clean):
    workdir = short_tmp / "ws" / "repo"
    workdir.mkdir(parents=True)
    backend = FakeBackend(workdir)
    try:
        host = Host(_cfg(short_tmp, backend.url))
        host.prepare()
        assert host.run_forever() == 0
    finally:
        backend.close()

    ident = json.loads((short_tmp / "state" / "host.json").read_text())
    assert ident["host_id"] == "h1" and ident["token"] == backend.token
    assert oct((short_tmp / "state" / "host.json").stat().st_mode & 0o777) == "0o600"
    assert backend.result is not None, "no result was posted"
    assert backend.result["status"] == "success" and backend.result["attempt"] == 1
    assert "Done. Wrote hello.txt" in backend.result["result_text"]
    assert backend.result["files_touched"] == [str((workdir / "hello.txt").resolve())]
    assert backend.result["usage"]["total_tokens"] == 150
    names = [e["event"] for e in backend.events]
    assert "SessionStart" in names and "Stop" in names
    heartbeat_calls = [c for c in backend.calls if c[1].endswith("/heartbeat")]
    assert heartbeat_calls and heartbeat_calls[0][3] == backend.token
    caps = heartbeat_calls[0][2]["capabilities"]
    assert caps["clis"]["claude"]["version"].startswith("9.9.9") and caps["clis"]["claude"]["served"] is True
    assert caps["providers"] == ["claude"]   # what the backend's claim filter reads (design §8.2)
    # Pairing sent no secret: only the code and capabilities.
    pair_call = next(c for c in backend.calls if c[1].endswith("/pair"))
    assert set(pair_call[2]) == {"code", "name", "capabilities"}
    assert (short_tmp / "state" / "sessions.json").read_text().strip() == "{}"  # table cleared


def test_the_host_announces_every_folder_it_allows_and_its_terminal_opens_in_the_default_root(
        short_tmp, fake_home, env_clean):
    """Only this run's --allow folders were announced, so a folder saved by an earlier run
    was refused in Settings; and the terminal took the first folder as its default root."""
    base = short_tmp.resolve()
    earlier, now, deliverables = base / "a-earlier", base / "b-now", base / "deliverables"
    for folder in (earlier, now, deliverables):
        folder.mkdir()
    backend = FakeBackend(now)
    cfg = _cfg(short_tmp, backend.url, allow_dirs=[now], default_root=deliverables)
    state.save_allowlist(cfg.allowlist_path, [str(earlier)])
    host = Host(cfg)
    try:
        host.prepare()
        everything = {str(earlier), str(now), str(deliverables)}
        paired = next(c for c in backend.calls if c[1].endswith("/pair"))
        assert set(paired[2]["capabilities"]["allow_dirs"]) == everything
        assert set(host.capabilities()["allow_dirs"]) == everything
        assert host.terminal.default_root == host.default_root == str(deliverables)
    finally:
        host.hooks.stop()
        if host.terminal is not None:
            host.terminal.stop()
        backend.close()


def test_a_folder_under_a_symlink_is_announced_as_typed_and_as_resolved(short_tmp, fake_home, env_clean):
    """The backend compares paths as text, with the folder as its settings and the person write it: announced only
    as resolved, a folder under a symlink read as one this host does not allow."""
    base = short_tmp.resolve()
    (base / "disk" / "repo").mkdir(parents=True)
    (base / "disk" / "out").mkdir()
    (base / "dev").symlink_to(base / "disk")
    host = Host(_cfg(short_tmp, "http://127.0.0.1:9", allow_dirs=[base / "dev" / "repo"],
                     default_root=base / "dev" / "out"))
    host.allow_roots = [str(base / "disk" / "repo"), str(base / "disk" / "out")]   # as prepare() keeps them
    assert host.capabilities()["allow_dirs"] == [
        str(base / "dev" / "repo"), str(base / "dev" / "out"), str(base / "disk" / "repo"), str(base / "disk" / "out")]


def test_folders_given_by_a_relative_path_are_announced_by_their_absolute_names(
        short_tmp, fake_home, env_clean, monkeypatch):
    """A working directory is absolute, so "." or "../repo" announced as typed could never hold one. The symlinked
    name is kept, and a name that no longer leads to the folder once its ".." is taken out is not announced."""
    base = short_tmp.resolve()
    (base / "disk" / "repo").mkdir(parents=True)
    (base / "dev").symlink_to(base / "disk")
    (base / "links").mkdir()
    (base / "links" / "disk").symlink_to(base / "disk")
    monkeypatch.chdir(base / "disk")
    through_a_link = base / "links" / "disk" / ".." / "disk" / "repo"   # base/disk/repo; as text base/links/disk/repo
    elsewhere = base / "links" / "disk" / ".." / "dev" / "repo"   # base/disk/repo; as text base/links/dev/repo
    host = Host(_cfg(short_tmp, "http://127.0.0.1:9", default_root=Path("."),
                     allow_dirs=[Path("repo"), Path("../dev/repo"), through_a_link, elsewhere]))
    host.allow_roots = [str(base / "disk" / "repo"), str(base / "disk")]   # as prepare() keeps them
    assert host.capabilities()["allow_dirs"] == [
        str(base / "disk" / "repo"), str(base / "dev" / "repo"), str(base / "links" / "disk" / "repo"),
        str(base / "disk")]


def test_a_cluster_backend_gets_the_sessions_files_before_the_result(short_tmp, fake_home, env_clean, monkeypatch):
    """#848: the backend shares no folder with this host (a cluster), so the claim asks
    for uploads. What the session left in the ticket's deliverables folder is sent
    before the result, which names it by its path here; files elsewhere are not sent."""
    workdir = short_tmp / "ws" / "repo"
    workdir.mkdir(parents=True)
    monkeypatch.setenv("FAKE_CLAUDE_SESSION_NOTE", "1")      # note.md, landed in ws/sessions/42/
    backend = FakeBackend(workdir)
    backend.upload = {"enabled": True, "max_file_bytes": 1024, "max_total_bytes": 4096}
    try:
        host = Host(_cfg(short_tmp, backend.url))
        host.prepare()
        assert host.run_forever() == 0
    finally:
        backend.close()

    assert backend.uploads == {"note.md": b"# note\nwritten in the session folder\n"}
    landed = str((short_tmp / "ws" / "sessions" / "42" / "note.md").resolve())
    assert backend.result is not None and landed in [str(Path(p).resolve()) for p in backend.result["files_touched"]]
    order = [c[1].split("?")[0].rsplit("/", 1)[-1] for c in backend.calls if c[1].startswith("/api/v1/cli-hosts/h1/tasks")]
    assert order.index("files") < order.index("result"), order
    put = next(c for c in backend.calls if c[0] == "PUT")
    assert put[3] == backend.token


def test_a_backend_that_shares_the_folder_gets_no_uploads(short_tmp, fake_home, env_clean, monkeypatch):
    workdir = short_tmp / "ws" / "repo"
    workdir.mkdir(parents=True)
    monkeypatch.setenv("FAKE_CLAUDE_SESSION_NOTE", "1")
    backend = FakeBackend(workdir)                           # compose: no ``upload`` in the claim
    try:
        host = Host(_cfg(short_tmp, backend.url))
        host.prepare()
        assert host.run_forever() == 0
    finally:
        backend.close()
    assert backend.uploads == {} and not [c for c in backend.calls if c[0] == "PUT"]
    assert backend.result is not None and backend.result["status"] == "success"


def test_a_host_that_stops_mid_session_hands_the_ticket_back_saying_why(short_tmp, fake_home, env_clean, monkeypatch):
    """F015 (night 1): the host stopping (a reinstall, a restart, SIGTERM) ended
    its sessions as ``cancelled`` with no actor or reason. It now reports
    ``host_stopped`` with the reason, and the backend puts the ticket back."""
    workdir = short_tmp / "ws" / "repo"
    workdir.mkdir(parents=True)
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "slow")
    monkeypatch.setenv("FAKE_CLAUDE_SLOW_SECONDS", "60")
    backend = FakeBackend(workdir)
    try:
        host = Host(_cfg(short_tmp, backend.url, once=False))
        host.prepare()
        runner = threading.Thread(target=host.run_forever, daemon=True)
        runner.start()
        deadline = time.time() + 30
        while "SessionStart" not in [e["event"] for e in backend.events] and time.time() < deadline:
            time.sleep(0.1)
        assert "SessionStart" in [e["event"] for e in backend.events], "the session never started"
        host.stopping = "the CLI host on test-mac stopped (SIGTERM)"
        host.stop.set()
        runner.join(timeout=45)
        assert not runner.is_alive()
    finally:
        backend.close()
    assert backend.result is not None, "no result was posted on the way out"
    assert backend.result["status"] == "host_stopped"
    assert backend.result["error"] == "the CLI host on test-mac stopped (SIGTERM)"


def test_host_refuses_a_saas_backend_and_a_disabled_one(short_tmp, fake_home, env_clean):
    workdir = short_tmp / "ws" / "repo"
    workdir.mkdir(parents=True)
    saas = FakeBackend(workdir, edition="saas")
    try:
        with pytest.raises(HostRefused):
            Host(_cfg(short_tmp, saas.url)).prepare()
    finally:
        saas.close()
    off = FakeBackend(workdir, enabled=False)
    try:
        with pytest.raises(HostRefused):
            Host(_cfg(short_tmp, off.url)).prepare()
    finally:
        off.close()


def test_host_refuses_to_run_unpaired_or_without_directories(short_tmp, fake_home, env_clean):
    workdir = short_tmp / "ws" / "repo"
    workdir.mkdir(parents=True)
    backend = FakeBackend(workdir)
    try:
        with pytest.raises(HostRefused):
            Host(_cfg(short_tmp, backend.url, pair_code=None)).prepare()
        with pytest.raises(HostRefused):  # a fresh state dir: nothing registered yet
            Host(_cfg(short_tmp, backend.url, allow_dirs=[], state_dir=short_tmp / "state-empty")).prepare()
    finally:
        backend.close()
