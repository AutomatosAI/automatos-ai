"""PRD-285 §5.12 (US-401): the total time limit on a call to a workspace's own model server covers the whole
exchange.

Every socket operation of a limited call (connecting, the TLS handshake, each write, each read) gets the
smaller of its own timeout and the time left, and with no time left it raises ``AnswerTookTooLong``
without touching the socket (``call_limits.DeadlineStream``, ``DeadlineBackend``). A stream ``start_tls``
returns stays wrapped. The deadline belongs to the exchange: it is current only while that exchange's own
I/O runs, on whichever thread runs it, and never after.

A limited client still pins the address it checked, sends the hostname as ``Host`` and as SNI; a client
with no limits (Azure's) keeps httpx's own connection pool.

No network: the network below httpcore is a fake that records what it is asked, and the clock is the
test's.
"""
from __future__ import annotations

import inspect
import threading
from types import SimpleNamespace
from typing import List, Optional

import httpcore
import httpx
import pytest

from config import config
from core.security import call_limits, pinned_http
from core.security.call_limits import (
    AnswerTookTooLong, CallLimits, Deadline, DeadlineBackend, DeadlineStream, bounded, exchange,
)
from tests.helpers_outbound_dns import PUBLIC_IP, fake_dns
from tests.helpers_own_server_calls import Chunks, Clock

NAME = "models.example.com"
ADDRESS = f"https://{NAME}/v1"
HEAD = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n"
BODY = b"ok"
OWN_TIMEOUT = 15.0
MAX_SECONDS = 5.0


class FakeStream(httpcore.NetworkStream):
    """The socket below httpcore: answers ``answers`` one read at a time (then the end), moves ``clock`` on
    by ``cost`` for each operation, and records each operation with the timeout it was given."""

    def __init__(self, log: list, clock: Clock, answers: Optional[List[bytes]] = None, cost: float = 0.0,
                 fails: Optional[Exception] = None) -> None:
        self.log = log
        self._clock = clock
        self._answers = list(answers or [])
        self._cost = cost
        self._fails = fails

    def _did(self, *entry) -> None:
        self.log.append(entry)
        self._clock.now += self._cost
        if self._fails is not None:
            raise self._fails

    def read(self, max_bytes: int, timeout: Optional[float] = None) -> bytes:
        self._did("read", timeout)
        return self._answers.pop(0) if self._answers else b""

    def write(self, buffer: bytes, timeout: Optional[float] = None) -> None:
        self._did("write", bytes(buffer), timeout)

    def close(self) -> None:
        self.log.append(("close",))

    def start_tls(self, ssl_context, server_hostname: Optional[str] = None,
                  timeout: Optional[float] = None) -> httpcore.NetworkStream:
        self._did("start_tls", server_hostname, timeout)
        return FakeStream(self.log, self._clock, self._answers, self._cost)

    def get_extra_info(self, info: str):
        return None


class FakeBackend(httpcore.NetworkBackend):
    """Opens a :class:`FakeStream` and records where it was asked to connect, with the timeout."""

    def __init__(self, clock: Clock, answers: Optional[List[bytes]] = None, cost: float = 0.0) -> None:
        self.log: list = []
        self._clock = clock
        self._answers = answers
        self._cost = cost

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        self.log.append(("connect_tcp", host, port, timeout))
        self._clock.now += self._cost
        return FakeStream(self.log, self._clock, self._answers, self._cost)

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise AssertionError("no unix socket here")

    def sleep(self, seconds: float) -> None:
        raise AssertionError("no wait here")


@pytest.fixture
def clock() -> Clock:
    return Clock()


def _deadline(clock: Clock, seconds: float = MAX_SECONDS) -> Deadline:
    return Deadline(at=clock() + seconds, clock=clock)


# ── the wrapped stream: timeouts shrink, and stop when no time is left ──────


def test_outside_an_exchange_a_timeout_is_left_as_it_was(clock):
    log: list = []
    DeadlineStream(FakeStream(log, clock)).read(10, OWN_TIMEOUT)
    assert log == [("read", OWN_TIMEOUT)] and bounded(OWN_TIMEOUT) == OWN_TIMEOUT


def test_each_read_gets_the_smaller_of_its_own_timeout_and_the_time_left(clock):
    log: list = []
    stream = DeadlineStream(FakeStream(log, clock, cost=1.0))
    with exchange(_deadline(clock)):
        stream.read(10, OWN_TIMEOUT)   # 5 left
        stream.read(10, OWN_TIMEOUT)   # 4 left
        stream.read(10, 1.0)           # 3 left: its own is smaller
        stream.read(10, None)          # 2 left, none of its own: the time left
    assert [timeout for _op, timeout in log] == [5.0, 4.0, 1.0, 2.0]


def test_with_no_time_left_an_operation_says_so_and_never_touches_the_socket(clock):
    log: list = []
    stream = DeadlineStream(FakeStream(log, clock))
    clock.now = MAX_SECONDS
    with exchange(Deadline(at=MAX_SECONDS, clock=clock)):
        for operation in (lambda: stream.read(10, OWN_TIMEOUT), lambda: stream.write(b"x", OWN_TIMEOUT),
                          lambda: stream.start_tls(None, NAME, OWN_TIMEOUT)):
            with pytest.raises(AnswerTookTooLong):
                operation()
    assert log == []


def test_a_timeout_the_deadline_shortened_is_the_deadlines_and_its_own_stays_its_own(clock):
    shortened = DeadlineStream(FakeStream([], clock, fails=httpcore.ReadTimeout("timed out")))
    with exchange(_deadline(clock)), pytest.raises(AnswerTookTooLong):
        shortened.read(10, OWN_TIMEOUT)
    with exchange(_deadline(clock)), pytest.raises(httpcore.ReadTimeout):
        shortened.read(10, 1.0)


def test_a_write_goes_in_pieces_each_with_the_time_left(clock):
    log: list = []
    stream = DeadlineStream(FakeStream(log, clock, cost=2.0))
    buffer = b"x" * (3 * call_limits.WRITE_PIECE_BYTES + 1)
    with exchange(_deadline(clock)), pytest.raises(AnswerTookTooLong):
        stream.write(buffer, OWN_TIMEOUT)
    # A piece with 5 seconds left, one with 3, one with 1: then no time is left, and the last byte is not sent.
    piece = call_limits.WRITE_PIECE_BYTES
    assert [(len(sent), timeout) for _op, sent, timeout in log] == [(piece, 5.0), (piece, 3.0), (piece, 1.0)]


def test_a_write_within_the_time_is_sent_whole(clock):
    log: list = []
    buffer = b"y" * (call_limits.WRITE_PIECE_BYTES + 7)
    with exchange(_deadline(clock)):
        DeadlineStream(FakeStream(log, clock)).write(buffer, OWN_TIMEOUT)
    assert b"".join(piece for _op, piece, _timeout in log) == buffer


def test_the_stream_start_tls_returns_stays_wrapped_and_bounded(clock):
    log: list = []
    with exchange(_deadline(clock)):
        upgraded = DeadlineStream(FakeStream(log, clock, cost=1.0)).start_tls(None, NAME, OWN_TIMEOUT)
        upgraded.read(10, OWN_TIMEOUT)
    assert isinstance(upgraded, DeadlineStream)
    assert log == [("start_tls", NAME, 5.0), ("read", 4.0)]


def test_connecting_is_bounded_and_its_stream_wrapped(clock):
    backend = FakeBackend(clock)
    with exchange(_deadline(clock)):
        stream = DeadlineBackend(backend).connect_tcp(PUBLIC_IP, 443, timeout=OWN_TIMEOUT)
    assert isinstance(stream, DeadlineStream) and backend.log == [("connect_tcp", PUBLIC_IP, 443, 5.0)]
    clock.now = MAX_SECONDS
    with exchange(Deadline(at=MAX_SECONDS, clock=clock)), pytest.raises(AnswerTookTooLong):
        DeadlineBackend(backend).connect_tcp(PUBLIC_IP, 443, timeout=OWN_TIMEOUT)
    assert len(backend.log) == 1


# ── through a limited client: pinned, Host and SNI as before, all under the deadline ─


@pytest.fixture
def guarded(monkeypatch):
    monkeypatch.setattr(config, "WEB_ACCESS_DENY", (), raising=False)
    fake_dns(monkeypatch, {NAME: PUBLIC_IP})


def _limited_client(monkeypatch, clock: Clock, backend: FakeBackend) -> httpx.Client:
    """A limited pinned client whose pool's deadline backend opens ``backend``'s fake sockets."""
    monkeypatch.setattr(pinned_http, "DeadlineBackend", lambda: DeadlineBackend(backend))
    limits = CallLimits(max_seconds=MAX_SECONDS, max_bytes=1024, in_flight=2, clock=clock)
    return pinned_http.pinned_client(OWN_TIMEOUT, limits=limits)


def _written(log: list) -> bytes:
    return b"".join(entry[1] for entry in log if entry[0] == "write").lower()


def test_a_limited_client_pins_the_address_and_keeps_the_host_and_sni(monkeypatch, guarded, clock):
    backend = FakeBackend(clock, answers=[HEAD, BODY], cost=0.5)
    client = _limited_client(monkeypatch, clock, backend)

    assert client.get(f"{ADDRESS}/models").content == BODY

    assert backend.log[0] == ("connect_tcp", PUBLIC_IP, 443, 5.0)   # the checked address, bounded
    assert backend.log[1] == ("start_tls", NAME, 4.5)               # SNI: the name, bounded
    assert f"host: {NAME}".encode() in _written(backend.log)
    # The answer's head with 3.5 seconds left, its body (read where the answer is read) with 3.
    assert [entry[1] for entry in backend.log if entry[0] == "read"] == [3.5, 3.0]
    assert bounded(None) is None   # the deadline ended with the exchange


def test_a_limited_exchange_past_its_time_is_stopped_before_it_reads(monkeypatch, guarded, clock):
    backend = FakeBackend(clock, answers=[HEAD, BODY], cost=2.0)   # connect, TLS and the request: 6 s
    client = _limited_client(monkeypatch, clock, backend)

    with pytest.raises(AnswerTookTooLong):
        client.get(f"{ADDRESS}/models")

    assert [entry[0] for entry in backend.log if entry[0] != "close"] == ["connect_tcp", "start_tls", "write"]
    assert pinned_http.IN_FLIGHT.taken(pinned_http.slot_key(client._transport.limits, httpx.URL(ADDRESS))) == 0


def test_a_limited_stream_read_on_another_thread_reads_under_its_exchanges_deadline(monkeypatch, guarded, clock):
    answer = Chunks([b"a", b"b"])
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda _transport, _request: httpx.Response(
        200, stream=answer))
    client = pinned_http.pinned_client(OWN_TIMEOUT, limits=CallLimits(
        max_seconds=MAX_SECONDS, max_bytes=1024, in_flight=2, clock=clock))
    response = client.send(client.build_request("GET", f"{ADDRESS}/models"), stream=True)
    assert bounded(None) is None   # not current in the caller once the headers are in

    read = SimpleNamespace(body=b"")
    producer = threading.Thread(target=lambda: setattr(read, "body", response.read()))   # no context copied
    producer.start()
    producer.join()

    assert read.body == b"ab" and answer.time_left == [MAX_SECONDS, MAX_SECONDS]


# ── the one place httpx's private pool is touched, and Azure's is left alone ─


def test_httpx_still_keeps_and_sends_through_the_pool_the_limited_transport_replaces():
    """If an httpx upgrade moves ``HTTPTransport._pool``, ``pinned_http._use_pool`` must change with it."""
    assert isinstance(httpx.HTTPTransport()._pool, httpcore.ConnectionPool)
    assert "self._pool.handle_request(" in inspect.getsource(httpx.HTTPTransport.handle_request)


def test_only_a_limited_transport_gets_the_deadline_pool(monkeypatch):
    given = []
    monkeypatch.setattr(pinned_http, "_use_pool", lambda transport, pool: given.append((transport, pool)))

    azure = pinned_http.pinned_client(OWN_TIMEOUT)
    limited = pinned_http.pinned_client(OWN_TIMEOUT, limits=CallLimits(max_seconds=1.0, max_bytes=1, in_flight=1))

    ((transport, pool),) = given
    assert transport is limited._transport and isinstance(pool, httpcore.ConnectionPool)
    assert azure._transport.limits is None and isinstance(azure._transport._pool, httpcore.ConnectionPool)
