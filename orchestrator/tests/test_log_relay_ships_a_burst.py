"""The log relay ships a burst of lines without falling behind, and says when it had to drop some.

* A full batch is followed by the next one at once; the pause comes when the queue is short of a batch.
* At shutdown everything still queued is sent, and a relay that refuses ends the attempt.
* A line that found the queue full is counted, and the count travels with the next batch the relay takes.

Each service's image holds its own copy of the handler, so every copy is held to the same.
"""
from __future__ import annotations

import importlib.util
import logging
import queue
import threading
from pathlib import Path

import pytest

from core.monitoring.automatos_logging import LogRelayHandler

BATCH = 2
# A new copy is covered without a change here.
SERVICE_COPIES = {path.parent.name: path
                  for path in sorted((Path(__file__).resolve().parents[2] / "services").glob("*/automatos_logging.py"))}


class _OnePause(threading.Event):
    """The handler's shutdown signal: counts the pauses, and the first one ends the loop."""

    def __init__(self) -> None:
        super().__init__()
        self.pauses = 0

    def wait(self, timeout=None):
        self.pauses += 1
        self.set()
        return True


class _TestRelay:
    """Over a ``LogRelayHandler``: its own thread has ended, so the test runs the loop; ``answers``
    says what each send is told (True once they run out)."""

    def __init__(self, answers=(), queue_size=100) -> None:
        self.batches: list[list[str]] = []
        self._answers = list(answers)
        super().__init__(url="http://relay.test/push", service="test", batch_size=BATCH, flush_interval=0.01)
        self.close()
        assert not self._thread.is_alive()
        self._shutdown = _OnePause()
        self._queue = queue.Queue(maxsize=queue_size)

    def _send_batch(self, batch: list) -> bool:
        self.batches.append([entry["message"] for entry in batch])
        return self._answers.pop(0) if self._answers else True

    def log(self, *messages: str) -> None:
        for message in messages:
            self.emit(logging.LogRecord("app", logging.INFO, __file__, 1, message, None, None))


def _handler_of(service: str, monkeypatch) -> type:
    """The backend's handler, or the one in the service's own copy, with the service's folder
    on the path as in its image: the worker's copy imports its own config."""
    if service == "backend":
        return LogRelayHandler
    path = SERVICE_COPIES[service]
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location(f"{service.replace('-', '_')}_relay_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LogRelayHandler


@pytest.fixture(params=["backend", *SERVICE_COPIES])
def make_relay(request, monkeypatch) -> type:
    """The relay under test, over the backend's handler and then each service's."""
    return type("_Relay", (_TestRelay, _handler_of(request.param, monkeypatch)), {})


def test_every_service_copy_is_covered():
    assert {"shared", "workspace-worker", "voice-tts", "media-render"} <= set(SERVICE_COPIES)


def test_a_burst_is_shipped_before_the_first_pause(make_relay):
    relay = make_relay()
    relay.log("a", "b", "c", "d", "e")
    pauses_when_sent = []
    send = relay._send_batch

    def noting(batch):
        pauses_when_sent.append(relay._shutdown.pauses)
        return send(batch)

    relay._send_batch = noting
    relay._flush_loop()

    assert relay.batches == [["a", "b"], ["c", "d"], ["e"]]
    assert pauses_when_sent == [0, 0, 0]


def test_shutdown_sends_everything_still_queued(make_relay):
    relay = make_relay()
    relay.log("a", "b", "c", "d", "e")
    relay._shutdown.set()
    relay._flush_loop()

    assert relay.batches == [["a", "b"], ["c", "d"], ["e"]]


def test_a_relay_that_refuses_is_not_hammered(make_relay):
    relay = make_relay(answers=[False, False])
    relay.log("a", "b", "c", "d", "e", "f")
    relay._flush_loop()

    assert relay.batches == [["a", "b"], ["c", "d"]], "one try, a pause, one try at shutdown"


def test_dropped_lines_are_counted_and_told_once_the_relay_takes_a_batch(make_relay):
    relay = make_relay(answers=[False], queue_size=3)
    relay.log("a", "b", "c", "lost", "lost")
    told = "2 log lines were dropped: the log relay queue was full"

    assert relay._ship(relay._drain_queue()) is False
    assert relay._ship(relay._drain_queue()) is True
    relay.log("d")
    assert relay._ship(relay._drain_queue()) is True

    assert relay.batches == [["a", "b", told], ["c", told], ["d"]]
