"""Auto's server voice — ``POST /api/voice/speech`` and ``GET /api/voice/voices`` (api/voice_speech.py).

The phone and the web quick-ask fall back to the device voice on any answer that is not audio,
so the contract is the refusals as much as the audio:

* a member who may chat (``agents:execute``, as ``POST /api/chat``) gets voice-tts's MP3 streamed
  through, chunk by chunk, with ``Cache-Control: no-store`` and ``X-Voice-Id``; a viewer gets 403;
* every refusal is ``{"code", "detail"}``: 503 ``tts_off`` without ``VOICE_TTS_URL`` (voice-tts is
  never called), 422 ``tts_bad_request``, 413 ``tts_too_long``, 429 ``tts_busy`` (voice-tts busy, or
  the workspace's ``VOICE_TTS_RATE_PER_MINUTE`` spent) and 503 ``tts_unavailable`` (voice-tts down,
  warming, refusing the token, or too slow);
* voice-tts gets ``{text, voice, speed}`` with the bearer token and the speed clamped; a request
  with no voice gets ``VOICE_TTS_DEFAULT_VOICE`` only when voice-tts lists it (a stale value from the
  retired voice service falls back to voice-tts's default, and with no list voice-tts chooses); one
  usage line per answer names the workspace, the voice, the characters and the latency, never the
  text; the permission check's transaction is ended before the stream, and the session not closed
  twice; a voice-tts 500 ``tts_failed`` is this server's ``tts_unavailable``;
* a ``turnRef`` (voice-latency A-3) joins the usage line to its chat turn: while
  ``CHAT_TURN_TIMING_ENABLED`` is true the line ends ``outcome=ok wait_ms=<n> ref=<ref>``, where
  ``wait_ms`` runs from the route's first dependency (before the permission read) to the send to
  voice-tts; a ref that does not fit is dropped (still audio, ``ref=-``), the ref never reaches
  voice-tts, and with the switch false the line is the one it was;
* the voice list is voice-tts's, cached, and checked before it is passed on;
* discovery lists ``tts`` only while ``VOICE_TTS_URL`` is set, and the routes are mounted and in the
  route manifest; ``tts_first_clause`` (voice-latency E-12) needs ``VOICE_TTS_URL`` and
  ``VOICE_TTS_FIRST_CLAUSE`` both, and ``spoken_unit_ends`` needs ``SPOKEN_MODE_UNIT_ENDS``.

Through the real router with the request context and the session overridden and voice-tts behind
httpx's MockTransport: no database, no Redis (a fake), no network.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.voice_speech as vs
import core.auth.workspace_permission as permission
from api.widgets.rate_limit import RateLimitStore
from config import config
from core.monitoring import turn_clock
from modules.voice import speech, speech_client
from services.mobile import discovery

ORCH = Path(__file__).resolve().parents[1]
SPEECH = "/api/voice/speech"
VOICES = "/api/voice/voices"
URL = "http://voice-tts.test:8100"
TOKEN = "core-voice-test-token"
WS = uuid.UUID("7b1f4d2e-3c5e-4f9a-8b2c-7e1ce0a0a0a1")
OTHER_WS = uuid.UUID("7b1f4d2e-3c5e-4f9a-8b2c-7e1ce0a0a0a2")
MP3_CHUNKS = (b"\xff\xf3\x64\xc4" + b"\x00" * 60, b"\xff\xf3\x64\xc4" + b"\x01" * 60)
SECRET_TEXT = "The quarterly numbers for Project Nightingale are confidential."
VOICE_LIST = {
    "default": "af_heart",
    "voices": [
        {"id": "af_heart", "name": "Heart", "accent": "en-US", "gender": "female"},
        {"id": "bm_george", "name": "George", "accent": "en-GB", "gender": "male"},
    ],
}


# --------------------------------------------------------------------------- fakes


class _Body(httpx.AsyncByteStream):
    """A response body that really streams (a ``content=`` body is read at construction)."""

    def __init__(self, chunks, between=None):
        self._chunks = chunks
        self._between = between

    async def __aiter__(self):
        for index, chunk in enumerate(self._chunks):
            if index and self._between is not None:
                await self._between()
            yield chunk


def _voice_tts(request: httpx.Request) -> httpx.Response:
    """voice-tts's two routes: its voice list, and the MP3 in the voice it was asked for."""
    if request.url.path == "/voices":
        return httpx.Response(200, json=VOICE_LIST)
    voice = json.loads(request.content)["voice"] or VOICE_LIST["default"]
    return httpx.Response(200, headers={"Content-Type": "audio/mpeg", "X-Voice-Id": voice}, stream=_Body(MP3_CHUNKS))


class _Voice:
    """voice-tts behind a MockTransport: records each request, answers with ``answer(request)``."""

    def __init__(self, answer=None):
        self.requests = []
        self.answer = answer or _voice_tts

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.answer(request)

    @property
    def spoken(self) -> list:
        """The bodies of the POST /speak requests voice-tts was sent."""
        return [json.loads(r.content) for r in self.requests if r.url.path == "/speak"]


class _FakeRedis:
    """The sorted-set commands RateLimitStore uses, on a dict."""

    def __init__(self):
        self.z = {}

    def pipeline(self):
        return _FakePipeline(self)


class _FakePipeline:
    def __init__(self, redis):
        self._redis = redis
        self._ops = []

    def __getattr__(self, name):
        def queue(*args, **kwargs):
            self._ops.append((name, args))
            return self
        return queue

    def execute(self):
        return [self._run(name, *args) for name, args in self._ops]

    def _run(self, name, key, *args):
        marks = self._redis.z.setdefault(key, {})
        if name == "zremrangebyscore":
            return 0
        if name == "zcard":
            return len(marks)
        if name == "zrange":
            return sorted(marks.items(), key=lambda kv: kv[1])[:1]
        if name == "zadd":
            marks.update(args[0])
            return 1
        return True


@pytest.fixture
def voice(monkeypatch) -> _Voice:
    fake = _Voice()
    monkeypatch.setattr(config, "VOICE_TTS_URL", URL)
    monkeypatch.setattr(config, "VOICE_TTS_TOKEN", TOKEN)
    monkeypatch.setattr(config, "VOICE_TTS_DEFAULT_VOICE", "af_heart")
    monkeypatch.setattr(config, "VOICE_TTS_RATE_PER_MINUTE", 60)
    monkeypatch.setattr(speech_client, "_shared", None)
    monkeypatch.setattr(speech_client, "_voices", None)
    real = speech_client.new_http_client

    def mocked() -> httpx.AsyncClient:
        made = real()
        return httpx.AsyncClient(transport=httpx.MockTransport(fake.handler), timeout=made.timeout,
                                 headers=made.headers)

    monkeypatch.setattr(speech_client, "new_http_client", mocked)
    monkeypatch.setattr(vs, "_rate_store", RateLimitStore(redis_factory=lambda: _FakeRedis()))
    return fake


@pytest.fixture
def role(monkeypatch):
    """The caller's workspace role; an editor unless a test says otherwise."""
    holder = {"role": "editor"}
    monkeypatch.setattr(permission, "resolve_workspace_role", lambda db, ctx: holder["role"])
    return holder


def _app(workspace=WS, db=None) -> TestClient:
    app = FastAPI()
    app.include_router(vs.router)
    ctx = NS(workspace_id=workspace, user=NS(id=7, system_role="user", clerk_user_id="user_c1"), auth_type="clerk")
    app.dependency_overrides[vs.get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[vs.get_db] = lambda: db if db is not None else MagicMock()
    return TestClient(app)


def _speak(body, workspace=WS, db=None):
    return _app(workspace, db).post(SPEECH, json=body)


# --------------------------------------------------------------------------- the audio


def test_a_member_who_may_chat_gets_voice_tts_mp3_streamed_through(voice, role):
    response = _speak({"text": "  Your board has three tasks waiting.  ", "voice": "bm_george", "speed": 3})

    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "audio/mpeg"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-voice-id"] == "bm_george"
    assert response.content == b"".join(MP3_CHUNKS)
    (sent,) = voice.requests
    assert str(sent.url) == f"{URL}/speak", "a named voice needs no list"
    assert sent.headers["authorization"] == f"Bearer {TOKEN}"
    assert json.loads(sent.content) == {"text": "Your board has three tasks waiting.", "voice": "bm_george", "speed": 1.2}


@pytest.mark.parametrize("given, sent", [(None, 1.0), (0.1, 0.8), (1, 1.0), (1.05, 1.05)])
def test_null_voice_is_the_default_and_speed_is_clamped(voice, role, given, sent):
    response = _speak({"text": "Hello there.", "voice": None, "speed": given})

    assert response.status_code == 200
    assert voice.spoken[0]["voice"] == "af_heart"
    assert voice.spoken[0]["speed"] == sent
    assert response.headers["x-voice-id"] == "af_heart"


@pytest.mark.parametrize("configured", ["bm_george", "af_heart"])
def test_a_configured_default_voice_tts_holds_is_used(voice, role, monkeypatch, configured):
    monkeypatch.setattr(config, "VOICE_TTS_DEFAULT_VOICE", configured)

    assert _speak({"text": "Hello there."}).headers["x-voice-id"] == configured
    assert voice.spoken[0]["voice"] == configured


@pytest.mark.parametrize("stale", ["11labs-Willa", "nova", "af_retired"])
def test_a_stale_default_from_the_retired_voice_service_falls_back_to_voice_tts_own(
    voice, role, monkeypatch, caplog, stale,
):
    monkeypatch.setattr(config, "VOICE_TTS_DEFAULT_VOICE", stale)

    with caplog.at_level(logging.WARNING):
        first = _speak({"text": "Hello there."})
        second = _speak({"text": "Hello again."})

    assert first.status_code == second.status_code == 200
    assert [body["voice"] for body in voice.spoken] == ["af_heart", "af_heart"]
    assert sum("VOICE_TTS_DEFAULT_VOICE" in r.getMessage() for r in caplog.records) == 1, "warned once per list"
    assert sum(r.url.path == "/voices" for r in voice.requests) == 1, "the list is cached"


def test_with_no_voice_list_to_check_against_voice_tts_chooses(voice, role):
    def no_list(request):
        return httpx.Response(503, json={"code": "tts_warming"}) if request.url.path == "/voices" else _voice_tts(request)

    voice.answer = no_list

    response = _speak({"text": "Hello there."})

    assert response.status_code == 200
    assert voice.spoken[0]["voice"] is None
    assert response.headers["x-voice-id"] == "af_heart"


def test_a_field_the_server_does_not_know_is_ignored(voice, role):
    assert _speak({"text": "Hello there.", "lang": "en-us"}).status_code == 200


def test_the_relay_passes_each_chunk_on_before_the_next_exists():
    """Streamed, not buffered: the second chunk is only produced once the first was passed on."""
    async def go():
        passed_on = asyncio.Event()

        async def wait_for_the_first():
            await asyncio.wait_for(passed_on.wait(), timeout=5)

        response = httpx.Response(200, stream=_Body(MP3_CHUNKS, between=wait_for_the_first))
        stream = speech_client.SpeechStream(voice="af_heart", response=response, started=time.monotonic())
        spec = speech.SpeechRequest(text="Hi there.", voice="af_heart", speed=1.0)
        received = []
        async for chunk in speech_client.relay(stream, spec, str(WS)):
            received.append(chunk)
            passed_on.set()
        return received

    assert asyncio.run(go()) == list(MP3_CHUNKS)


def test_one_usage_line_per_answer_and_never_the_text(voice, role, caplog):
    with caplog.at_level(logging.DEBUG):
        response = _speak({"text": SECRET_TEXT, "voice": "bm_george"})

    assert response.status_code == 200
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("voice_tts_speech ")]
    assert len(lines) == 1
    assert f"workspace={WS} voice=bm_george chars={len(SECRET_TEXT)} first_byte_ms=" in lines[0]
    assert "total_ms=" in lines[0] and f"bytes={sum(map(len, MP3_CHUNKS))} outcome=ok" in lines[0]
    assert "Nightingale" not in caplog.text


def test_the_permission_checks_transaction_ends_before_the_stream_and_the_session_is_closed_once(voice, role):
    db = MagicMock()

    assert _speak({"text": "Hello there."}, db=db).status_code == 200
    db.rollback.assert_called_once()
    db.close.assert_not_called()  # get_db closes it, once, when the request ends


def test_the_client_sends_the_token_and_gives_up_on_a_connection_fast(monkeypatch):
    monkeypatch.setattr(config, "VOICE_TTS_TOKEN", TOKEN)
    monkeypatch.setattr(config, "VOICE_TTS_TIMEOUT_SECONDS", 15.0)
    monkeypatch.setattr(config, "VOICE_TTS_CONNECT_TIMEOUT_SECONDS", 2.0)

    client = speech_client.new_http_client()

    assert client.headers["authorization"] == f"Bearer {TOKEN}"
    assert (client.timeout.connect, client.timeout.pool, client.timeout.read) == (2.0, 2.0, 15.0)
    monkeypatch.setattr(config, "VOICE_TTS_TOKEN", "")
    assert "authorization" not in speech_client.new_http_client().headers


# --------------------------------------------------------------------------- the turn it belongs to

TURN_REF = "vt-test-0001"
# The usage line as it was before turn timing, whole.
USAGE_AS_BEFORE = re.compile(
    r"voice_tts_speech workspace=\S+ voice=\S+ chars=\d+ first_byte_ms=-?\d+ total_ms=\d+ bytes=\d+ outcome=ok")
USAGE_TIMED = re.compile(USAGE_AS_BEFORE.pattern + r" wait_ms=(-?\d+) ref=(\S+)")


def _usage_lines(caplog) -> list:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("voice_tts_speech ")]


def _timed(caplog) -> tuple:
    """The one usage line's ``(wait_ms, ref)``; fails when the line is not the timed shape."""
    (line,) = _usage_lines(caplog)
    found = USAGE_TIMED.fullmatch(line)
    assert found is not None, line
    return int(found.group(1)), found.group(2)


@pytest.fixture
def timing(monkeypatch):
    monkeypatch.setattr(config, "CHAT_TURN_TIMING_ENABLED", True)


@pytest.fixture
def usages(monkeypatch) -> list:
    """Every SpeechUsage the relay records, kept as well as logged."""
    kept = []
    real = speech_client.record_usage

    def keeping(usage):
        kept.append(usage)
        real(usage)

    monkeypatch.setattr(speech_client, "record_usage", keeping)
    return kept


def test_a_turn_ref_is_on_the_usage_line_after_the_wait_and_never_reaches_voice_tts(voice, role, timing, caplog):
    with caplog.at_level(logging.DEBUG):
        response = _speak({"text": SECRET_TEXT, "voice": "bm_george", "turnRef": TURN_REF})

    assert response.status_code == 200, response.text
    assert response.content == b"".join(MP3_CHUNKS)
    (line,) = _usage_lines(caplog)
    wait_ms, ref = _timed(caplog)
    assert wait_ms >= 0 and ref == TURN_REF
    assert line.endswith(f"outcome=ok wait_ms={wait_ms} ref={TURN_REF}")
    assert voice.spoken == [{"text": SECRET_TEXT, "voice": "bm_george", "speed": 1.0}]
    assert set(voice.spoken[0]) == {"text", "voice", "speed"}, "the ref is not forwarded"
    assert TURN_REF.encode() not in voice.requests[0].content
    assert "Nightingale" not in caplog.text


@pytest.mark.parametrize("bad", [42, "a b", "vt-1a.b-3", "r" * 60, "short", "", True, None, ["vt-test-0001"],
                                 {"ref": "vt-test-0001"}, "vt-test-0001\noutcome=forged"])
def test_a_turn_ref_that_does_not_fit_still_gets_audio_and_is_left_off_the_line(voice, role, timing, caplog, bad):
    with caplog.at_level(logging.DEBUG):
        response = _speak({"text": "Hello there.", "turnRef": bad})

    assert response.status_code == 200, response.text
    assert response.content == b"".join(MP3_CHUNKS)
    wait_ms, ref = _timed(caplog)
    assert wait_ms >= 0 and ref == "-"
    assert "forged" not in caplog.text


def test_a_request_with_no_turn_ref_says_so_on_the_line(voice, role, timing, caplog):
    with caplog.at_level(logging.DEBUG):
        response = _speak({"text": "Hello there."})

    assert response.status_code == 200
    wait_ms, ref = _timed(caplog)
    assert wait_ms >= 0 and ref == "-"


def test_the_wait_counts_from_before_the_permission_read(voice, timing, monkeypatch, caplog):
    """E-4's case: the clock starts at the route's first dependency, ahead of the permission gate."""
    def slow(db, ctx):
        time.sleep(0.06)
        return "editor"

    monkeypatch.setattr(permission, "resolve_workspace_role", slow)

    with caplog.at_level(logging.DEBUG):
        response = _speak({"text": "Hello there.", "turnRef": TURN_REF})

    assert response.status_code == 200, response.text
    wait_ms, ref = _timed(caplog)
    assert wait_ms >= 50 and ref == TURN_REF


def test_with_turn_timing_off_the_usage_line_is_the_one_it_was(voice, role, monkeypatch, caplog, usages):
    monkeypatch.setattr(config, "CHAT_TURN_TIMING_ENABLED", False)

    with caplog.at_level(logging.DEBUG):
        response = _speak({"text": "Hello there.", "voice": "bm_george", "turnRef": TURN_REF})

    assert response.status_code == 200, response.text
    (line,) = _usage_lines(caplog)
    assert USAGE_AS_BEFORE.fullmatch(line) is not None, line
    assert line.endswith(f"bytes={sum(map(len, MP3_CHUNKS))} outcome=ok")
    assert "wait_ms" not in caplog.text and TURN_REF not in caplog.text
    (usage,) = usages
    assert usage.waited_seconds is None, "no clock was begun for the request"
    assert set(voice.spoken[0]) == {"text", "voice", "speed"}


def test_the_route_measures_its_wait_and_hands_it_to_the_usage(voice, role, timing, usages):
    assert _speak({"text": "Hello there.", "turnRef": TURN_REF}).status_code == 200

    (usage,) = usages
    assert usage.turn_ref == TURN_REF
    assert usage.waited_seconds is not None and usage.waited_seconds >= 0


def test_a_refused_request_is_refused_as_before_whatever_its_turn_ref(voice, role, timing, caplog):
    with caplog.at_level(logging.DEBUG):
        response = _speak({"text": "", "turnRef": TURN_REF})

    assert response.status_code == 422 and response.json()["code"] == "tts_bad_request"
    assert voice.requests == [] and _usage_lines(caplog) == []


def test_parse_speech_keeps_a_fitting_turn_ref_and_drops_any_other():
    assert speech.parse_speech({"text": "Hi.", "turnRef": TURN_REF}).turn_ref == TURN_REF
    assert speech.parse_speech({"text": "Hi.", "turnRef": "a b"}).turn_ref is None
    assert speech.parse_speech({"text": "Hi.", "turnRef": 42}).turn_ref is None
    assert speech.parse_speech({"text": "Hi."}).turn_ref is None


def _usage(**changes) -> speech.SpeechUsage:
    fields = {"workspace_id": str(WS), "voice": "af_heart", "chars": 9, "first_byte_seconds": 0.02,
              "total_seconds": 0.05, "audio_bytes": 128, "outcome": "ok", **changes}
    return speech.SpeechUsage(**fields)


def test_a_usage_with_no_wait_and_no_ref_says_unknown(timing, caplog):
    with caplog.at_level(logging.INFO, logger=speech.logger.name):
        speech.record_usage(_usage())

    assert _usage_lines(caplog) == [
        f"voice_tts_speech workspace={WS} voice=af_heart chars=9 first_byte_ms=20 total_ms=50 bytes=128 outcome=ok"
        " wait_ms=-1 ref=-"]


def test_the_usage_line_never_carries_a_ref_that_is_text(timing, caplog):
    with caplog.at_level(logging.INFO, logger=speech.logger.name):
        speech.record_usage(_usage(waited_seconds=0.0384, turn_ref="what the person said"))

    (line,) = _usage_lines(caplog)
    assert line.endswith("outcome=ok wait_ms=38 ref=-")
    assert "person" not in caplog.text


def test_the_speech_route_starts_its_clock_before_the_permission_check():
    routes = {route.path: route for route in vs.router.routes}
    first, second = [dep.call for dep in routes[SPEECH].dependant.dependencies][:2]

    assert first is turn_clock.arrives
    assert getattr(second, permission.PERMISSION_MARKER_ATTR, None) == "agents:execute"
    assert turn_clock.arrives not in [dep.call for dep in routes[VOICES].dependant.dependencies]


# --------------------------------------------------------------------------- refusals


def test_without_voice_tts_url_it_is_503_tts_off_and_voice_tts_is_never_called(voice, role, monkeypatch):
    monkeypatch.setattr(config, "VOICE_TTS_URL", "")

    response = _speak({"text": "Hello there."})

    assert response.status_code == 503
    assert response.json() == {"code": "tts_off", "detail": response.json()["detail"]}
    assert "VOICE_TTS_URL" in response.json()["detail"]
    assert voice.requests == []


@pytest.mark.parametrize("body, status, code", [
    ({"text": ""}, 422, "tts_bad_request"),
    ({"text": "   "}, 422, "tts_bad_request"),
    ({"text": 42}, 422, "tts_bad_request"),
    ({"voice": "af_heart"}, 422, "tts_bad_request"),
    ({"text": "Hi", "voice": "Heart"}, 422, "tts_bad_request"),
    ({"text": "Hi", "voice": 7}, 422, "tts_bad_request"),
    ({"text": "Hi", "speed": "fast"}, 422, "tts_bad_request"),
    ({"text": "Hi", "speed": True}, 422, "tts_bad_request"),
    (["Hi"], 422, "tts_bad_request"),
    ({"text": "x" * 501}, 413, "tts_too_long"),
])
def test_a_body_it_cannot_speak_is_refused_before_voice_tts_is_asked(voice, role, body, status, code):
    response = _speak(body)

    assert response.status_code == status
    assert response.json()["code"] == code and response.json()["detail"]
    assert voice.requests == []


def test_text_of_500_characters_after_trimming_is_spoken(voice, role):
    assert _speak({"text": "  " + "a" * 500 + "  "}).status_code == 200


@pytest.mark.parametrize("raw", [b"not json", b'{"text": "Hi", "speed": NaN}'])
def test_a_body_that_is_not_json_or_has_no_finite_speed_is_422(voice, role, raw):
    response = _app().post(SPEECH, content=raw, headers={"Content-Type": "application/json"})

    assert response.status_code == 422 and response.json()["code"] == "tts_bad_request"


def test_a_body_over_16_kib_is_413(voice, role):
    response = _app().post(SPEECH, content=json.dumps({"text": "a" * 20000}).encode(),
                           headers={"Content-Type": "application/json"})

    assert response.status_code == 413 and response.json()["code"] == "tts_too_long"


@pytest.mark.parametrize("status, upstream, code", [
    (413, {"code": "tts_too_long", "detail": "too long"}, "tts_too_long"),
    (422, {"code": "tts_bad_request", "detail": "voice 'af_nobody' is not one of this server's voices"},
     "tts_bad_request"),
    (429, {"code": "tts_busy", "detail": "busy"}, "tts_busy"),
    (503, {"code": "tts_warming", "detail": "loading"}, "tts_unavailable"),
    (401, {"code": "unauthorized", "detail": "send the token"}, "tts_unavailable"),
    (500, None, "tts_unavailable"),
    (500, {"code": "tts_failed", "detail": "the voice could not speak this text"}, "tts_unavailable"),
])
def test_voice_tts_refusals_become_this_servers_codes(voice, role, status, upstream, code):
    voice.answer = lambda request: httpx.Response(status, json=upstream) if upstream else httpx.Response(status)

    response = _speak({"text": "Hello there.", "voice": "af_nobody"})

    assert response.status_code == (503 if code == "tts_unavailable" else status)
    assert response.json()["code"] == code
    if status == 422:
        assert "af_nobody" in response.json()["detail"]
    if code == "tts_unavailable":
        assert response.json()["detail"] == speech.UNAVAILABLE_DETAIL, "voice-tts's own words are not passed on"


@pytest.mark.parametrize("error", [httpx.ConnectError("refused"), httpx.ConnectTimeout("slow"),
                                   httpx.ReadTimeout("slow")])
def test_voice_tts_down_or_too_slow_is_503_tts_unavailable(voice, role, error):
    def fail(request):
        raise error

    voice.answer = fail

    response = _speak({"text": "Hello there."})

    assert response.status_code == 503 and response.json()["code"] == "tts_unavailable"


def test_a_viewer_may_not_have_speech(voice, role):
    role["role"] = "viewer"

    assert _speak({"text": "Hello there."}).status_code == 403
    assert _app().get(VOICES).status_code == 403
    assert voice.requests == []


def test_both_routes_take_the_hybrid_context_and_the_chat_permission():
    from core.auth.hybrid import get_request_context_hybrid
    from core.auth.workspace_permission import PERMISSION_MARKER_ATTR

    routes = {route.path: route for route in vs.router.routes}
    assert set(routes) == {SPEECH, VOICES}
    for route in routes.values():
        markers = [getattr(dep.call, PERMISSION_MARKER_ATTR, None) for dep in route.dependant.dependencies]
        assert "agents:execute" in markers, route.path
        nested = [sub.call for dep in route.dependant.dependencies for sub in dep.dependencies]
        assert get_request_context_hybrid in nested, route.path


# --------------------------------------------------------------------------- the rate limit


def test_past_the_workspaces_sentences_a_minute_it_is_429_tts_busy(voice, role, monkeypatch):
    monkeypatch.setattr(config, "VOICE_TTS_RATE_PER_MINUTE", 2)
    redis = _FakeRedis()
    monkeypatch.setattr(vs, "_rate_store", RateLimitStore(redis_factory=lambda: redis))

    statuses = [_speak({"text": "Hello there."}).status_code for _ in range(2)]
    refused = _speak({"text": "Hello there."})

    assert statuses == [200, 200]
    assert refused.status_code == 429 and refused.json()["code"] == "tts_busy"
    assert int(refused.headers["retry-after"]) > 0
    assert len(voice.spoken) == 2, "the refused sentence never reached voice-tts"
    assert _speak({"text": "Hello there."}, workspace=OTHER_WS).status_code == 200, "one bucket per workspace"


def test_a_rate_of_zero_is_no_limit(voice, role, monkeypatch):
    monkeypatch.setattr(config, "VOICE_TTS_RATE_PER_MINUTE", 0)
    store = MagicMock()
    monkeypatch.setattr(vs, "_rate_store", store)

    assert _speak({"text": "Hello there."}).status_code == 200
    store.check.assert_not_called()


# --------------------------------------------------------------------------- the voices


def test_the_voices_are_voice_tts_list_cached(voice, role):
    voice.answer = lambda request: httpx.Response(200, json=VOICE_LIST)

    first = _app().get(VOICES)
    second = _app().get(VOICES)

    assert first.status_code == second.status_code == 200
    assert first.json() == second.json() == VOICE_LIST
    assert [str(r.url) for r in voice.requests] == [f"{URL}/voices"], "the second answer came from the copy"


def test_an_expired_copy_or_another_url_is_fetched_again(voice, role, monkeypatch):
    voice.answer = lambda request: httpx.Response(200, json=VOICE_LIST)
    monkeypatch.setattr(speech_client, "VOICES_CACHE_SECONDS", 0)

    _app().get(VOICES)
    _app().get(VOICES)
    monkeypatch.setattr(speech_client, "VOICES_CACHE_SECONDS", 300)
    monkeypatch.setattr(config, "VOICE_TTS_URL", "http://voice-tts.elsewhere:8100")
    _app().get(VOICES)

    assert len(voice.requests) == 3


@pytest.mark.parametrize("answer", [
    lambda request: httpx.Response(200, json={"voices": "nope"}),
    lambda request: httpx.Response(200, content=b"not json"),
    lambda request: httpx.Response(500),
])
def test_a_voice_list_that_is_not_the_contracts_is_503_and_not_cached(voice, role, answer):
    voice.answer = answer

    response = _app().get(VOICES)

    assert response.status_code == 503 and response.json()["code"] == "tts_unavailable"
    assert speech_client._voices is None


def test_the_voices_without_voice_tts_url_are_503_tts_off(voice, role, monkeypatch):
    monkeypatch.setattr(config, "VOICE_TTS_URL", "")

    response = _app().get(VOICES)

    assert response.status_code == 503 and response.json()["code"] == "tts_off"
    assert voice.requests == []


# --------------------------------------------------------------------------- discovery and the manifests


@pytest.mark.parametrize("edition", ["saas", "local"])
def test_discovery_lists_tts_only_while_voice_tts_url_is_set(monkeypatch, edition):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    monkeypatch.setattr(config, "VOICE_TTS_URL", "")
    assert "tts" not in discovery.offered_capabilities()

    monkeypatch.setattr(config, "VOICE_TTS_URL", URL)
    assert "tts" in discovery.offered_capabilities()
    assert discovery.CAPABILITY_ROUTES["tts"] == ("POST", SPEECH)
    monkeypatch.setattr(config, "SUGGESTION_PUSH_ENABLED", True)  # the other capabilities that need setup
    monkeypatch.setattr(config, "CALIBRATION_ENABLED", True)
    monkeypatch.setattr(config, "CHAT_TURN_TIMING_ENABLED", True)
    monkeypatch.setattr(config, "SPOKEN_MODE_UNIT_ENDS", True)
    monkeypatch.setattr(config, "VOICE_TTS_FIRST_CLAUSE", True)
    monkeypatch.setattr(config, "ROOMS_ENABLED", True)  # PRD-289 W4: rooms are listed only while on
    assert discovery.offered_capabilities() == sorted(discovery.CAPABILITY_ROUTES)


@pytest.mark.parametrize("edition", ["saas", "local"])
def test_discovery_lists_tts_first_clause_only_with_a_voice_and_its_switch(monkeypatch, edition):
    """Voice-latency E-12: the clause cut is for the server voice, so the name needs both."""
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    monkeypatch.setattr(config, "VOICE_TTS_URL", URL)
    monkeypatch.setattr(config, "VOICE_TTS_FIRST_CLAUSE", False)  # the default
    assert "tts_first_clause" not in discovery.offered_capabilities()
    assert "tts" in discovery.offered_capabilities()

    monkeypatch.setattr(config, "VOICE_TTS_URL", "")
    monkeypatch.setattr(config, "VOICE_TTS_FIRST_CLAUSE", True)
    assert "tts_first_clause" not in discovery.offered_capabilities()

    monkeypatch.setattr(config, "VOICE_TTS_URL", URL)
    assert "tts_first_clause" in discovery.offered_capabilities()
    assert discovery.CAPABILITY_ROUTES["tts_first_clause"] == ("POST", SPEECH)
    assert discovery.CONFIGURED_CAPABILITIES["tts_first_clause"] is discovery.first_clause_enabled


@pytest.mark.parametrize("edition", ["saas", "local"])
def test_discovery_lists_spoken_unit_ends_only_while_its_switch_is_on(monkeypatch, edition):
    """Voice-latency E-12: it needs no voice, only ``SPOKEN_MODE_UNIT_ENDS``."""
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    monkeypatch.setattr(config, "VOICE_TTS_URL", "")
    monkeypatch.setattr(config, "SPOKEN_MODE_UNIT_ENDS", False)  # the default
    assert "spoken_unit_ends" not in discovery.offered_capabilities()

    monkeypatch.setattr(config, "SPOKEN_MODE_UNIT_ENDS", True)
    assert "spoken_unit_ends" in discovery.offered_capabilities()
    assert discovery.CAPABILITY_ROUTES["spoken_unit_ends"] == ("POST", "/api/chat")


def test_the_router_is_mounted_and_both_routes_are_in_the_route_manifest():
    from router_manifest import MANIFEST_ROUTERS, RouterSpec

    assert RouterSpec("api.voice_speech") in MANIFEST_ROUTERS
    manifest = json.loads((ORCH / "reports" / "route-manifest.json").read_text(encoding="utf-8"))
    assert {"method": "POST", "path": SPEECH} in manifest["routes"]
    assert {"method": "GET", "path": VOICES} in manifest["routes"]
    assert manifest["route_count"] == len(manifest["routes"])


def test_the_settings_are_on_the_config_surface():
    names = set(json.loads((ORCH / "reports" / "config-surface.json").read_text(encoding="utf-8"))["settings"])

    assert {"VOICE_TTS_URL", "VOICE_TTS_TOKEN", "VOICE_TTS_TIMEOUT_SECONDS", "VOICE_TTS_CONNECT_TIMEOUT_SECONDS",
            "VOICE_TTS_DEFAULT_VOICE", "VOICE_TTS_RATE_PER_MINUTE", "VOICE_TTS_FIRST_CLAUSE",
            "SPOKEN_MODE_UNIT_ENDS"} <= names
