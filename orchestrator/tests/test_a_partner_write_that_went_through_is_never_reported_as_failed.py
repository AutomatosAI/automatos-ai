"""What the model is told about a write to a partner's API.

A 2xx means the partner did it. Reported as a failure, the model sends it again: a second comment,
a second record. So a 2xx on a write is a success even when its answer is empty, or is not something
the pack can read. A write nobody knows the end of says so, and one that was never sent does not.
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, Dict, List
from uuid import uuid4

import httpx
import pytest

from config import config
from core.security.web_access import OutboundTarget
from modules.tools.partner import answer, client, limits, request, runner, shape
from modules.tools.partner.pack import SCHEMA_ID_V2, parse_pack

MAY_HAVE = "may have succeeded"
TOOL = "ticketer_tickets"
TITLED = {"type": "object", "additionalProperties": False, "properties": {"title": {"type": "string"}}}
BY_ID = {"type": "object", "properties": {"ticket_id": {"type": "string"}}, "required": ["ticket_id"]}
CREATE = {"operation": "create", "body": {"title": "Ship"}}
DELETE = {"operation": "delete", "ticket_id": "T-1"}
READ = {"operation": "read", "ticket_id": "T-1"}


def _operation(name: str, path: str, **more: Any) -> Dict[str, Any]:
    return {"name": name, "description": f"{name} a ticket", "path": path,
            "response": {"root": "data", "keep": ["id"]}, **more}


PACK = parse_pack({
    "schema": SCHEMA_ID_V2, "name": "ticketer", "title": "Ticketer", "version": "1.0.0", "auth_driver": "generic_api",
    "tools": [{"name": "tickets", "description": "Tickets", "operations": [
        _operation("create", "/v1/tickets", method="POST", risk="external_write", body=TITLED),
        _operation("delete", "/v1/tickets/{ticket_id}", method="DELETE", risk="destructive", parameters=BY_ID),
        _operation("read", "/v1/tickets/{ticket_id}", parameters=BY_ID),
    ]}],
})


@pytest.fixture
def partner(monkeypatch):
    """The partner's API: ``answers(respond)`` says what it answers; ``audited`` holds the audit rows."""

    class _Partner:
        def __init__(self) -> None:
            self.audited: List[Dict[str, Any]] = []
            self.credential = {"base_url": "https://api.ticketer.test", "api_key": "k" * 20, "auth_method": "bearer"}
            self.address = OutboundTarget(True, "OK", "api.ticketer.test", "93.184.216.34", 443, "https")

        def answers(self, respond: Callable[[httpx.Request], httpx.Response]) -> None:
            monkeypatch.setattr(client, "_async_client",
                                lambda **_kw: httpx.AsyncClient(transport=httpx.MockTransport(respond)))

        async def run(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
            resolved = runner.Resolved(PACK.name, PACK.tools[0], TOOL, credential_id=9, is_v2=True)
            return await runner.run(resolved, arguments, workspace_id=uuid4(), agent_id=1)

    state = _Partner()

    async def credential(_resolved, _workspace_id):
        return state.credential

    async def resolved_address(_url, **_kw):
        return state.address

    monkeypatch.setattr(config, "AUTH_EDITION", "local", raising=False)
    monkeypatch.setattr(runner, "_credential", credential)
    monkeypatch.setattr(runner, "on_own_session", lambda _work, *_args, **row: state.audited.append(row))
    monkeypatch.setattr(client, "resolve_outbound_async", resolved_address)
    monkeypatch.setattr(limits, "_shared_store", lambda: None)
    limits.reset_limits()
    yield state
    limits.reset_limits()


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments, status", [(DELETE, 204), (DELETE, 200), (CREATE, 202)])
async def test_a_write_answered_with_an_empty_body_succeeded(partner, arguments, status):
    partner.answers(lambda _request: httpx.Response(status))
    result = await partner.run(arguments)
    assert result["success"] is True and result["data"] is None
    assert result["metadata"]["status_code"] == status
    assert runner.NO_CONTENT_NOTE in answer.answer_text(result, TOOL)
    assert [(row["success"], row["status_code"], row["error_code"]) for row in partner.audited] == [(True, status, None)]


@pytest.mark.asyncio
@pytest.mark.parametrize("respond", [
    lambda _request: httpx.Response(201, text="Created"),                          # not JSON
    lambda _request: httpx.Response(201, json={"id": "T-1"}),                      # nothing at the pack's root
    lambda _request: httpx.Response(201, json={"data": {"id": "x" * 5_000}}),      # over the pack's own cap
    lambda _request: httpx.Response(201, json={"data": {"id": "x" * 20_000}}),     # over the client's byte cap
    lambda _request: httpx.Response(201, headers={"content-encoding": "compress"}, content=b"x"),  # a coding nobody reads
])
async def test_a_write_whose_answer_cannot_be_read_succeeded_and_says_so(partner, monkeypatch, respond):
    monkeypatch.setattr(client, "MAX_RESPONSE_BYTES", 10_000)
    partner.answers(respond)
    result = await partner.run(CREATE)
    assert result["success"] is True and result["data"] is None
    assert "accepted the write (HTTP 201)" in result["metadata"]["note"]
    assert "could not be read" in result["metadata"]["note"]
    assert partner.audited[0]["success"] is True


class _BreaksOff(httpx.AsyncByteStream):
    """A body that starts and then fails, or (no failure given) never ends."""

    def __init__(self, failure: Any = None) -> None:
        self._failure = failure

    async def __aiter__(self):
        yield b'{"data": '
        if self._failure is not None:
            raise self._failure
        await asyncio.sleep(5)


BREAKS = [(httpx.ReadTimeout, client.TIMED_OUT), (httpx.ReadError, client.UNREACHABLE), (None, client.TIMED_OUT)]


def _breaking_off(status: int, failure: Any) -> Callable[[httpx.Request], httpx.Response]:
    return lambda _request: httpx.Response(status, stream=_BreaksOff(failure and failure("broke off")))


@pytest.mark.asyncio
@pytest.mark.parametrize("failure, _code", BREAKS)
async def test_a_write_whose_answer_breaks_off_after_a_2xx_succeeded(partner, monkeypatch, failure, _code):
    monkeypatch.setattr(client, "TOTAL_SECONDS", 0.2)
    partner.answers(_breaking_off(201, failure))
    result = await partner.run(CREATE)
    assert result["success"] is True and result["metadata"]["status_code"] == 201
    assert "could not be read" in result["metadata"]["note"]
    assert [(row["success"], row["status_code"]) for row in partner.audited] == [(True, 201)]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure, code", BREAKS)
@pytest.mark.parametrize("status, may_have", [(502, True), (422, False)])
async def test_a_write_whose_error_breaks_off_names_the_status_and_warns_only_when_the_end_is_not_known(
    partner, monkeypatch, failure, code, status, may_have,
):
    monkeypatch.setattr(client, "TOTAL_SECONDS", 0.2)
    partner.answers(_breaking_off(status, failure))
    result = await partner.run(CREATE)
    assert result["success"] is False and result["error_code"] == code
    told = answer.answer_text(result, TOOL)
    assert f"HTTP {status}" in told and (MAY_HAVE in told) is may_have
    assert [(row["success"], row["error_code"]) for row in partner.audited] == [(False, code)]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure, code", BREAKS)
async def test_a_read_whose_answer_breaks_off_is_still_a_refusal(partner, monkeypatch, failure, code):
    monkeypatch.setattr(client, "TOTAL_SECONDS", 0.2)
    partner.answers(_breaking_off(200, failure))
    result = await partner.run(READ)
    assert result["success"] is False and (result["error_code"], result["status_code"]) == (code, 200)
    assert MAY_HAVE not in result["error"]


@pytest.mark.asyncio
async def test_a_write_the_pack_can_read_is_given_as_before(partner):
    partner.answers(lambda _request: httpx.Response(201, json={"data": {"id": "T-1", "secret": "x"}}))
    result = await partner.run(CREATE)
    assert result["data"] == {"id": "T-1"} and "note" not in result["metadata"]


@pytest.mark.asyncio
async def test_a_read_with_no_content_is_still_a_refusal(partner):
    partner.answers(lambda _request: httpx.Response(204))
    result = await partner.run(READ)
    assert result["success"] is False and result["error_code"] == shape.UNEXPECTED_ANSWER
    assert MAY_HAVE not in result["error"]


def _times_out(request_sent: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("no answer", request=request_sent)


@pytest.mark.asyncio
@pytest.mark.parametrize("respond, code", [
    (_times_out, client.TIMED_OUT),
    (lambda _request: httpx.Response(303, headers={"location": "/v1/tickets/T-1"}), client.REDIRECT_REFUSED),
])
async def test_a_write_nobody_knows_the_end_of_says_it_may_have_succeeded(partner, respond, code):
    partner.answers(respond)
    result = await partner.run(CREATE)
    assert result["success"] is False and result["error_code"] == code
    assert MAY_HAVE in result["error"]


@pytest.mark.asyncio
async def test_a_write_the_partner_refused_did_not_succeed(partner):
    partner.answers(lambda _request: httpx.Response(422, json={"error": "title is taken"}))
    result = await partner.run(CREATE)
    assert result["error_code"] == runner.HTTP_ERROR and MAY_HAVE not in result["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("credential, address, code", [
    ({"api_key": ""}, {}, request.BAD_CREDENTIAL),
    ({"base_url": "http://api.ticketer.test"}, {}, request.BAD_BASE_URL),
    ({}, {"ok": False, "reason": "private address"}, client.HOST_REFUSED),
])
async def test_a_write_that_was_never_sent_does_not_claim_it_may_have_succeeded(
    partner, credential, address, code,
):
    sent: List[httpx.Request] = []

    def recording(request_sent: httpx.Request) -> httpx.Response:
        sent.append(request_sent)
        return httpx.Response(201, json={"data": {"id": "T-1"}})

    partner.answers(recording)
    partner.credential = {**partner.credential, **credential}
    if address:
        partner.address = OutboundTarget(address["ok"], address["reason"], "api.ticketer.test", "", 443, "https")
    result = await partner.run(CREATE)
    assert result["success"] is False and result["error_code"] == code and sent == []
    assert MAY_HAVE not in result["error"]
