"""Partner tools: the GET itself (PRD-275).

One request, through the platform's outbound seam (``core.security.web_access``), as an
operator's own destination: the ``WEB_ACCESS`` switch does not govern it, the always-refused
ranges (private, loopback, link-local, metadata) and the operator's denylist do.

* **GET only.** There is no other method here to ask for.
* **https only**, TLS verified, sent to the address that was checked (the hostname rides as
  ``Host`` and SNI), so a DNS answer that changes after the check changes nothing. The
  environment's proxy settings are not read: a proxy would undo the pin.
* **No redirects.** A 3xx is refused and its ``Location`` is never fetched: a redirect would
  carry the key to an address nobody checked.
* **Bytes capped as decoded.** Unencoded, ``gzip``, and ``deflate`` bodies are read incrementally
  and stopped at ``MAX_RESPONSE_BYTES`` on both wire and decompressed bytes (blocking gzip bombs).
* **One deadline for the whole call** (``TOTAL_SECONDS``), so a partner that answers a byte
  at a time cannot hold a call open.

Nothing here logs a header, a URL's query or an exception's text: a client error can quote
the header it choked on. A refused address is logged, and the model is told only that it
was refused.
"""
from __future__ import annotations

import asyncio
import logging
import zlib
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Mapping, Optional, Tuple

import httpx

from core.security.web_access import OutboundTarget, build_pinned_request, resolve_outbound_async
from modules.tools.partner.request import HTTPS_PORT, REQUIRED_SCHEME, PartnerRefusal

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 15.0  # each wait: to connect, to send, for the next bytes
TOTAL_SECONDS = 30.0    # the whole call
MAX_RESPONSE_BYTES = 1_000_000
USER_AGENT = "AutomatosPartnerTools/1.0"
FIRST_REDIRECT, AFTER_REDIRECTS = 300, 400
FIRST_SERVER_ERROR = 500
_IDENTITY_ENCODINGS = ("", "identity")
_GZIP_ENCODINGS = ("gzip", "x-gzip")
_DEFLATE_ENCODING = "deflate"
_SUPPORTED_ENCODINGS = frozenset((*_IDENTITY_ENCODINGS, *_GZIP_ENCODINGS, _DEFLATE_ENCODING))

HOST_REFUSED = "partner_host_refused"
REDIRECT_REFUSED = "partner_redirect_refused"
RESPONSE_TOO_LARGE = "partner_response_too_large"
UNREADABLE = "partner_unreadable_response"
TIMED_OUT = "partner_timed_out"
UNREACHABLE = "partner_unreachable"


@dataclass(frozen=True)
class Answer:
    """The partner's answer, within the byte cap."""

    status_code: int
    body: bytes


def _async_client(**kwargs: Any) -> httpx.AsyncClient:
    """The HTTP client factory (tests route it into an ``httpx.MockTransport``)."""
    return httpx.AsyncClient(**kwargs)


async def _read_capped(response: httpx.Response, max_bytes: int) -> Tuple[bytes, bool]:
    """The body up to ``max_bytes``, and whether there was more."""
    chunks: List[bytes] = []
    received = 0
    async for chunk in response.aiter_bytes():
        received += len(chunk)
        if received > max_bytes:
            return b"".join(chunks), True
        chunks.append(chunk)
    return b"".join(chunks), False


def _make_decompressor(encoding: str, *, raw_deflate: bool = False) -> Any:
    """Bounded streaming zlib decompressor for gzip or deflate (zlib-wrapped or raw)."""
    if encoding in _GZIP_ENCODINGS:
        return zlib.decompressobj(16 + zlib.MAX_WBITS)
    return zlib.decompressobj(-zlib.MAX_WBITS if raw_deflate else zlib.MAX_WBITS)


def _decompress_chunk(
    decompressor: Any, encoding: str, data: bytes, remaining: int,
) -> Tuple[Any, List[bytes], int, bool]:
    """Decompress one wire chunk (including multi-member gzip) under ``remaining`` bytes."""
    parts: List[bytes] = []
    produced = 0
    pending = data
    while pending:
        if decompressor.eof:
            if encoding not in _GZIP_ENCODINGS:
                raise zlib.error("trailing data after deflate stream")
            decompressor = _make_decompressor(encoding)
        budget = remaining - produced + 1
        out = decompressor.decompress(pending, budget)
        produced += len(out)
        if produced > remaining:
            return decompressor, parts, produced, True
        if out:
            parts.append(out)
        if decompressor.eof:
            pending = decompressor.unused_data
            if pending and encoding not in _GZIP_ENCODINGS:
                raise zlib.error("trailing data after deflate stream")
        else:
            pending = decompressor.unconsumed_tail
    return decompressor, parts, produced, False


def _decode_wire_chunk(
    decompressor: Any, encoding: str, raw: bytes, remaining: int, raw_probe: Optional[bytearray],
) -> Tuple[Any, List[bytes], int, bool]:
    """Decompress one wire chunk, falling back to raw deflate before output is emitted."""
    try:
        return _decompress_chunk(decompressor, encoding, raw, remaining)
    except zlib.error:
        if encoding != _DEFLATE_ENCODING or raw_probe is None:
            raise
        raw_decomp = _make_decompressor(encoding, raw_deflate=True)
        return _decompress_chunk(raw_decomp, encoding, bytes(raw_probe), remaining)


def _finalize_decompression(
    decompressor: Any, chunks: List[bytes], produced: int, max_bytes: int, status: int,
) -> Tuple[bytes, bool]:
    """Flush remaining decompressed bytes and verify stream EOF."""
    tail = decompressor.flush()
    if produced + len(tail) > max_bytes:
        return b"", True
    if tail:
        chunks.append(tail)
    if not decompressor.eof:
        raise PartnerRefusal(UNREADABLE, "The partner sent a truncated compressed answer.", status)
    return b"".join(chunks), False


async def _read_compressed_capped(
    response: httpx.Response, encoding: str, max_bytes: int, status: int,
) -> Tuple[bytes, bool]:
    """Stream-decompress ``gzip`` or ``deflate`` from raw wire bytes under a strict byte ceiling."""
    decompressor = _make_decompressor(encoding)
    chunks: List[bytes] = []
    wire_received = 0
    produced = 0
    raw_probe: Optional[bytearray] = bytearray() if encoding == _DEFLATE_ENCODING else None
    try:
        async for raw in response.aiter_raw():
            if not raw:
                continue
            wire_received += len(raw)
            if wire_received > max_bytes:
                return b"", True
            if raw_probe is not None:
                raw_probe.extend(raw)
            decompressor, parts, delta, overflow = _decode_wire_chunk(
                decompressor, encoding, raw, max_bytes - produced, raw_probe,
            )
            if overflow:
                return b"", True
            if delta > 0 or (raw_probe is not None and len(raw_probe) >= 2):
                raw_probe = None
            produced += delta
            chunks.extend(parts)
        if wire_received == 0:
            return b"", False
        return _finalize_decompression(decompressor, chunks, produced, max_bytes, status)
    except zlib.error:
        raise PartnerRefusal(
            UNREADABLE, "The partner sent a compressed answer that could not be decoded.", status,
        ) from None


async def _answer(response: httpx.Response) -> Answer:
    status = response.status_code
    if FIRST_REDIRECT <= status < AFTER_REDIRECTS:
        raise PartnerRefusal(REDIRECT_REFUSED, "The partner answered with a redirect, which partner tools "
                                               "never follow.", status)
    encoding = (response.headers.get("content-encoding") or "").strip().lower()
    if encoding not in _SUPPORTED_ENCODINGS:
        raise PartnerRefusal(UNREADABLE, "The partner sent an unsupported compressed answer.", status)
    if encoding in _IDENTITY_ENCODINGS or response.is_stream_consumed:
        body, more = await _read_capped(response, MAX_RESPONSE_BYTES)
    else:
        body, more = await _read_compressed_capped(response, encoding, MAX_RESPONSE_BYTES, status)
    if more:
        raise PartnerRefusal(RESPONSE_TOO_LARGE, f"The partner's answer is larger than {MAX_RESPONSE_BYTES} bytes, "
                                                 "so it was not read.", status)
    return Answer(status, body)


def _sent_headers(target: OutboundTarget, headers: Mapping[str, str]) -> Dict[str, str]:
    """What the request carries: the client's own headers, then the key's. On a port other than
    443 the ``Host`` names the port too (the outbound seam's own ``Host`` is the name alone)."""
    own = {"User-Agent": USER_AGENT, "Accept": "application/json", "Accept-Encoding": "gzip, deflate, identity"}
    host = {} if target.port == HTTPS_PORT else {"Host": f"{target.host}:{target.port}"}
    return {**own, **host, **headers}


@asynccontextmanager
async def _refusing(host: str, deadline: float, status: Optional[int] = None) -> AsyncIterator[None]:
    """Stop at ``deadline``, and turn a failed exchange into a refusal. ``status`` is the partner's
    answer once it is known: a write it accepted stays accepted when the body then breaks off. A
    server error that breaks off does not say whether the write was done, so its refusal names the
    status in words only and carries none, which the caller reads as an end nobody knows."""
    settled = status if status is not None and status < FIRST_SERVER_ERROR else None
    try:
        async with asyncio.timeout_at(deadline):
            yield
    except (TimeoutError, httpx.TimeoutException):
        said = ("The partner did not answer in time." if status is None else
                f"The partner answered HTTP {status}, but the rest of its answer did not arrive in time.")
        raise PartnerRefusal(TIMED_OUT, said, settled) from None
    except httpx.DecodingError:
        raise PartnerRefusal(UNREADABLE, "The partner sent a compressed answer that could not be decoded.",
                             settled) from None
    except httpx.HTTPError as failed:
        logger.warning("[partner-tools] request to %s failed: %s", host, type(failed).__name__)
        said = ("The partner could not be reached." if status is None else
                f"The partner answered HTTP {status}, but the connection broke off before the rest arrived.")
        raise PartnerRefusal(UNREACHABLE, said, settled) from None


async def _send(
    method: str,
    url: str,
    target: OutboundTarget,
    headers: Mapping[str, str],
    json_body: Optional[Mapping[str, Any]] = None,
) -> Answer:
    req_kwargs: Dict[str, Any] = {"headers": dict(headers)}
    if json_body is not None:
        req_kwargs["json"] = dict(json_body)
    deadline = asyncio.get_running_loop().time() + TOTAL_SECONDS
    async with _async_client(follow_redirects=False, verify=True, trust_env=False,
                             timeout=httpx.Timeout(TIMEOUT_SECONDS)) as client:
        async with _refusing(target.host, deadline):
            response = await client.send(build_pinned_request(client, method, url, target, **req_kwargs),
                                         stream=True)
        async with _refusing(target.host, deadline, response.status_code):
            try:
                return await _answer(response)
            finally:
                await response.aclose()


async def request(
    method: str,
    url: str,
    headers: Mapping[str, str],
    *,
    json_body: Optional[Mapping[str, Any]] = None,
) -> Answer:
    """Send a DNS-pinned HTTPS request (GET/POST/PUT/PATCH/DELETE) for a partner pack."""
    target = await resolve_outbound_async(url, purpose="partner", enforce_switch=False)
    if not target.ok or target.scheme != REQUIRED_SCHEME:
        logger.warning("[partner-tools] address refused: %s", target.reason if not target.ok else "not https")
        raise PartnerRefusal(HOST_REFUSED, "The partner's address was refused: it must be a public https host.")
    return await _send(method, url, target, _sent_headers(target, headers), json_body=json_body)


async def get(url: str, headers: Mapping[str, str]) -> Answer:
    """GET ``url`` with ``headers`` (the key among them), or raise :class:`PartnerRefusal`."""
    return await request("GET", url, headers)


__all__ = ["Answer", "HOST_REFUSED", "MAX_RESPONSE_BYTES", "REDIRECT_REFUSED", "RESPONSE_TOO_LARGE", "TIMED_OUT",
           "TOTAL_SECONDS", "UNREACHABLE", "UNREADABLE", "get", "request"]
