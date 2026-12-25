"""Smart-HTTP ``git-receive-pack`` pkt-line parser and ref-advertisement filter (PRD-296 S1.1).

Safety invariants:
- Streaming gzip decompression with strict output byte cap and ratio guard.
- Parses every pkt-line up to flush-pkt ``0000`` BEFORE upstream is contacted.
- Accepts optional ``shallow <40-hex-oid>`` lines before ref-update commands so
  ``--depth 1`` clones can push cleanly.
- Refuses any ref outside ``refs/heads/<allowed_branch_prefix>*``, unconditionally refuses
  ``refs/tags/*``, ``refs/notes/*``, ``main``, ``master``, and deletes (unless enabled).
- Returns the exact inspected decoded bytes so the proxy forwards what it parsed.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from typing import List, Optional, Tuple

ZERO_OID = "0" * 40
DEFAULT_MAX_HEADER_BYTES = 64 * 1024
DEFAULT_MAX_BODY_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_GZIP_RATIO = 100
_HEX_40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX_4_RE = re.compile(r"^[0-9a-fA-F]{4}$")
_FORBIDDEN_REF_CHARS = re.compile(r"[\x00-\x20\x7f~^:?*\[\\]")


class PktLineError(ValueError):
    """Raised on malformed, oversized, or truncated Smart-HTTP pkt-line framing."""


class PayloadTooLargeError(ValueError):
    """Raised when a packfile or decompressed request exceeds configured byte caps."""


class RefUpdateViolation(PermissionError):
    """Raised when any ref update in a push violates branch-prefix or delete rules."""

    def __init__(self, reason: str, *, refname: str, old_oid: str, new_oid: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.refname = refname
        self.old_oid = old_oid
        self.new_oid = new_oid


@dataclass(frozen=True)
class RefUpdate:
    old_oid: str
    new_oid: str
    refname: str


@dataclass(frozen=True)
class InspectedReceivePack:
    shallow_oids: Tuple[str, ...]
    updates: Tuple[RefUpdate, ...]
    decoded_body: bytes


def _decompress_gzip_capped(raw_body: bytes, *, max_bytes: int, max_ratio: int) -> bytes:
    """Stream-decompress gzip bytes while enforcing byte and compression-ratio caps."""
    decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
    chunks: List[bytes] = []
    total = 0
    ratio_limit = max(len(raw_body), 1024) * max_ratio
    view = memoryview(raw_body)
    for offset in range(0, len(raw_body), 65536):
        piece = decompressor.decompress(view[offset : offset + 65536], max_bytes - total + 1)
        total += len(piece)
        if total > max_bytes or decompressor.unconsumed_tail:
            raise PayloadTooLargeError(f"Decompressed Git packfile exceeds {max_bytes} byte limit.")
        if total > ratio_limit:
            raise PayloadTooLargeError("Compressed Git packfile exceeded safe decompression ratio.")
        chunks.append(piece)
    tail = decompressor.flush(max_bytes - total + 1)
    if total + len(tail) > max_bytes or not decompressor.eof:
        raise PayloadTooLargeError("Invalid or oversized gzip Git packfile.")
    chunks.append(tail)
    return b"".join(chunks)


def decompress_body_capped(
    raw_body: bytes,
    content_encoding: Optional[str],
    *,
    max_bytes: int = DEFAULT_MAX_BODY_BYTES,
    max_ratio: int = DEFAULT_MAX_GZIP_RATIO,
) -> bytes:
    """Decode optional ``gzip`` body with strict byte cap and zip-bomb ratio guard."""
    encoding = (content_encoding or "").strip().lower()
    if len(raw_body) > max_bytes:
        raise PayloadTooLargeError(f"Git packfile exceeds {max_bytes} byte limit.")
    if not encoding or encoding == "identity":
        return raw_body
    if encoding != "gzip":
        raise PktLineError(f"Unsupported Content-Encoding '{encoding}' on git-receive-pack.")
    try:
        return _decompress_gzip_capped(raw_body, max_bytes=max_bytes, max_ratio=max_ratio)
    except zlib.error as exc:
        raise PktLineError(f"Invalid gzip payload in git-receive-pack: {exc}") from exc


def _read_header_packets(body: bytes, *, max_header_bytes: int) -> List[bytes]:
    """Read pkt-lines up to the first flush-pkt ``0000`` within ``max_header_bytes``."""
    packets: List[bytes] = []
    offset = 0
    limit = min(len(body), max_header_bytes)
    while offset < limit:
        if offset + 4 > limit:
            raise PktLineError("Truncated pkt-line length prefix.")
        raw_len = body[offset : offset + 4].decode("ascii", errors="replace")
        if not _HEX_4_RE.match(raw_len):
            raise PktLineError(f"Invalid pkt-line hex length: {raw_len!r}")
        pkt_len = int(raw_len, 16)
        if pkt_len == 0:
            return packets
        if pkt_len < 4:
            raise PktLineError(f"Unexpected special pkt-line control marker: {raw_len}")
        if offset + pkt_len > limit:
            raise PktLineError("Truncated or oversized pkt-line header exceeding cap.")
        packets.append(body[offset + 4 : offset + pkt_len])
        offset += pkt_len
    raise PktLineError("Missing flush-pkt (0000) terminator in git-receive-pack header.")


def _validate_refname_syntax(refname: str) -> str:
    if (
        not refname
        or ".." in refname
        or "//" in refname
        or "@{" in refname
        or refname.endswith("/")
        or refname.endswith(".lock")
        or _FORBIDDEN_REF_CHARS.search(refname)
    ):
        raise PktLineError(f"Malformed refname in git-receive-pack: {refname!r}")
    return refname


def _parse_command_packet(payload: bytes, *, is_first_command: bool) -> RefUpdate:
    head = payload.split(b"\x00", 1)[0] if is_first_command else payload
    if b"\x00" in head:
        raise PktLineError("Unexpected NUL byte in git-receive-pack ref command.")
    try:
        line = head.rstrip(b"\n").decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PktLineError("Non-UTF8 ref update command.") from exc
    parts = line.split(" ")
    if len(parts) != 3:
        raise PktLineError("Expected '<old-oid> <new-oid> <refname>' in git-receive-pack.")
    old_oid, new_oid, refname = parts
    if not (_HEX_40_RE.match(old_oid) and _HEX_40_RE.match(new_oid)):
        raise PktLineError("Invalid 40-hex Git object ID in ref update.")
    return RefUpdate(old_oid=old_oid, new_oid=new_oid, refname=_validate_refname_syntax(refname))


def _is_exact_branch_lock(allowed_branch_prefix: str) -> bool:
    return bool(allowed_branch_prefix) and not allowed_branch_prefix.endswith(("-", "/"))


def _check_ref_update(update: RefUpdate, *, allowed_branch_prefix: str, allow_delete: bool) -> None:
    if not allowed_branch_prefix.startswith("automatos/task-"):
        raise RefUpdateViolation(
            f"Push to '{update.refname}' refused: grant branch scope '{allowed_branch_prefix}' is not under 'automatos/task-'.",
            refname=update.refname,
            old_oid=update.old_oid,
            new_oid=update.new_oid,
        )
    expected = f"refs/heads/{allowed_branch_prefix}"
    if _is_exact_branch_lock(allowed_branch_prefix):
        if update.refname != expected:
            raise RefUpdateViolation(
                f"Push to '{update.refname}' refused: only exact branch '{expected}' is permitted.",
                refname=update.refname,
                old_oid=update.old_oid,
                new_oid=update.new_oid,
            )
    elif not update.refname.startswith(expected) or len(update.refname) <= len(expected):
        raise RefUpdateViolation(
            f"Push to '{update.refname}' refused: only '{expected}*' branches are permitted.",
            refname=update.refname,
            old_oid=update.old_oid,
            new_oid=update.new_oid,
        )
    if update.new_oid == ZERO_OID and not allow_delete:
        raise RefUpdateViolation(
            f"Deleting branch '{update.refname}' is refused by this Git grant.",
            refname=update.refname,
            old_oid=update.old_oid,
            new_oid=update.new_oid,
        )


def parse_and_validate_receive_pack(
    raw_body: bytes,
    *,
    allowed_branch_prefix: str,
    allow_delete: bool = False,
    content_encoding: Optional[str] = None,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
) -> InspectedReceivePack:
    """Decompress, parse, and authorize every ref update in a ``git-receive-pack`` POST."""
    decoded = decompress_body_capped(raw_body, content_encoding, max_bytes=max_body_bytes)
    packets = _read_header_packets(decoded, max_header_bytes=max_header_bytes)
    shallow_oids: List[str] = []
    updates: List[RefUpdate] = []
    for pkt in packets:
        if pkt.startswith(b"shallow "):
            if updates:
                raise PktLineError("Unexpected 'shallow' line after ref-update commands.")
            oid = pkt[len(b"shallow ") :].rstrip(b"\n").decode("ascii", errors="replace")
            if not _HEX_40_RE.match(oid):
                raise PktLineError("Invalid OID in 'shallow' pkt-line.")
            shallow_oids.append(oid)
            continue
        update = _parse_command_packet(pkt, is_first_command=len(updates) == 0)
        updates.append(update)
    if not updates:
        raise PktLineError("git-receive-pack contained no ref-update commands.")
    for update in updates:
        _check_ref_update(update, allowed_branch_prefix=allowed_branch_prefix, allow_delete=allow_delete)
    return InspectedReceivePack(
        shallow_oids=tuple(shallow_oids),
        updates=tuple(updates),
        decoded_body=decoded,
    )


def _encode_pkt(payload: bytes) -> bytes:
    return f"{len(payload) + 4:04x}".encode("ascii") + payload


def _should_advertise_ref(refname: str, allowed_branch_prefix: str) -> bool:
    if refname in ("HEAD", "refs/heads/main", "refs/heads/master", "capabilities^{}"):
        return True
    expected = f"refs/heads/{allowed_branch_prefix}"
    if _is_exact_branch_lock(allowed_branch_prefix):
        return refname == expected
    return refname.startswith(expected)


def filter_receive_pack_refs(raw_adv: bytes, *, allowed_branch_prefix: str) -> bytes:
    """Filter ``info/refs?service=git-receive-pack`` to default branches + task prefix."""
    offset = 0
    out: List[bytes] = []
    saved_caps: Optional[bytes] = None
    kept_any_ref = False
    while offset + 4 <= len(raw_adv):
        raw_len = raw_adv[offset : offset + 4].decode("ascii", errors="replace")
        if not _HEX_4_RE.match(raw_len):
            return raw_adv
        pkt_len = int(raw_len, 16)
        if pkt_len == 0:
            if saved_caps is not None and not kept_any_ref:
                out.append(_encode_pkt(f"{ZERO_OID} capabilities^{{}}\x00".encode("utf-8") + saved_caps))
            out.append(b"0000")
            offset += 4
            continue
        if pkt_len < 4 or offset + pkt_len > len(raw_adv):
            return raw_adv
        payload = raw_adv[offset + 4 : offset + pkt_len]
        offset += pkt_len
        if payload.startswith(b"# service="):
            out.append(_encode_pkt(payload))
            continue
        ref_part, sep, caps = payload.partition(b"\x00")
        if sep:
            saved_caps = caps
        tokens = ref_part.rstrip(b"\n").decode("utf-8", errors="replace").split(" ", 1)
        if len(tokens) == 2 and _should_advertise_ref(tokens[1], allowed_branch_prefix):
            if not kept_any_ref and saved_caps is not None:
                out.append(_encode_pkt(ref_part.rstrip(b"\n") + b"\x00" + saved_caps))
            else:
                out.append(_encode_pkt(ref_part if ref_part.endswith(b"\n") else ref_part + b"\n"))
            kept_any_ref = True
    return b"".join(out)
