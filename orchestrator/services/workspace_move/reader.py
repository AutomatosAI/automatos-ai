"""PRD-273 US-273-05 — safe, streaming reader and validator for ``.automatos-workspace`` files.

Validates a workspace archive before any write occurs (§5.4 step 1):
* Zip integrity, no duplicate entries, no path traversal (``..``), no absolute paths, no
  backslashes, no symlinks, and only known entry paths (``refs/`` allow-listed to ``REFERENCES``).
* ``manifest.json`` format ``automatos.workspace/v1``, valid UUID ``source.workspace_id``, strict
  integer counts, and Alembic schema compatibility (target head >= file head).
* Only allow-listed ``MOVED`` tables and non-secret columns (``table_map.TABLE_RULES``).
* Optional passphrase verification: sealed entries MUST be ``ZIP_STORED`` within ciphertext caps,
  and their AES-256-GCM tag + EOF CRC are authenticated in a constant-memory pass BEFORE any
  byte is inflated or parsed.
* Uncompressed per-part and total size caps (zip-bomb safe), per-table row caps, exact SHA-256 /
  byte-length / row-count verification (and ``files/<sha256>`` digest cross-check), JSON object
  check on ``workspace.json`` / ``auto.json``, and bundle schema + type validation (§5.6).
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import stat
import zipfile
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterator, List, Mapping, Optional, Tuple
from uuid import UUID

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from sqlalchemy.orm import Session

from config import config
from services.marketplace_bundles.errors import BundleError
from services.marketplace_bundles.validate import validate_bundle
from services.workspace_move.bundles import AGENTS_PART, AGENT_TYPE, PLAYBOOKS_PART, PLAYBOOK_TYPE
from services.workspace_move.crypto import FileKey, NONCE_BYTES, TAG_BYTES, WrongPassphrase, key_from_manifest
from services.workspace_move.files import FILES_INDEX, FILES_PREFIX
from services.workspace_move.manifest import AUTO_PART, FORMAT, ROW_LIMIT_SETTING, SQL_PREFIX, WORKSPACE_PART
from services.workspace_move.memory import DURABLE_PART, FIELD_PART
from services.workspace_move.refs import REFERENCES, REFS_PREFIX
from services.workspace_move.rules import CATEGORIES, looks_secret
from services.workspace_move.schema import alembic_head
from services.workspace_move.table_map import TABLE_RULES
from services.workspace_move.writer import MANIFEST_NAME

MEGABYTE = 1024 * 1024
CHUNK_BYTES = 256 * 1024
MAX_MANIFEST_BYTES = 16 * MEGABYTE
MAX_JSON_OBJECT_BYTES = MAX_MANIFEST_BYTES
MAX_REF_PART_BYTES = 16 * MEGABYTE
MAX_REF_ROWS = 50_000
MAX_JSON_LINE_BYTES = 32 * MEGABYTE
MAX_INFLATE_RATIO = 100
MIN_RATIO_FLOOR_BYTES = 16 * MEGABYTE
# Deflate worst-case expansion is ~0.1% + header/trailer; allow generous framing overhead on ciphertext.
_SEALED_OVERHEAD = NONCE_BYTES + TAG_BYTES + 1024 * 1024
_IDENT = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_STATIC_PARTS = frozenset({
    WORKSPACE_PART, AUTO_PART, AGENTS_PART, PLAYBOOKS_PART, DURABLE_PART, FIELD_PART, FILES_INDEX,
})
_JSON_OBJECT_PARTS = frozenset({WORKSPACE_PART, AUTO_PART})
_BUNDLE_TYPES = {AGENTS_PART: AGENT_TYPE, PLAYBOOKS_PART: PLAYBOOK_TYPE}
_ALLOWED_REF_TABLES = frozenset(ref.target for ref in REFERENCES)
_ALEMBIC_VERSIONS_DIR = Path(__file__).resolve().parents[2] / "alembic" / "versions"


class ImportValidationError(ValueError):
    """The workspace file failed validation before any write happened."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class PassphraseRequired(ImportValidationError):
    """The workspace file is encrypted and requires a passphrase to read."""

    def __init__(self) -> None:
        super().__init__("passphrase_required", "This workspace file is encrypted. Enter its passphrase to continue.")


@dataclass(frozen=True)
class ValidatedArchive:
    """Result of validating a workspace archive."""

    manifest: Dict[str, Any]
    encrypted: bool
    key: Optional[FileKey]
    categories: Tuple[str, ...]
    parts_verified: bool


def _extract_assign(node: ast.AST) -> Tuple[Optional[str], Any]:
    if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
        return None, None
    name = node.targets[0].id
    if name not in ("revision", "down_revision"):
        return None, None
    try:
        return name, ast.literal_eval(node.value)
    except ValueError:
        return None, None


def _parse_revision_file(path: Path) -> Tuple[Optional[str], Tuple[str, ...]]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return None, ()
    rev: Optional[str] = None
    down: Any = None
    for node in tree.body:
        name, val = _extract_assign(node)
        if name == "revision" and isinstance(val, str):
            rev = val
        elif name == "down_revision":
            down = val
    if isinstance(down, (list, tuple)):
        return rev, tuple(str(p) for p in down if p)
    return rev, ((down,) if isinstance(down, str) and down else ())


@lru_cache(maxsize=1)
def _alembic_graph() -> Mapping[str, Tuple[str, ...]]:
    """Map every Alembic revision in ``alembic/versions`` to its parent revision tuple."""
    if not _ALEMBIC_VERSIONS_DIR.is_dir():
        return {}
    graph: Dict[str, Tuple[str, ...]] = {}
    for path in _ALEMBIC_VERSIONS_DIR.glob("*.py"):
        rev, parents = _parse_revision_file(path)
        if rev:
            graph[rev] = parents
    return graph


def _codebase_heads() -> Tuple[str, ...]:
    graph = _alembic_graph()
    parents = {p for ps in graph.values() for p in ps}
    return tuple(sorted(set(graph) - parents))


def _ancestors(revisions: Tuple[str, ...]) -> FrozenSet[str]:
    graph = _alembic_graph()
    seen: set[str] = set()
    stack = list(revisions)
    while stack:
        current = stack.pop()
        if current not in seen:
            seen.add(current)
            stack.extend(graph.get(current, ()))
    return frozenset(seen)


def _split_revs(head: Optional[str]) -> Tuple[str, ...]:
    if not head:
        return ()
    return tuple(part.strip() for part in str(head).split(",") if part.strip())


def check_alembic_compatible(
    db: Optional[Session], file_head: Optional[str], *, target_head: Optional[str] = None,
) -> None:
    """Refuse files exported from a newer Alembic revision than this install (§5.4 step 1)."""
    file_revs = _split_revs(file_head)
    if not file_revs:
        return
    resolved_target = target_head if target_head is not None else (alembic_head(db) if db is not None else None)
    target_revs = _split_revs(resolved_target) or _codebase_heads()
    missing = [rev for rev in file_revs if rev not in _ancestors(target_revs)]
    if missing:
        raise ImportValidationError(
            "newer_schema",
            f"This file comes from a newer Automatos schema ({', '.join(missing)}). Update this install first.",
        )


def _is_known_entry_path(name: str, parts: List[str]) -> bool:
    if name == MANIFEST_NAME or name in _STATIC_PARTS:
        return True
    if len(parts) != 2:
        return False
    if name.startswith(SQL_PREFIX) and name.endswith(".jsonl"):
        return bool(_IDENT.fullmatch(name[len(SQL_PREFIX):-len(".jsonl")]))
    if name.startswith(REFS_PREFIX) and name.endswith(".jsonl"):
        return name[len(REFS_PREFIX):-len(".jsonl")] in _ALLOWED_REF_TABLES
    if name.startswith(FILES_PREFIX):
        return bool(_SHA256.fullmatch(name[len(FILES_PREFIX):]))
    return False


def _check_entry_name(info: zipfile.ZipInfo) -> None:
    """Refuse zip-slip paths, absolute paths, backslashes, null bytes, symlinks, and unknown parts."""
    name = info.filename
    bad_chars = not name or "\x00" in name or "\\" in name or name.startswith("/") or name.endswith("/")
    parts = name.split("/") if name else []
    if bad_chars or ":" in parts[0] or any(seg in ("", ".", "..") for seg in parts):
        raise ImportValidationError("unsafe_entry", f"Unsafe archive entry name: {name!r}")
    mode = info.external_attr >> 16
    if mode and stat.S_ISLNK(mode):
        raise ImportValidationError("unsafe_entry", f"Archive entry may not be a symlink: {name!r}")
    if not _is_known_entry_path(name, parts):
        raise ImportValidationError("unknown_entry", f"Unexpected entry in workspace file: {name!r}")


def _read_bounded_plain(zf: zipfile.ZipFile, name: str, max_bytes: int) -> bytes:
    """Read an unencrypted zip entry while enforcing ``max_bytes`` against zip bombs."""
    chunks: List[bytes] = []
    total = 0
    with zf.open(name, "r") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
            total += len(chunk)
            if total > max_bytes:
                raise ImportValidationError("oversize_part", f"Entry {name!r} exceeds the size limit.")
            chunks.append(chunk)
    return b"".join(chunks)


def _authenticate_sealed_entry(zf: zipfile.ZipFile, info: zipfile.ZipInfo, key: FileKey, max_bytes: int) -> None:
    """Verify AES-256-GCM authentication tag, storage method, ciphertext cap, and exact EOF before
    any byte of ``info`` is ever decompressed or parsed."""
    if info.compress_type != zipfile.ZIP_STORED:
        raise ImportValidationError("invalid_encryption", f"Sealed entry {info.filename!r} must be stored uncompressed.")
    if info.file_size < NONCE_BYTES + TAG_BYTES:
        raise WrongPassphrase("The entry is too short to be sealed.")
    if info.file_size > max_bytes + _SEALED_OVERHEAD:
        raise ImportValidationError("oversize_part", f"Sealed entry {info.filename!r} exceeds the size limit.")

    body_left = info.file_size - NONCE_BYTES - TAG_BYTES
    with zf.open(info, "r") as stream:
        nonce = stream.read(NONCE_BYTES)
        if len(nonce) != NONCE_BYTES:
            raise WrongPassphrase("The entry header is truncated.")
        decryptor = Cipher(algorithms.AES(key.key), modes.GCM(nonce)).decryptor()
        decryptor.authenticate_additional_data(info.filename.encode("utf-8"))
        while body_left > 0:
            raw = stream.read(min(CHUNK_BYTES, body_left))
            if not raw:
                raise WrongPassphrase("The sealed entry is truncated.")
            body_left -= len(raw)
            decryptor.update(raw)
        tag = stream.read(TAG_BYTES)
        if len(tag) != TAG_BYTES or stream.read(1) != b"":
            raise WrongPassphrase("The sealed entry framing is invalid.")
        try:
            decryptor.finalize_with_tag(tag)
        except InvalidTag as bad:
            raise WrongPassphrase("The entry does not open with this passphrase.") from bad


def _inflate_bounded(inflater: Any, data: bytes, total: int, max_bytes: int, name: str) -> Iterator[bytes]:
    pending = data
    running = total
    while pending:
        out = inflater.decompress(pending, CHUNK_BYTES)
        if out:
            running += len(out)
            if running > max_bytes:
                raise ImportValidationError("oversize_part", f"Entry {name!r} exceeds the size limit.")
            yield out
        pending = inflater.unconsumed_tail


def _flush_inflater(inflater: Any, total: int, max_bytes: int, name: str) -> Iterator[bytes]:
    flushed = inflater.flush(CHUNK_BYTES)
    while flushed:
        total += len(flushed)
        if total > max_bytes:
            raise ImportValidationError("oversize_part", f"Entry {name!r} exceeds the size limit.")
        yield flushed
        flushed = inflater.flush(CHUNK_BYTES) if inflater.unconsumed_tail else b""


def _iter_sealed_chunks(zf: zipfile.ZipFile, info: zipfile.ZipInfo, key: FileKey, max_bytes: int) -> Iterator[bytes]:
    """Authenticate ``info`` first, then stream-decrypt and inflate with bounded memory."""
    _authenticate_sealed_entry(zf, info, key, max_bytes)
    name = info.filename
    body_left = info.file_size - NONCE_BYTES - TAG_BYTES
    total = 0
    with zf.open(info, "r") as stream:
        nonce = stream.read(NONCE_BYTES)
        decryptor = Cipher(algorithms.AES(key.key), modes.GCM(nonce)).decryptor()
        decryptor.authenticate_additional_data(name.encode("utf-8"))
        inflater = zlib.decompressobj()
        try:
            while body_left > 0:
                raw = stream.read(min(CHUNK_BYTES, body_left))
                body_left -= len(raw)
                for piece in _inflate_bounded(inflater, decryptor.update(raw), total, max_bytes, name):
                    total += len(piece)
                    yield piece
            tail = decryptor.finalize_with_tag(stream.read(TAG_BYTES))
            for piece in _inflate_bounded(inflater, tail, total, max_bytes, name):
                total += len(piece)
                yield piece
            yield from _flush_inflater(inflater, total, max_bytes, name)
        except InvalidTag as bad:
            raise WrongPassphrase("The entry does not open with this passphrase.") from bad
        except zlib.error as bad:
            raise ImportValidationError("corrupt_part", f"Entry {name!r} could not be decompressed.") from bad


def iter_entry_chunks(zf: zipfile.ZipFile, name: str, key: Optional[FileKey], *, max_bytes: int) -> Iterator[bytes]:
    """Stream plaintext chunks of ``name`` with bounded size caps and authenticate-before-inflate."""
    info = zf.getinfo(name)
    if key is not None:
        yield from _iter_sealed_chunks(zf, info, key, max_bytes)
        return
    total = 0
    with zf.open(info, "r") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
            total += len(chunk)
            if total > max_bytes:
                raise ImportValidationError("oversize_part", f"Entry {name!r} exceeds the size limit.")
            yield chunk


def _iter_lines_from_chunks(chunks: Iterator[bytes], name: str) -> Iterator[bytes]:
    buf = bytearray()
    for chunk in chunks:
        buf.extend(chunk)
        while True:
            nl = buf.find(b"\n")
            if nl < 0:
                if len(buf) > MAX_JSON_LINE_BYTES:
                    raise ImportValidationError("oversize_line", f"A line in {name!r} exceeds the line cap.")
                break
            raw_line = bytes(buf[:nl])
            del buf[:nl + 1]
            if raw_line:
                yield raw_line
    if buf:
        yield bytes(buf)


def iter_jsonl_rows(
    zf: zipfile.ZipFile, name: str, key: Optional[FileKey], *, max_bytes: int, max_rows: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream parsed JSON objects from a ``.jsonl`` entry with bounded line and row caps."""
    count = 0
    for raw_line in _iter_lines_from_chunks(iter_entry_chunks(zf, name, key, max_bytes=max_bytes), name):
        count += 1
        if max_rows is not None and count > max_rows:
            raise ImportValidationError("row_limit", f"Entry {name!r} exceeds the row limit ({max_rows}).")
        yield _parse_json_object(raw_line, name)


def _parse_json_object(raw: bytes, name: str) -> Dict[str, Any]:
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as bad:
        raise ImportValidationError("invalid_json", f"Entry {name!r} contains invalid JSON.") from bad
    if not isinstance(parsed, dict):
        raise ImportValidationError("invalid_json", f"Entry {name!r} must hold JSON objects.")
    return parsed


def read_json_entry(zf: zipfile.ZipFile, name: str, key: Optional[FileKey], *, max_bytes: int) -> Dict[str, Any]:
    """Read and parse a single JSON object entry (``workspace.json``, ``auto.json``)."""
    cap = min(max_bytes, MAX_JSON_OBJECT_BYTES) if name in _JSON_OBJECT_PARTS else max_bytes
    raw = b"".join(iter_entry_chunks(zf, name, key, max_bytes=cap))
    return _parse_json_object(raw, name)


def _strict_non_neg_int(value: Any, field: str, part: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ImportValidationError("invalid_manifest", f"Manifest field {field!r} for {part!r} must be a non-negative int.")
    return value


def _validate_manifest_structure(manifest: Any) -> Dict[str, Any]:
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise ImportValidationError("unsupported_format", f"Unsupported workspace file format (expected {FORMAT!r}).")
    source = manifest.get("source")
    if not isinstance(source, dict) or not source.get("workspace_id"):
        raise ImportValidationError("invalid_manifest", "manifest.json is missing source.workspace_id.")
    try:
        UUID(str(source["workspace_id"]))
    except ValueError as bad:
        raise ImportValidationError("invalid_manifest", "manifest.json source.workspace_id is not a valid UUID.") from bad
    cats = manifest.get("categories")
    if not isinstance(cats, list) or not all(isinstance(c, str) and c in CATEGORIES for c in cats):
        raise ImportValidationError("invalid_manifest", "manifest.json lists unknown or invalid categories.")
    if not isinstance(manifest.get("parts"), dict) or not isinstance(manifest.get("tables"), dict):
        raise ImportValidationError("invalid_manifest", "manifest.json is missing its parts or tables map.")
    return manifest


def _validate_table_columns(table: str, rule: Any, meta: Any) -> None:
    cols = meta.get("columns") if isinstance(meta, Mapping) else None
    if not isinstance(cols, Mapping):
        raise ImportValidationError("invalid_manifest", f"Table {table!r} has an invalid columns map.")
    for col in cols:
        if not isinstance(col, str) or not _IDENT.fullmatch(col):
            raise ImportValidationError("invalid_column", f"Invalid column name {col!r} in table {table!r}.")
        if col in rule.secret_columns or looks_secret(col):
            raise ImportValidationError("secret_column", f"Secret column {table}.{col} is not allowed in imports.")


def _validate_tables_allowlist(manifest: Mapping[str, Any], member_names: FrozenSet[str]) -> None:
    """Refuse any SQL table not allow-listed as MOVED, and any secret/invalid column."""
    for entry in (n for n in member_names if n.startswith(SQL_PREFIX)):
        table = entry[len(SQL_PREFIX):-len(".jsonl")]
        rule = TABLE_RULES.get(table)
        if rule is None or not rule.moved:
            raise ImportValidationError("unknown_table", f"Table {table!r} is not allowed in workspace imports.")
    for table, meta in manifest["tables"].items():
        rule = TABLE_RULES.get(table)
        if rule is None or not rule.moved:
            raise ImportValidationError("unknown_table", f"Table {table!r} is not allowed in workspace imports.")
        _validate_table_columns(table, rule, meta)
        if f"{SQL_PREFIX}{table}.jsonl" not in member_names:
            raise ImportValidationError("missing_part", f"Table part {SQL_PREFIX}{table}.jsonl is missing.")


def _check_table_row_columns(obj: Mapping[str, Any], name: str, table_rule: Any) -> None:
    for col in obj:
        if not _IDENT.fullmatch(col):
            raise ImportValidationError("invalid_column", f"Invalid column {col!r} in {name!r}.")
        if col in table_rule.secret_columns or looks_secret(col):
            raise ImportValidationError("secret_column", f"Secret column {table_rule.table}.{col} is refused.")


def _check_bundle_row(obj: Mapping[str, Any], name: str, expected_type: str) -> None:
    bundle = obj.get("bundle")
    try:
        validate_bundle(bundle)
    except BundleError as refused:
        raise ImportValidationError(
            "invalid_bundle", f"Bundle in {name!r} failed validation: {refused.code} ({refused.message})",
        ) from refused
    if bundle.get("type") != expected_type:
        raise ImportValidationError("invalid_bundle", f"Bundle type mismatch in {name!r}.")


def _check_jsonl_row(
    raw_line: bytes, name: str, row_num: int, max_rows: int, table_rule: Any,
    seen_file_keys: Optional[set[Tuple[str, str]]] = None,
) -> None:
    if name.startswith(REFS_PREFIX) and row_num > MAX_REF_ROWS:
        raise ImportValidationError("row_limit", f"Entry {name!r} exceeds the row limit ({MAX_REF_ROWS}).")
    if (table_rule is not None or name == FILES_INDEX) and row_num > max_rows:
        raise ImportValidationError(
            "row_limit", f"Entry {name!r} exceeds the row limit ({max_rows}). An operator can raise "
                         f"{ROW_LIMIT_SETTING} on this install to import it.",
        )
    obj = _parse_json_object(raw_line, name)
    if table_rule is not None:
        _check_table_row_columns(obj, name, table_rule)
    if seen_file_keys is not None:
        tbl, oid = obj.get("table"), obj.get("id")
        if isinstance(tbl, str) and oid is not None:
            key_pair = (tbl, str(oid))
            if key_pair in seen_file_keys:
                raise ImportValidationError("duplicate_file_index", f"Duplicate files/index.jsonl entry for {tbl}:{oid}.")
            seen_file_keys.add(key_pair)
    expected_bundle_type = _BUNDLE_TYPES.get(name)
    if expected_bundle_type is not None:
        _check_bundle_row(obj, name, expected_bundle_type)


def _consume_jsonl_chunk(
    buf: bytearray, chunk: bytes, name: str, actual_rows: int, max_rows: int, table_rule: Any,
    seen_file_keys: Optional[set[Tuple[str, str]]] = None,
) -> int:
    buf.extend(chunk)
    while True:
        nl = buf.find(b"\n")
        if nl < 0:
            if len(buf) > MAX_JSON_LINE_BYTES:
                raise ImportValidationError("oversize_line", f"A line in {name!r} exceeds the line cap.")
            return actual_rows
        raw_line = bytes(buf[:nl])
        del buf[:nl + 1]
        if raw_line:
            actual_rows += 1
            _check_jsonl_row(raw_line, name, actual_rows, max_rows, table_rule, seen_file_keys)


def _verify_part_totals(name: str, digest: str, actual_bytes: int, actual_rows: int,
                        expected_sha: str, expected_bytes: int, expected_rows: int) -> None:
    if actual_bytes != expected_bytes or digest != expected_sha:
        raise ImportValidationError("bad_hash", f"Integrity check failed for {name!r} (SHA-256 mismatch).")
    if name.startswith(FILES_PREFIX) and name != FILES_INDEX and name[len(FILES_PREFIX):] != digest:
        raise ImportValidationError("bad_hash", f"File entry name {name!r} does not match its content SHA-256.")
    if name.endswith(".jsonl") and actual_rows != expected_rows:
        raise ImportValidationError("row_count_mismatch", f"Entry {name!r} row count mismatch.")


def _part_byte_limit(name: str, max_part_bytes: int) -> int:
    if name.startswith(REFS_PREFIX):
        return min(max_part_bytes, MAX_REF_PART_BYTES)
    if name in _JSON_OBJECT_PARTS:
        return min(max_part_bytes, MAX_JSON_OBJECT_BYTES)
    return max_part_bytes


def _parse_part_record(name: str, record: Any, max_part_bytes: int) -> Tuple[str, int, int, int]:
    if not isinstance(record, Mapping):
        raise ImportValidationError("invalid_manifest", f"Invalid manifest record for {name!r}.")
    expected_sha = str(record.get("sha256") or "")
    expected_bytes = _strict_non_neg_int(record.get("bytes"), "bytes", name)
    expected_rows = _strict_non_neg_int(record.get("rows", 0), "rows", name)
    part_limit = _part_byte_limit(name, max_part_bytes)
    if expected_bytes > part_limit:
        raise ImportValidationError("oversize_part", f"Entry {name!r} exceeds the per-part size limit.")
    return expected_sha, expected_bytes, expected_rows, part_limit


def _finalize_part_buffers(
    name: str, line_buf: Optional[bytearray], json_buf: Optional[bytearray],
    actual_rows: int, max_rows: int, table_rule: Any, seen_file_keys: Optional[set[Tuple[str, str]]],
) -> int:
    if line_buf:
        actual_rows += 1
        _check_jsonl_row(bytes(line_buf), name, actual_rows, max_rows, table_rule, seen_file_keys)
    if json_buf is not None:
        _parse_json_object(bytes(json_buf), name)
    return actual_rows


def _verify_one_part(
    zf: zipfile.ZipFile, name: str, record: Any, key: Optional[FileKey],
    *, max_part_bytes: int, max_total_bytes: int, max_rows: int, total_so_far: int,
) -> int:
    expected_sha, expected_bytes, expected_rows, part_limit = _parse_part_record(name, record, max_part_bytes)
    table_rule = TABLE_RULES.get(name[len(SQL_PREFIX):-len(".jsonl")]) if name.startswith(SQL_PREFIX) else None
    seen_file_keys: Optional[set[Tuple[str, str]]] = set() if name == FILES_INDEX else None
    sha = hashlib.sha256()
    actual_bytes = 0
    actual_rows = 0
    json_buf = bytearray() if name in _JSON_OBJECT_PARTS else None
    line_buf = bytearray() if name.endswith(".jsonl") else None

    for chunk in iter_entry_chunks(zf, name, key, max_bytes=part_limit):
        actual_bytes += len(chunk)
        total_so_far += len(chunk)
        if total_so_far > max_total_bytes:
            raise ImportValidationError("oversize_archive", "The workspace file exceeds the total size limit.")
        sha.update(chunk)
        if json_buf is not None:
            json_buf.extend(chunk)
        elif line_buf is not None:
            actual_rows = _consume_jsonl_chunk(line_buf, chunk, name, actual_rows, max_rows, table_rule, seen_file_keys)

    actual_rows = _finalize_part_buffers(name, line_buf, json_buf, actual_rows, max_rows, table_rule, seen_file_keys)
    _verify_part_totals(name, sha.hexdigest(), actual_bytes, actual_rows, expected_sha, expected_bytes, expected_rows)
    return total_so_far


def _resolve_key(manifest: Mapping[str, Any], passphrase: Optional[str], require_passphrase: bool) -> Tuple[bool, Optional[FileKey]]:
    enc = manifest.get("encryption")
    if not (isinstance(enc, dict) and enc):
        return False, None
    if not passphrase:
        if require_passphrase:
            raise PassphraseRequired()
        return True, None
    try:
        return True, key_from_manifest(passphrase, enc)
    except WrongPassphrase:
        raise
    except (KeyError, TypeError, ValueError) as bad:
        raise ImportValidationError("invalid_encryption", str(bad)) from bad


def _check_manifest_entries(zf: zipfile.ZipFile) -> FrozenSet[str]:
    seen: set[str] = set()
    for info in zf.infolist():
        _check_entry_name(info)
        if info.filename in seen:
            raise ImportValidationError("duplicate_entry", f"Duplicate entry in archive: {info.filename!r}")
        seen.add(info.filename)
    if MANIFEST_NAME not in seen:
        raise ImportValidationError("missing_manifest", "Archive is missing manifest.json.")
    return frozenset(seen)


def _check_parts_parity(non_manifest: FrozenSet[str], declared: FrozenSet[str]) -> None:
    if non_manifest == declared:
        return
    extra = sorted(non_manifest - declared)
    if extra:
        raise ImportValidationError("undeclared_part", f"Archive contains undeclared part(s): {extra[:5]}")
    missing = sorted(declared - non_manifest)
    raise ImportValidationError("missing_part", f"Archive is missing declared part(s): {missing[:5]}")


@contextmanager
def open_zip(source: Any) -> Iterator[zipfile.ZipFile]:
    """Open a path or binary file object as a ZipFile, translating BadZipFile to ImportValidationError."""
    try:
        zf = zipfile.ZipFile(source, "r")
    except (zipfile.BadZipFile, OSError) as bad:
        raise ImportValidationError("invalid_zip", "The uploaded file is not a valid workspace archive.") from bad
    try:
        yield zf
    finally:
        zf.close()


def _archive_wire_size(zf: zipfile.ZipFile) -> int:
    """Measure the archive's actual byte size rather than trusting central-directory sums."""
    fp = getattr(zf, "fp", None)
    if fp is not None:
        try:
            pos = fp.tell()
            fp.seek(0, 2)
            size = fp.tell()
            fp.seek(pos)
            return max(int(size), 0)
        except (OSError, ValueError):
            pass
    return sum(max(info.compress_size, 0) for info in zf.infolist())


def validate_archive(
    zf: zipfile.ZipFile,
    db: Optional[Session],
    *,
    passphrase: Optional[str] = None,
    require_passphrase: bool = True,
    verify_parts: bool = True,
    target_head: Optional[str] = None,
    max_part_bytes: Optional[int] = None,
    max_total_bytes: Optional[int] = None,
    max_rows: Optional[int] = None,
) -> ValidatedArchive:
    """Validate structure, manifest, Alembic compatibility, allow-list, and parts."""
    seen = _check_manifest_entries(zf)
    manifest = _validate_manifest_structure(
        _parse_json_object(_read_bounded_plain(zf, MANIFEST_NAME, MAX_MANIFEST_BYTES), MANIFEST_NAME)
    )
    check_alembic_compatible(db, manifest["source"].get("alembic_head"), target_head=target_head)
    non_manifest = frozenset(seen - {MANIFEST_NAME})
    _check_parts_parity(non_manifest, frozenset(manifest["parts"].keys()))
    _validate_tables_allowlist(manifest, non_manifest)

    encrypted, key = _resolve_key(manifest, passphrase, require_passphrase)
    if (encrypted and key is None) or not verify_parts:
        return ValidatedArchive(
            manifest=manifest, encrypted=encrypted, key=key,
            categories=tuple(manifest["categories"]), parts_verified=False,
        )

    part_cap = max_part_bytes if max_part_bytes is not None else int(config.WORKSPACE_IMPORT_MAX_PART_MB) * MEGABYTE
    abs_total_cap = max_total_bytes if max_total_bytes is not None else int(config.WORKSPACE_IMPORT_MAX_TOTAL_MB) * MEGABYTE
    ratio_cap = max(MIN_RATIO_FLOOR_BYTES, _archive_wire_size(zf) * MAX_INFLATE_RATIO)
    total_cap = min(abs_total_cap, ratio_cap)
    row_cap = max_rows if max_rows is not None else int(config.WORKSPACE_IMPORT_MAX_ROWS_PER_TABLE)
    total_so_far = 0
    for name, record in sorted(manifest["parts"].items()):
        total_so_far = _verify_one_part(
            zf, name, record, key, max_part_bytes=part_cap, max_total_bytes=total_cap,
            max_rows=row_cap, total_so_far=total_so_far,
        )
    return ValidatedArchive(
        manifest=manifest, encrypted=encrypted, key=key,
        categories=tuple(manifest["categories"]), parts_verified=True,
    )


__all__ = [
    "ImportValidationError", "MAX_REF_PART_BYTES", "MAX_REF_ROWS", "PassphraseRequired",
    "ValidatedArchive", "check_alembic_compatible", "iter_entry_chunks", "iter_jsonl_rows",
    "open_zip", "read_json_entry", "validate_archive",
]
