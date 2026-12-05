"""Azure Blob Storage adapter behind the S3 client contract (ENT-016 / Part 18).

Implements the boto3 S3 method surface used across ``orchestrator/`` against the
Azure Blob Storage REST API (``x-ms-version: 2023-11-03``) using Entra Workload
Identity bearer tokens (``core.azure_identity``) and User Delegation SAS URLs for
browser-facing presigned links — with zero static storage account keys and zero
extra third-party SDK dependencies.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional
from urllib.parse import quote, urlencode

import httpx
from botocore.exceptions import ClientError

from core.azure_identity import STORAGE_SCOPE, get_azure_token

logger = logging.getLogger(__name__)

AZURE_STORAGE_API_VERSION = "2023-11-03"
DEFAULT_CONNECT_TIMEOUT = 10.0
DEFAULT_READ_TIMEOUT = 60.0
DEFAULT_MAX_ATTEMPTS = 3
RETRY_BACKOFF_BASE_SECONDS = 0.2
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_UDK_HOURS = 12
MAX_UDK_SECONDS = 7 * 86400
UDK_SAFETY_MARGIN_SECONDS = 600.0
MAX_PRESIGN_SECONDS = MAX_UDK_SECONDS - int(UDK_SAFETY_MARGIN_SECONDS)
COPY_POLL_INTERVAL_SECONDS = 0.25
COPY_POLL_TIMEOUT_SECONDS = 30.0
DEFAULT_CHUNK_SIZE = 65536


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class _BlobBody:
    """Streaming botocore ``StreamingBody`` look-alike backed by an open ``httpx.Response``."""

    def __init__(self, response: httpx.Response) -> None:
        self._response = response
        self._iter: Optional[Iterator[bytes]] = None
        self._buf = bytearray()
        self._closed = False

    def read(self, amt: Optional[int] = None) -> bytes:
        if self._closed:
            return b""
        if amt is None or amt < 0:
            try:
                tail = b"".join(self._iter) if self._iter is not None else self._response.read()
                out = bytes(self._buf) + tail
                self._buf.clear()
                return out
            finally:
                self.close()
        want = max(0, int(amt))
        if self._iter is None:
            self._iter = self._response.iter_bytes(chunk_size=max(1, want))
        while len(self._buf) < want:
            chunk = next(self._iter, None)
            if chunk is None:
                self.close()
                break
            self._buf.extend(chunk)
        out = bytes(self._buf[:want])
        del self._buf[:want]
        return out

    def iter_chunks(self, chunk_size: int = DEFAULT_CHUNK_SIZE) -> Iterator[bytes]:
        if self._closed:
            return
        try:
            if self._buf:
                yield bytes(self._buf)
                self._buf.clear()
            yield from self._response.iter_bytes(chunk_size=max(1, int(chunk_size)))
        finally:
            self.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._response.close()

    def __enter__(self) -> "_BlobBody":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


class _ListObjectsV2Paginator:
    """Minimal boto3 ``list_objects_v2`` paginator over ``AzureBlobClient``."""

    def __init__(self, client: "AzureBlobClient") -> None:
        self._client = client

    def paginate(self, **kwargs: Any) -> Iterator[Dict[str, Any]]:
        params = dict(kwargs)
        while True:
            page = self._client.list_objects_v2(**params)
            yield page
            token = page.get("NextContinuationToken")
            if not page.get("IsTruncated") or not token:
                return
            params["ContinuationToken"] = token


@dataclass(frozen=True)
class _UserDelegationKey:
    signed_oid: str
    signed_tid: str
    signed_start: str
    signed_expiry: str
    signed_service: str
    signed_version: str
    value: str
    expiry_utc: datetime


def _parse_xml_safe(raw: bytes) -> ET.Element:
    """Parse Azure XML responses while rejecting DTD/ENTITY declarations."""
    lowered = raw.lower()
    if b"<!doctype" in lowered or b"<!entity" in lowered:
        raise ValueError("Refused XML response containing DTD/ENTITY declaration")
    return ET.fromstring(raw)


def _parse_iso_utc(raw: str, fallback: datetime) -> datetime:
    if not raw:
        return fallback
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return fallback


def _xml_text(parent: ET.Element, tag: str) -> str:
    node = parent.find(tag)
    return (node.text or "").strip() if node is not None else ""


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_http_datetime(raw: str) -> Optional[datetime]:
    if not raw:
        return None
    dt = parsedate_to_datetime(raw)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _encode_blob_path(container: str, key: str) -> str:
    safe_container = quote(container.strip("/"), safe="")
    safe_key = quote(key.lstrip("/"), safe="/")
    return f"/{safe_container}/{safe_key}"


def _body_to_bytes(body: Any) -> bytes:
    if isinstance(body, (bytes, bytearray, memoryview)):
        return bytes(body)
    if isinstance(body, str):
        return body.encode("utf-8")
    if hasattr(body, "read"):
        raw = body.read()
        return raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
    raise TypeError(f"Unsupported Body type for put_object: {type(body).__name__}")


def _is_head_response(response: httpx.Response, operation: str) -> bool:
    req = getattr(response, "_request", None)
    return operation in ("HeadObject", "HeadBucket") or (req is not None and req.method == "HEAD")


def _s3_error_code(status: int, azure_code: str, *, is_head: bool, bucket_op: bool) -> str:
    if is_head:
        return str(status)
    if status == 404:
        return "NoSuchBucket" if (bucket_op or azure_code == "ContainerNotFound") else "NoSuchKey"
    if status == 416:
        return "InvalidRange"
    if status in (401, 403):
        return "AccessDenied"
    if status == 409 and azure_code == "ContainerAlreadyExists":
        return "BucketAlreadyOwnedByYou"
    return azure_code or str(status)


def _s3_error(response: httpx.Response, operation: str, *, bucket_op: bool = False) -> ClientError:
    """Map an Azure Blob HTTP error to a standard botocore ``ClientError``.

    Matches boto3's HEAD convention: ``HeadObject`` / ``HeadBucket`` (and HEAD copy polls)
    have no error body and report ``str(status)`` (e.g. ``"404"`` / ``"403"``), whereas
    GET/PUT/DELETE report named S3 codes (``NoSuchKey``, ``NoSuchBucket``, ``AccessDenied``).
    """
    status = response.status_code
    azure_code = response.headers.get("x-ms-error-code", "")
    code = _s3_error_code(
        status, azure_code, is_head=_is_head_response(response, operation), bucket_op=bucket_op
    )
    return ClientError(
        {"Error": {"Code": code, "Message": azure_code or f"HTTP {status}"}, "ResponseMetadata": {"HTTPStatusCode": status}},
        operation,
    )


def _extract_metadata(headers: httpx.Headers) -> Dict[str, str]:
    prefix = "x-ms-meta-"
    return {k[len(prefix) :]: v for k, v in headers.items() if k.lower().startswith(prefix)}


class AzureBlobClient:
    """S3-API-compatible Azure Blob Storage client authenticated via Entra Workload Identity."""

    def __init__(
        self,
        *,
        account_url: str,
        public_url: Optional[str] = None,
        connect_timeout: Optional[float] = None,
        read_timeout: Optional[float] = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        token_provider: Optional[Callable[[], str]] = None,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self._account_url = account_url.rstrip("/")
        self._public_url = (public_url or account_url).rstrip("/")
        self._account_name = self._account_url.split("://", 1)[1].split(".", 1)[0]
        self._max_attempts = max(1, int(max_attempts))
        self._token_provider = token_provider or (lambda: get_azure_token(STORAGE_SCOPE))
        timeout = httpx.Timeout(
            connect=connect_timeout or DEFAULT_CONNECT_TIMEOUT,
            read=read_timeout or DEFAULT_READ_TIMEOUT,
            write=read_timeout or DEFAULT_READ_TIMEOUT,
            pool=connect_timeout or DEFAULT_CONNECT_TIMEOUT,
        )
        self._http = http_client or httpx.Client(timeout=timeout)
        self._delegation_lock = threading.Lock()
        self._delegation_key: Optional[_UserDelegationKey] = None

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._token_provider()}",
            "x-ms-version": AZURE_STORAGE_API_VERSION,
        }
        if extra:
            headers.update(extra)
        return headers

    def _send_with_retry(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, str]] = None,
        headers: Optional[Dict[str, str]] = None,
        content: Optional[bytes] = None,
        stream: bool = False,
    ) -> httpx.Response:
        url = f"{self._account_url}{path}"
        for attempt in range(self._max_attempts):
            req = self._http.build_request(method, url, params=params, headers=self._headers(headers), content=content)
            try:
                resp = self._http.send(req, stream=stream)
            except httpx.TransportError:
                if attempt + 1 >= self._max_attempts:
                    raise
                time.sleep(RETRY_BACKOFF_BASE_SECONDS * (2**attempt))
                continue
            if resp.status_code in RETRYABLE_STATUS_CODES and attempt + 1 < self._max_attempts:
                resp.close()
                time.sleep(RETRY_BACKOFF_BASE_SECONDS * (2**attempt))
                continue
            return resp
        raise RuntimeError("AzureBlobClient retry loop exited unexpectedly")

    def _request(
        self,
        method: str,
        path: str,
        *,
        operation: str,
        params: Optional[Dict[str, str]] = None,
        headers: Optional[Dict[str, str]] = None,
        content: Optional[bytes] = None,
        bucket_op: bool = False,
        ok_statuses: tuple[int, ...] = (200,),
    ) -> httpx.Response:
        resp = self._send_with_retry(method, path, params=params, headers=headers, content=content, stream=False)
        if resp.status_code not in ok_statuses:
            raise _s3_error(resp, operation, bucket_op=bucket_op)
        return resp

    def get_paginator(self, operation_name: str) -> _ListObjectsV2Paginator:
        """Return a boto3-compatible paginator for ``list_objects_v2``."""
        if operation_name != "list_objects_v2":
            raise ValueError(f"Unsupported paginator operation: {operation_name}")
        return _ListObjectsV2Paginator(self)

    def head_bucket(self, *, Bucket: str, **_kwargs: Any) -> Dict[str, Any]:
        """Check that container ``Bucket`` exists and is accessible."""
        self._request("HEAD", f"/{quote(Bucket, safe='')}", params={"restype": "container"}, operation="HeadBucket", bucket_op=True)
        return {"ResponseMetadata": {"HTTPStatusCode": 200}}

    def create_bucket(self, *, Bucket: str, **_kwargs: Any) -> Dict[str, Any]:
        """Create container ``Bucket``."""
        self._request(
            "PUT", f"/{quote(Bucket, safe='')}", params={"restype": "container"},
            operation="CreateBucket", bucket_op=True, ok_statuses=(201,),
        )
        return {"ResponseMetadata": {"HTTPStatusCode": 201}}

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: Any = b"",
        ContentType: Optional[str] = None,
        Metadata: Optional[Dict[str, str]] = None,
        **_kwargs: Any,
    ) -> Dict[str, Any]:
        """Upload a block blob to ``Bucket/Key``."""
        extra: Dict[str, str] = {"x-ms-blob-type": "BlockBlob"}
        if ContentType:
            extra["Content-Type"] = ContentType
        for meta_key, meta_val in (Metadata or {}).items():
            extra[f"x-ms-meta-{meta_key}"] = str(meta_val)
        resp = self._request(
            "PUT", _encode_blob_path(Bucket, Key), operation="PutObject",
            headers=extra, content=_body_to_bytes(Body), ok_statuses=(201,),
        )
        return {"ETag": resp.headers.get("etag", "")}

    def get_object(
        self, *, Bucket: str, Key: str, Range: Optional[str] = None, **_kwargs: Any
    ) -> Dict[str, Any]:
        """Stream a blob (supporting optional ``Range``) without buffering the whole object."""
        extra = {"Range": Range} if Range else None
        resp = self._send_with_retry("GET", _encode_blob_path(Bucket, Key), headers=extra, stream=True)
        ok = (200, 206) if Range else (200,)
        if resp.status_code not in ok:
            err = _s3_error(resp, "GetObject")
            resp.close()
            raise err
        result: Dict[str, Any] = {
            "Body": _BlobBody(resp),
            "ContentType": resp.headers.get("content-type", "application/octet-stream"),
            "ContentLength": int(resp.headers.get("content-length") or 0),
            "ETag": resp.headers.get("etag", ""),
            "Metadata": _extract_metadata(resp.headers),
        }
        if "content-range" in resp.headers:
            result["ContentRange"] = resp.headers["content-range"]
        return result

    def head_object(self, *, Bucket: str, Key: str, **_kwargs: Any) -> Dict[str, Any]:
        """Return metadata and length for ``Bucket/Key``."""
        resp = self._request("HEAD", _encode_blob_path(Bucket, Key), operation="HeadObject")
        result: Dict[str, Any] = {
            "ContentLength": int(resp.headers.get("content-length") or 0),
            "ContentType": resp.headers.get("content-type", "application/octet-stream"),
            "ETag": resp.headers.get("etag", ""),
            "Metadata": _extract_metadata(resp.headers),
        }
        last_mod = _parse_http_datetime(resp.headers.get("last-modified", ""))
        if last_mod is not None:
            result["LastModified"] = last_mod
        return result

    def delete_object(self, *, Bucket: str, Key: str, **_kwargs: Any) -> Dict[str, Any]:
        """Delete ``Bucket/Key`` (idempotent on 404, matching S3)."""
        self._request("DELETE", _encode_blob_path(Bucket, Key), operation="DeleteObject", ok_statuses=(202, 404))
        return {"ResponseMetadata": {"HTTPStatusCode": 204}}

    def delete_objects(self, *, Bucket: str, Delete: Dict[str, Any], **_kwargs: Any) -> Dict[str, Any]:
        """Delete a batch of keys, collecting per-key ``Errors`` like boto3's ``delete_objects``."""
        deleted: List[Dict[str, str]] = []
        errors: List[Dict[str, str]] = []
        for entry in Delete.get("Objects") or []:
            key = str(entry["Key"])
            try:
                self.delete_object(Bucket=Bucket, Key=key)
                deleted.append({"Key": key})
            except ClientError as exc:
                err = exc.response.get("Error") or {}
                errors.append({"Key": key, "Code": str(err.get("Code", "Error")), "Message": str(err.get("Message", ""))})
        return {"Deleted": deleted, "Errors": errors}

    def _wait_for_copy(self, path: str, initial: httpx.Response) -> str:
        status = (initial.headers.get("x-ms-copy-status") or "success").lower()
        etag = initial.headers.get("etag", "")
        deadline = time.monotonic() + COPY_POLL_TIMEOUT_SECONDS
        while status == "pending":
            if time.monotonic() >= deadline:
                raise ClientError({"Error": {"Code": "CopyTimeout", "Message": "Azure blob copy timed out"}}, "CopyObject")
            time.sleep(COPY_POLL_INTERVAL_SECONDS)
            head = self._request("HEAD", path, operation="CopyObject")
            status = (head.headers.get("x-ms-copy-status") or "success").lower()
            etag = head.headers.get("etag", etag)
        if status != "success":
            raise ClientError({"Error": {"Code": "CopyFailed", "Message": f"Azure copy status: {status}"}}, "CopyObject")
        return etag

    def copy_object(self, *, Bucket: str, Key: str, CopySource: Any, **_kwargs: Any) -> Dict[str, Any]:
        """Server-side copy within the same Azure Storage account, waiting if pending."""
        if isinstance(CopySource, dict):
            src_path = _encode_blob_path(str(CopySource["Bucket"]), str(CopySource["Key"]))
        else:
            src_path = f"/{str(CopySource).lstrip('/')}"
        dest_path = _encode_blob_path(Bucket, Key)
        resp = self._request(
            "PUT", dest_path, operation="CopyObject",
            headers={"x-ms-copy-source": f"{self._account_url}{src_path}"}, ok_statuses=(202, 201),
        )
        return {"CopyObjectResult": {"ETag": self._wait_for_copy(dest_path, resp)}}

    def list_objects_v2(
        self,
        *,
        Bucket: str,
        Prefix: str = "",
        MaxKeys: int = 1000,
        ContinuationToken: Optional[str] = None,
        **_kwargs: Any,
    ) -> Dict[str, Any]:
        """List blobs under ``Prefix`` returning S3 ``list_objects_v2`` shape with ``LastModified``."""
        params: Dict[str, str] = {"restype": "container", "comp": "list", "maxresults": str(MaxKeys)}
        if Prefix:
            params["prefix"] = Prefix
        if ContinuationToken:
            params["marker"] = ContinuationToken
        resp = self._request("GET", f"/{quote(Bucket, safe='')}", params=params, operation="ListObjectsV2")
        root = _parse_xml_safe(resp.content)
        contents = [self._parse_list_entry(blob) for blob in root.findall("./Blobs/Blob")]
        next_marker = _xml_text(root, "NextMarker")
        result: Dict[str, Any] = {"Contents": contents, "KeyCount": len(contents), "IsTruncated": bool(next_marker)}
        if next_marker:
            result["NextContinuationToken"] = next_marker
        return result

    def _parse_list_entry(self, blob: ET.Element) -> Dict[str, Any]:
        props = blob.find("Properties")
        size = int(_xml_text(props, "Content-Length") or 0) if props is not None else 0
        entry: Dict[str, Any] = {"Key": _xml_text(blob, "Name"), "Size": size}
        if props is not None:
            last_mod = _parse_http_datetime(_xml_text(props, "Last-Modified"))
            if last_mod is not None:
                entry["LastModified"] = last_mod
        return entry

    def download_file(self, Bucket: str, Key: str, Filename: str, **_kwargs: Any) -> None:
        """Stream ``Bucket/Key`` directly to local ``Filename``."""
        obj = self.get_object(Bucket=Bucket, Key=Key)
        with obj["Body"] as body, Path(Filename).open("wb") as handle:
            for chunk in body.iter_chunks():
                handle.write(chunk)

    def upload_file(
        self, Filename: str, Bucket: str, Key: str, ExtraArgs: Optional[Dict[str, Any]] = None, **_kwargs: Any
    ) -> None:
        """Upload local ``Filename`` to ``Bucket/Key`` (buffers payload for single BlockBlob PUT)."""
        extra = ExtraArgs or {}
        self.put_object(
            Bucket=Bucket, Key=Key, Body=Path(Filename).read_bytes(),
            ContentType=extra.get("ContentType"), Metadata=extra.get("Metadata"),
        )

    def upload_fileobj(
        self, Fileobj: Any, Bucket: str, Key: str, ExtraArgs: Optional[Dict[str, Any]] = None, **_kwargs: Any
    ) -> None:
        """Upload a readable binary file object to ``Bucket/Key`` (buffers payload for single BlockBlob PUT)."""
        extra = ExtraArgs or {}
        self.put_object(
            Bucket=Bucket, Key=Key, Body=Fileobj,
            ContentType=extra.get("ContentType"), Metadata=extra.get("Metadata"),
        )

    def _get_user_delegation_key(self, required_expiry_utc: datetime) -> _UserDelegationKey:
        margin = timedelta(seconds=UDK_SAFETY_MARGIN_SECONDS)
        cached = self._delegation_key
        if cached is not None and cached.expiry_utc >= required_expiry_utc + margin:
            return cached
        with self._delegation_lock:
            cached = self._delegation_key
            if cached is not None and cached.expiry_utc >= required_expiry_utc + margin:
                return cached
            now_utc = _utc_now()
            start_dt = now_utc - timedelta(minutes=5)
            default_expiry = now_utc + timedelta(hours=DEFAULT_UDK_HOURS)
            target_expiry = max(default_expiry, required_expiry_utc + margin)
            max_expiry = now_utc + timedelta(seconds=MAX_UDK_SECONDS)
            expiry_dt = min(target_expiry, max_expiry)
            body = (
                f'<?xml version="1.0" encoding="utf-8"?>'
                f"<KeyInfo><Start>{_iso_utc(start_dt)}</Start><Expiry>{_iso_utc(expiry_dt)}</Expiry></KeyInfo>"
            ).encode("utf-8")
            resp = self._request(
                "POST", "/", params={"restype": "service", "comp": "userdelegationkey"},
                headers={"Content-Type": "application/xml"}, content=body, operation="GetUserDelegationKey",
            )
            root = _parse_xml_safe(resp.content)
            signed_expiry = _xml_text(root, "SignedExpiry")
            key = _UserDelegationKey(
                signed_oid=_xml_text(root, "SignedOid"),
                signed_tid=_xml_text(root, "SignedTid"),
                signed_start=_xml_text(root, "SignedStart"),
                signed_expiry=signed_expiry,
                signed_service=_xml_text(root, "SignedService") or "b",
                signed_version=_xml_text(root, "SignedVersion") or AZURE_STORAGE_API_VERSION,
                value=_xml_text(root, "Value"),
                expiry_utc=_parse_iso_utc(signed_expiry, expiry_dt),
            )
            self._delegation_key = key
            return key

    def generate_presigned_url(
        self,
        ClientMethod: str,
        Params: Optional[Dict[str, Any]] = None,
        ExpiresIn: int = 3600,
        **_kwargs: Any,
    ) -> str:
        """Mint a read-only Azure User Delegation SAS URL (API 2023-11-03, zero storage account keys)."""
        if ClientMethod != "get_object":
            raise ValueError(f"Unsupported presigned ClientMethod for Azure Blob: {ClientMethod}")
        ttl = int(ExpiresIn)
        if ttl <= 0 or ttl > MAX_PRESIGN_SECONDS:
            raise ValueError(f"Azure User Delegation SAS ExpiresIn must be between 1 and {MAX_PRESIGN_SECONDS} seconds")
        params = Params or {}
        bucket = str(params["Bucket"])
        key = str(params["Key"]).lstrip("/")
        perm = "r"
        now_utc = _utc_now()
        expiry_dt = now_utc + timedelta(seconds=ttl)
        udk = self._get_user_delegation_key(expiry_dt)
        start_str, expiry_str = _iso_utc(now_utc - timedelta(minutes=2)), _iso_utc(expiry_dt)
        canonical = f"/blob/{self._account_name}/{bucket}/{key}"
        rscd = str(params.get("ResponseContentDisposition") or "")
        rsct = str(params.get("ResponseContentType") or "")
        # Exact Azure Storage 2023-11-03 User Delegation SAS string-to-sign (3 empty fields between "b" and rscd:
        # signedSnapshotTime, signedEncryptionScope, rscc). Versions >= 2026-04-06 add srh/srq.
        string_to_sign = "\n".join([
            perm, start_str, expiry_str, canonical,
            udk.signed_oid, udk.signed_tid, udk.signed_start, udk.signed_expiry,
            udk.signed_service, udk.signed_version,
            "", "", "", "", "https", AZURE_STORAGE_API_VERSION, "b", "", "", "", rscd, "", "", rsct,
        ])
        sig = base64.b64encode(
            hmac.new(base64.b64decode(udk.value), string_to_sign.encode("utf-8"), hashlib.sha256).digest()
        ).decode("ascii")
        sas_params: Dict[str, str] = {
            "sv": AZURE_STORAGE_API_VERSION, "sr": "b", "sp": perm, "st": start_str, "se": expiry_str,
            "spr": "https", "skoid": udk.signed_oid, "sktid": udk.signed_tid, "skt": udk.signed_start,
            "ske": udk.signed_expiry, "sks": udk.signed_service, "skv": udk.signed_version, "sig": sig,
        }
        if rscd:
            sas_params["rscd"] = rscd
        if rsct:
            sas_params["rsct"] = rsct
        return f"{self._public_url}{_encode_blob_path(bucket, key)}?{urlencode(sas_params)}"


__all__ = ["AZURE_STORAGE_API_VERSION", "AzureBlobClient"]
