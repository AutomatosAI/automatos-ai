"""Azure Blob Storage adapter behind the S3 client contract (ENT-016 / Part 18).

Implements the exact boto3 S3 method surface used across ``orchestrator/`` against
the Azure Blob Storage REST API (``x-ms-version: 2023-11-03``) using Entra Workload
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
DELEGATION_KEY_LIFETIME_HOURS = 12
DELEGATION_KEY_REFRESH_MARGIN_SECONDS = 600.0
DEFAULT_CHUNK_SIZE = 65536


class _BlobBody:
    """Minimal botocore ``StreamingBody`` look-alike backed by response bytes."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0

    def read(self, amt: Optional[int] = None) -> bytes:
        if amt is None or amt < 0:
            out = self._data[self._pos :]
            self._pos = len(self._data)
            return out
        out = self._data[self._pos : self._pos + amt]
        self._pos += len(out)
        return out

    def iter_chunks(self, chunk_size: int = DEFAULT_CHUNK_SIZE) -> Iterator[bytes]:
        size = max(1, int(chunk_size))
        for start in range(self._pos, len(self._data), size):
            yield self._data[start : start + size]
        self._pos = len(self._data)

    def close(self) -> None:
        return None

    def __enter__(self) -> "_BlobBody":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


@dataclass(frozen=True)
class _UserDelegationKey:
    signed_oid: str
    signed_tid: str
    signed_start: str
    signed_expiry: str
    signed_service: str
    signed_version: str
    value: str
    expires_at: float


def _parse_xml_safe(raw: bytes) -> ET.Element:
    """Parse Azure XML responses while rejecting DTD/ENTITY declarations."""
    if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        raise ValueError("Refused XML response containing DTD/ENTITY declaration")
    return ET.fromstring(raw)


def _xml_text(parent: ET.Element, tag: str) -> str:
    node = parent.find(tag)
    return (node.text or "").strip() if node is not None else ""


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def _s3_error(response: httpx.Response, operation: str, *, bucket_op: bool = False) -> ClientError:
    """Map an Azure Blob HTTP error to a standard botocore ``ClientError``."""
    status = response.status_code
    azure_code = response.headers.get("x-ms-error-code", "")
    if status == 404:
        code = "NoSuchBucket" if (bucket_op or azure_code == "ContainerNotFound") else "NoSuchKey"
    elif status in (401, 403):
        code = "AccessDenied"
    elif status == 409 and azure_code == "ContainerAlreadyExists":
        code = "BucketAlreadyOwnedByYou"
    else:
        code = azure_code or str(status)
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
        connect_timeout: Optional[float] = None,
        read_timeout: Optional[float] = None,
        token_provider: Optional[Callable[[], str]] = None,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self._account_url = account_url.rstrip("/")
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
        url = f"{self._account_url}{path}"
        resp = self._http.request(method, url, params=params, headers=self._headers(headers), content=content)
        if resp.status_code not in ok_statuses:
            raise _s3_error(resp, operation, bucket_op=bucket_op)
        return resp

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

    def get_object(self, *, Bucket: str, Key: str, **_kwargs: Any) -> Dict[str, Any]:
        """Download a blob and return an S3-shaped mapping with a ``StreamingBody``-compatible ``Body``."""
        resp = self._request("GET", _encode_blob_path(Bucket, Key), operation="GetObject")
        data = resp.content
        return {
            "Body": _BlobBody(data),
            "ContentType": resp.headers.get("content-type", "application/octet-stream"),
            "ContentLength": len(data),
            "ETag": resp.headers.get("etag", ""),
            "Metadata": _extract_metadata(resp.headers),
        }

    def head_object(self, *, Bucket: str, Key: str, **_kwargs: Any) -> Dict[str, Any]:
        """Return metadata and length for ``Bucket/Key``."""
        resp = self._request("HEAD", _encode_blob_path(Bucket, Key), operation="HeadObject")
        return {
            "ContentLength": int(resp.headers.get("content-length") or 0),
            "ContentType": resp.headers.get("content-type", "application/octet-stream"),
            "ETag": resp.headers.get("etag", ""),
            "LastModified": resp.headers.get("last-modified", ""),
            "Metadata": _extract_metadata(resp.headers),
        }

    def delete_object(self, *, Bucket: str, Key: str, **_kwargs: Any) -> Dict[str, Any]:
        """Delete ``Bucket/Key`` (idempotent on 404, matching S3)."""
        self._request("DELETE", _encode_blob_path(Bucket, Key), operation="DeleteObject", ok_statuses=(202, 404))
        return {"ResponseMetadata": {"HTTPStatusCode": 204}}

    def delete_objects(self, *, Bucket: str, Delete: Dict[str, Any], **_kwargs: Any) -> Dict[str, Any]:
        """Delete a batch of keys, matching boto3's ``delete_objects`` response shape."""
        deleted: List[Dict[str, str]] = []
        for entry in Delete.get("Objects") or []:
            key = str(entry["Key"])
            self.delete_object(Bucket=Bucket, Key=key)
            deleted.append({"Key": key})
        return {"Deleted": deleted, "Errors": []}

    def copy_object(self, *, Bucket: str, Key: str, CopySource: Any, **_kwargs: Any) -> Dict[str, Any]:
        """Server-side copy within the same Azure Storage account."""
        if isinstance(CopySource, dict):
            src_path = _encode_blob_path(str(CopySource["Bucket"]), str(CopySource["Key"]))
        else:
            src_path = f"/{str(CopySource).lstrip('/')}"
        source_url = f"{self._account_url}{src_path}"
        resp = self._request(
            "PUT", _encode_blob_path(Bucket, Key), operation="CopyObject",
            headers={"x-ms-copy-source": source_url}, ok_statuses=(202, 201),
        )
        return {"CopyObjectResult": {"ETag": resp.headers.get("etag", "")}}

    def list_objects_v2(
        self,
        *,
        Bucket: str,
        Prefix: str = "",
        MaxKeys: int = 1000,
        ContinuationToken: Optional[str] = None,
        **_kwargs: Any,
    ) -> Dict[str, Any]:
        """List blobs under ``Prefix`` returning S3 ``list_objects_v2`` shape."""
        params: Dict[str, str] = {"restype": "container", "comp": "list", "maxresults": str(MaxKeys)}
        if Prefix:
            params["prefix"] = Prefix
        if ContinuationToken:
            params["marker"] = ContinuationToken
        resp = self._request("GET", f"/{quote(Bucket, safe='')}", params=params, operation="ListObjectsV2")
        root = _parse_xml_safe(resp.content)
        contents: List[Dict[str, Any]] = []
        for blob in root.findall("./Blobs/Blob"):
            props = blob.find("Properties")
            size = int(_xml_text(props, "Content-Length") or 0) if props is not None else 0
            contents.append({"Key": _xml_text(blob, "Name"), "Size": size})
        next_marker = _xml_text(root, "NextMarker")
        result: Dict[str, Any] = {"Contents": contents, "KeyCount": len(contents), "IsTruncated": bool(next_marker)}
        if next_marker:
            result["NextContinuationToken"] = next_marker
        return result

    def download_file(self, Bucket: str, Key: str, Filename: str, **_kwargs: Any) -> None:
        """Download ``Bucket/Key`` to local ``Filename``."""
        obj = self.get_object(Bucket=Bucket, Key=Key)
        Path(Filename).write_bytes(obj["Body"].read())

    def upload_file(
        self, Filename: str, Bucket: str, Key: str, ExtraArgs: Optional[Dict[str, Any]] = None, **_kwargs: Any
    ) -> None:
        """Upload local ``Filename`` to ``Bucket/Key``."""
        extra = ExtraArgs or {}
        self.put_object(
            Bucket=Bucket, Key=Key, Body=Path(Filename).read_bytes(),
            ContentType=extra.get("ContentType"), Metadata=extra.get("Metadata"),
        )

    def _get_user_delegation_key(self) -> _UserDelegationKey:
        now = time.monotonic()
        cached = self._delegation_key
        if cached is not None and now < cached.expires_at - DELEGATION_KEY_REFRESH_MARGIN_SECONDS:
            return cached
        with self._delegation_lock:
            cached = self._delegation_key
            if cached is not None and time.monotonic() < cached.expires_at - DELEGATION_KEY_REFRESH_MARGIN_SECONDS:
                return cached
            start_dt = datetime.now(timezone.utc) - timedelta(minutes=5)
            expiry_dt = datetime.now(timezone.utc) + timedelta(hours=DELEGATION_KEY_LIFETIME_HOURS)
            body = (
                f'<?xml version="1.0" encoding="utf-8"?>'
                f"<KeyInfo><Start>{_iso_utc(start_dt)}</Start><Expiry>{_iso_utc(expiry_dt)}</Expiry></KeyInfo>"
            ).encode("utf-8")
            resp = self._request(
                "POST", "/", params={"restype": "service", "comp": "userdelegationkey"},
                headers={"Content-Type": "application/xml"}, content=body, operation="GetUserDelegationKey",
            )
            root = _parse_xml_safe(resp.content)
            key = _UserDelegationKey(
                signed_oid=_xml_text(root, "SignedOid"),
                signed_tid=_xml_text(root, "SignedTid"),
                signed_start=_xml_text(root, "SignedStart"),
                signed_expiry=_xml_text(root, "SignedExpiry"),
                signed_service=_xml_text(root, "SignedService") or "b",
                signed_version=_xml_text(root, "SignedVersion") or AZURE_STORAGE_API_VERSION,
                value=_xml_text(root, "Value"),
                expires_at=time.monotonic() + DELEGATION_KEY_LIFETIME_HOURS * 3600.0,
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
        """Mint an Azure User Delegation SAS URL (zero storage account keys)."""
        params = Params or {}
        bucket = str(params["Bucket"])
        key = str(params["Key"]).lstrip("/")
        perm = "r" if ClientMethod == "get_object" else "cw"
        udk = self._get_user_delegation_key()
        now_utc = datetime.now(timezone.utc)
        start_str = _iso_utc(now_utc - timedelta(minutes=2))
        expiry_str = _iso_utc(now_utc + timedelta(seconds=int(ExpiresIn)))
        account_name = self._account_url.split("://", 1)[1].split(".", 1)[0]
        canonical = f"/blob/{account_name}/{bucket}/{key}"
        rscd = str(params.get("ResponseContentDisposition") or "")
        rsct = str(params.get("ResponseContentType") or "")
        string_to_sign = "\n".join([
            perm, start_str, expiry_str, canonical,
            udk.signed_oid, udk.signed_tid, udk.signed_start, udk.signed_expiry,
            udk.signed_service, udk.signed_version,
            "", "", "", "", "https", AZURE_STORAGE_API_VERSION, "b", "", "", "", "", rscd, "", "", rsct,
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
        return f"{self._account_url}{_encode_blob_path(bucket, key)}?{urlencode(sas_params)}"


__all__ = ["AZURE_STORAGE_API_VERSION", "AzureBlobClient"]
