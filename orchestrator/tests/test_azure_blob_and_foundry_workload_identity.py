"""ENT-016 §6 — Azure Blob Storage adapter & Microsoft Foundry Entra Workload Identity auth.

Pure offline unit tests using httpx.MockTransport and a temporary projected JWT file;
zero Azure network calls, zero new SDK dependencies.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import io
import json
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import boto3
import httpx
import pytest
from botocore.exceptions import ClientError

import core.azure_identity as az_id
import core.storage.workload_identity as wi
from config import config
from core.azure_identity import (
    FOUNDRY_SCOPE,
    STORAGE_SCOPE,
    AzureIdentityError,
    get_azure_token,
    reset_azure_token_cache,
)
from core.llm import key_resolver
from core.llm import providers as registry
from core.llm.clients import azure_client
from core.llm.clients.base import LLMConfig, LLMProvider
from core.storage import (
    FAST_FAIL,
    StorageNotConfigured,
    ensure_bucket,
    get_public_s3_client,
    get_s3_client,
    is_storage_configured,
    reset_s3_client,
)
from core.storage.azure_blob import AzureBlobClient, _parse_xml_safe

ORCHESTRATOR = Path(__file__).resolve().parent.parent
ACCOUNT_URL = "https://strev1dt000001.blob.core.windows.net"
PUBLIC_ACCOUNT_URL = "https://public-strev1.blob.core.windows.net"
FOUNDRY_ENDPOINT = "https://foundry-atm-dev.cognitiveservices.azure.com"


@pytest.fixture(autouse=True)
def _clean_state():
    reset_s3_client()
    reset_azure_token_cache()
    yield
    reset_s3_client()
    reset_azure_token_cache()


def _configure_azure_identity(monkeypatch, tmp_path: Path, *, enabled=True, jwt="eyJ.fake.jwt"):
    token_file = tmp_path / "azure-identity-token"
    token_file.write_text(jwt, encoding="utf-8")
    monkeypatch.setattr(config, "AZURE_USE_WORKLOAD_IDENTITY", enabled)
    monkeypatch.setattr(config, "AZURE_TENANT_ID", "00000000-0000-0000-0000-000000000001")
    monkeypatch.setattr(config, "AZURE_CLIENT_ID", "00000000-0000-0000-0000-000000000002")
    monkeypatch.setattr(config, "AZURE_FEDERATED_TOKEN_FILE", str(token_file))
    monkeypatch.setattr(config, "AZURE_AUTHORITY_HOST", "https://login.microsoftonline.com")
    return token_file


def _configure_azure_storage(monkeypatch, tmp_path: Path, *, account_url=ACCOUNT_URL, public_url="", enabled=True):
    _configure_azure_identity(monkeypatch, tmp_path, enabled=enabled)
    monkeypatch.setattr(config, "STORAGE_BACKEND", "azure_blob")
    monkeypatch.setattr(config, "AZURE_STORAGE_ACCOUNT_URL", account_url)
    monkeypatch.setattr(config, "AZURE_STORAGE_PUBLIC_URL", public_url)
    monkeypatch.setattr(config, "S3_DOCUMENTS_BUCKET", "documents")
    monkeypatch.setattr(config, "S3_ENDPOINT_URL", "")
    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", False)
    monkeypatch.setattr(config, "AWS_ACCESS_KEY_ID", None)
    monkeypatch.setattr(config, "AWS_SECRET_ACCESS_KEY", None)


# --------------------------------------------------------------------------- #
# Config surface
# --------------------------------------------------------------------------- #


def test_azure_settings_exist_with_safe_defaults_and_are_in_config_surface():
    expected = {
        "STORAGE_BACKEND",
        "AZURE_STORAGE_ACCOUNT_URL",
        "AZURE_STORAGE_PUBLIC_URL",
        "AZURE_USE_WORKLOAD_IDENTITY",
        "AZURE_TENANT_ID",
        "AZURE_CLIENT_ID",
        "AZURE_FEDERATED_TOKEN_FILE",
        "AZURE_AUTHORITY_HOST",
    }
    for name in expected:
        assert hasattr(config, name), f"missing config.{name}"
    assert not hasattr(config, "AZURE_FOUNDRY_USE_MANAGED_IDENTITY")
    surface = json.loads((ORCHESTRATOR / "reports" / "config-surface.json").read_text())["settings"]
    assert expected <= set(surface)
    assert "AZURE_FOUNDRY_USE_MANAGED_IDENTITY" not in surface
    assert surface == sorted(surface)


# --------------------------------------------------------------------------- #
# Entra Workload Identity token provider
# --------------------------------------------------------------------------- #


def test_entra_token_exchange_caches_per_scope(monkeypatch, tmp_path):
    _configure_azure_identity(monkeypatch, tmp_path)
    calls = []

    def fake_post(url, data=None, timeout=None):
        calls.append((url, dict(data)))
        scope = data["scope"]
        return httpx.Response(200, json={"access_token": f"tok-for-{scope}", "expires_in": 3600})

    monkeypatch.setattr(az_id.httpx, "post", fake_post)

    t1 = get_azure_token(FOUNDRY_SCOPE)
    t2 = get_azure_token(FOUNDRY_SCOPE)
    t3 = get_azure_token(STORAGE_SCOPE)

    assert t1 == t2 == f"tok-for-{FOUNDRY_SCOPE}"
    assert t3 == f"tok-for-{STORAGE_SCOPE}"
    assert len(calls) == 2
    assert calls[0][0] == "https://login.microsoftonline.com/00000000-0000-0000-0000-000000000001/oauth2/v2.0/token"
    assert calls[0][1]["client_assertion"] == "eyJ.fake.jwt"
    assert calls[0][1]["grant_type"] == "client_credentials"


def test_entra_token_missing_env_raises_clear_error(monkeypatch):
    monkeypatch.setattr(config, "AZURE_TENANT_ID", "")
    monkeypatch.setattr(config, "AZURE_CLIENT_ID", "")
    monkeypatch.setattr(config, "AZURE_FEDERATED_TOKEN_FILE", "")
    with pytest.raises(AzureIdentityError, match="AZURE_TENANT_ID"):
        get_azure_token(FOUNDRY_SCOPE)


def test_entra_token_http_failure_raises_without_leaking_jwt(monkeypatch, tmp_path):
    _configure_azure_identity(monkeypatch, tmp_path, jwt="super-secret-sa-jwt")
    monkeypatch.setattr(
        az_id.httpx,
        "post",
        lambda *a, **kw: httpx.Response(401, json={"error": "invalid_client", "error_codes": [70021]}),
    )
    with pytest.raises(AzureIdentityError, match=r"HTTP 401.*invalid_client.*AADSTS70021") as excinfo:
        get_azure_token(FOUNDRY_SCOPE)
    assert "super-secret-sa-jwt" not in str(excinfo.value)

    monkeypatch.setattr(az_id.httpx, "post", lambda *a, **kw: httpx.Response(200, text="<html>proxy error</html>"))
    with pytest.raises(AzureIdentityError, match="non-JSON"):
        get_azure_token(FOUNDRY_SCOPE)


# --------------------------------------------------------------------------- #
# Azure Blob Storage adapter (S3-compatible)
# --------------------------------------------------------------------------- #


def test_storage_factory_selects_azure_blob_without_touching_boto3(monkeypatch, tmp_path):
    boto_called = []
    monkeypatch.setattr(boto3, "client", lambda *a, **kw: boto_called.append((a, kw)))
    _configure_azure_storage(monkeypatch, tmp_path, public_url=PUBLIC_ACCOUNT_URL)

    assert is_storage_configured() is True
    client = get_s3_client()
    pub = get_public_s3_client()

    assert isinstance(client, AzureBlobClient)
    assert isinstance(pub, AzureBlobClient)
    assert pub is not client
    assert get_s3_client() is client
    assert ensure_bucket("documents") is False
    assert boto_called == []


def test_storage_factory_refuses_incomplete_azure_blob_config(monkeypatch, tmp_path):
    _configure_azure_storage(monkeypatch, tmp_path, account_url="", enabled=True)
    assert is_storage_configured() is False
    with pytest.raises(StorageNotConfigured, match="STORAGE_BACKEND=azure_blob"):
        get_s3_client()


class _FakeAzureBlobServer:
    """In-memory Azure Blob REST API mock for httpx.MockTransport."""

    LAST_MOD = "Sat, 05 Dec 2026 09:00:00 GMT"

    def __init__(self) -> None:
        self.blobs: dict[tuple[str, str], tuple[bytes, str, dict[str, str]]] = {}
        self.udk_key_b64 = base64.b64encode(b"0123456789abcdef0123456789abcdef").decode("ascii")
        self.udk_calls = 0
        self.udk_expiries: list[str] = []
        self.pending_copy_polls: dict[tuple[str, str], list[str]] = {}
        self.fail_next_statuses: list[int] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer test-storage-token"
        assert request.headers.get("x-ms-version") == "2023-11-03"
        if self.fail_next_statuses:
            return httpx.Response(self.fail_next_statuses.pop(0))
        qs = parse_qs(request.url.query.decode("ascii"))
        if request.method == "POST" and qs.get("comp") == ["userdelegationkey"]:
            return self._handle_udk(request)
        parts = request.url.path.lstrip("/").split("/", 1)
        container, key = parts[0], (parts[1] if len(parts) > 1 else "")
        if request.method == "HEAD" and qs.get("restype") == ["container"]:
            return httpx.Response(200 if container == "documents" else 404, headers={"x-ms-error-code": "ContainerNotFound"})
        if request.method == "GET" and qs.get("comp") == ["list"]:
            return self._handle_list(container, qs)
        if request.method == "PUT":
            return self._handle_put(container, key, request)
        if request.method in ("GET", "HEAD"):
            return self._handle_read(container, key, request)
        if request.method == "DELETE":
            existed = self.blobs.pop((container, key), None) is not None
            return httpx.Response(202 if existed else 404)
        return httpx.Response(400)

    def _handle_udk(self, request: httpx.Request) -> httpx.Response:
        self.udk_calls += 1
        req_xml = ET.fromstring(request.content)
        start = req_xml.findtext("Start") or "2026-12-05T00:00:00Z"
        expiry = req_xml.findtext("Expiry") or "2026-12-05T12:00:00Z"
        self.udk_expiries.append(expiry)
        xml = (
            "<UserDelegationKey>"
            f"<SignedOid>oid-1</SignedOid><SignedTid>tid-1</SignedTid>"
            f"<SignedStart>{start}</SignedStart><SignedExpiry>{expiry}</SignedExpiry>"
            f"<SignedService>b</SignedService><SignedVersion>2023-11-03</SignedVersion>"
            f"<Value>{self.udk_key_b64}</Value>"
            "</UserDelegationKey>"
        )
        return httpx.Response(200, content=xml.encode())

    def _handle_list(self, container: str, qs: dict[str, list[str]]) -> httpx.Response:
        prefix = (qs.get("prefix") or [""])[0]
        maxresults = int((qs.get("maxresults") or ["1000"])[0])
        start_idx = int((qs.get("marker") or ["0"])[0])
        matched = [
            (k, d) for (c, k), (d, _, _) in sorted(self.blobs.items())
            if c == container and k.startswith(prefix)
        ]
        page = matched[start_idx : start_idx + maxresults]
        next_marker = str(start_idx + maxresults) if start_idx + maxresults < len(matched) else ""
        items = "".join(
            f"<Blob><Name>{k}</Name><Properties>"
            f"<Content-Length>{len(d)}</Content-Length>"
            f"<Last-Modified>{self.LAST_MOD}</Last-Modified>"
            f"</Properties></Blob>"
            for k, d in page
        )
        xml = f"<EnumerationResults><Blobs>{items}</Blobs><NextMarker>{next_marker}</NextMarker></EnumerationResults>"
        return httpx.Response(200, content=xml.encode())

    def _handle_put(self, container: str, key: str, request: httpx.Request) -> httpx.Response:
        if "x-ms-copy-source" in request.headers:
            sc, sk = urlsplit(request.headers["x-ms-copy-source"]).path.lstrip("/").split("/", 1)
            self.blobs[(container, key)] = self.blobs[(sc, sk)]
            queue = self.pending_copy_polls.get((container, key))
            copy_status = queue.pop(0) if queue else "success"
            return httpx.Response(202, headers={"etag": '"copied"', "x-ms-copy-status": copy_status})
        meta = {k[10:]: v for k, v in request.headers.items() if k.lower().startswith("x-ms-meta-")}
        self.blobs[(container, key)] = (request.content, request.headers.get("content-type", "application/octet-stream"), meta)
        return httpx.Response(201, headers={"etag": '"etag-1"'})

    def _handle_read(self, container: str, key: str, request: httpx.Request) -> httpx.Response:
        if (container, key) not in self.blobs:
            return httpx.Response(404, headers={"x-ms-error-code": "BlobNotFound"})
        data, ct, meta = self.blobs[(container, key)]
        hdrs = {
            "content-type": ct,
            "etag": '"etag-1"',
            "last-modified": self.LAST_MOD,
            **{f"x-ms-meta-{k}": v for k, v in meta.items()},
        }
        queue = self.pending_copy_polls.get((container, key))
        if request.method == "HEAD" and queue:
            hdrs["x-ms-copy-status"] = queue.pop(0)
        rng = request.headers.get("range")
        if request.method == "GET" and rng:
            start_s, end_s = rng.removeprefix("bytes=").split("-", 1)
            start, end = int(start_s), (int(end_s) if end_s else len(data) - 1)
            if start >= len(data) or start > end:
                return httpx.Response(416, headers={"x-ms-error-code": "InvalidRange"})
            sliced = data[start : end + 1]
            hdrs["content-length"] = str(len(sliced))
            hdrs["content-range"] = f"bytes {start}-{min(end, len(data) - 1)}/{len(data)}"
            return httpx.Response(206, content=sliced, headers=hdrs)
        hdrs["content-length"] = str(len(data))
        return httpx.Response(200, content=b"" if request.method == "HEAD" else data, headers=hdrs)


def test_azure_blob_crud_list_copy_and_presign(tmp_path):
    server = _FakeAzureBlobServer()
    client = AzureBlobClient(
        account_url=ACCOUNT_URL,
        token_provider=lambda: "test-storage-token",
        http_client=httpx.Client(transport=httpx.MockTransport(server.handle)),
    )

    client.head_bucket(Bucket="documents")
    with pytest.raises(ClientError) as missing_bucket:
        client.head_bucket(Bucket="missing")
    assert missing_bucket.value.response["Error"]["Code"] == "404"

    with pytest.raises(ClientError) as missing_head_obj:
        client.head_object(Bucket="documents", Key="ws/does-not-exist.txt")
    assert missing_head_obj.value.response["Error"]["Code"] == "404"

    client.put_object(Bucket="documents", Key="ws/a.txt", Body=b"hello world", ContentType="text/plain", Metadata={"owner": "u1"})
    head = client.head_object(Bucket="documents", Key="ws/a.txt")
    assert head["ContentLength"] == 11 and head["Metadata"]["owner"] == "u1"

    got = client.get_object(Bucket="documents", Key="ws/a.txt")
    assert b"".join(got["Body"].iter_chunks(4)) == b"hello world"

    client.copy_object(Bucket="documents", Key="ws/b.txt", CopySource={"Bucket": "documents", "Key": "ws/a.txt"})
    listed = client.list_objects_v2(Bucket="documents", Prefix="ws/")
    assert [o["Key"] for o in listed["Contents"]] == ["ws/a.txt", "ws/b.txt"]

    dl = tmp_path / "out.txt"
    client.download_file("documents", "ws/b.txt", str(dl))
    assert dl.read_bytes() == b"hello world"

    url1 = client.generate_presigned_url(
        "get_object",
        Params={"Bucket": "documents", "Key": "ws/a.txt", "ResponseContentDisposition": "inline"},
        ExpiresIn=600,
    )
    url2 = client.generate_presigned_url("get_object", Params={"Bucket": "documents", "Key": "ws/b.txt"}, ExpiresIn=600)
    assert server.udk_calls == 1, "User Delegation Key must be cached across presigns"
    qs1 = parse_qs(urlsplit(url1).query)
    assert qs1["sv"] == ["2023-11-03"] and qs1["sr"] == ["b"] and qs1["sp"] == ["r"]
    assert qs1["skoid"] == ["oid-1"] and qs1["rscd"] == ["inline"] and qs1["sig"][0]
    assert url2.startswith(f"{ACCOUNT_URL}/documents/ws/b.txt?")

    client.delete_objects(Bucket="documents", Delete={"Objects": [{"Key": "ws/a.txt"}, {"Key": "ws/b.txt"}]})
    with pytest.raises(ClientError) as missing_obj:
        client.get_object(Bucket="documents", Key="ws/a.txt")
    assert missing_obj.value.response["Error"]["Code"] == "NoSuchKey"


def test_xml_parser_rejects_doctype():
    with pytest.raises(ValueError, match="DTD"):
        _parse_xml_safe(b'<!DOCTYPE foo><EnumerationResults/>')
    with pytest.raises(ValueError, match="DTD"):
        _parse_xml_safe(b'<!doctype foo><EnumerationResults/>')


def _expected_2023_11_03_sas_sig(udk_key_b64: str, qs: dict[str, list[str]], account: str, bucket: str, key: str) -> str:
    """Compute the exact Azure Storage 2023-11-03 User Delegation SAS HMAC-SHA256 signature."""
    sts = "\n".join([
        qs["sp"][0], qs["st"][0], qs["se"][0], f"/blob/{account}/{bucket}/{key}",
        qs["skoid"][0], qs["sktid"][0], qs["skt"][0], qs["ske"][0], qs["sks"][0], qs["skv"][0],
        "", "", "", "", qs["spr"][0], qs["sv"][0], qs["sr"][0],
        "", "", "", (qs.get("rscd") or [""])[0], "", "", (qs.get("rsct") or [""])[0],
    ])
    return base64.b64encode(hmac.new(base64.b64decode(udk_key_b64), sts.encode("utf-8"), hashlib.sha256).digest()).decode("ascii")


def test_azure_blob_presign_known_answer_2023_11_03_udk_ttl_and_method_guard(monkeypatch):
    import core.storage.azure_blob as ab

    # Known-Answer-Test (KAT): exact signature produced by official azure-storage-blob==12.19.0
    # generate_blob_sas(sv=2023-11-03) for account=strev1dt000001, container=documents,
    # blob=ws/report.pdf, st=2026-12-05T01:00:00Z, se=2026-12-05T02:00:00Z, rscd=attachment,
    # rsct=application/pdf, skoid=11111111-2222-3333-4444-555555555555,
    # sktid=aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee, skt=2026-12-05T00:00:00Z, ske=2026-12-05T12:00:00Z.
    expected_official_sdk_sig = "pwt+zwk4jOtUKuBE+MhDUgUJZU4/H7kyvBdT4Q+323M="

    server = _FakeAzureBlobServer()

    def fixed_udk_handler(request: httpx.Request) -> httpx.Response:
        qs = parse_qs(request.url.query.decode("ascii"))
        if request.method == "POST" and qs.get("comp") == ["userdelegationkey"]:
            server.udk_calls += 1
            req_xml = ET.fromstring(request.content)
            expiry = req_xml.findtext("Expiry") or "2026-12-05T12:00:00Z"
            start = "2026-12-05T00:00:00Z" if server.udk_calls == 1 else (req_xml.findtext("Start") or "2026-12-05T00:00:00Z")
            ske = "2026-12-05T12:00:00Z" if server.udk_calls == 1 else expiry
            xml = (
                "<UserDelegationKey>"
                "<SignedOid>11111111-2222-3333-4444-555555555555</SignedOid>"
                "<SignedTid>aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee</SignedTid>"
                f"<SignedStart>{start}</SignedStart><SignedExpiry>{ske}</SignedExpiry>"
                "<SignedService>b</SignedService><SignedVersion>2023-11-03</SignedVersion>"
                f"<Value>{server.udk_key_b64}</Value>"
                "</UserDelegationKey>"
            )
            return httpx.Response(200, content=xml.encode())
        return server.handle(request)

    # Freeze clock at 01:02:00Z with ExpiresIn=3480 -> st=01:00:00Z, se=02:00:00Z.
    monkeypatch.setattr(ab, "_utc_now", lambda: datetime(2026, 12, 5, 1, 2, 0, tzinfo=timezone.utc))
    client = AzureBlobClient(
        account_url=ACCOUNT_URL,
        public_url="https://files.example.com",
        token_provider=lambda: "test-storage-token",
        http_client=httpx.Client(transport=httpx.MockTransport(fixed_udk_handler)),
    )

    url_kat = client.generate_presigned_url(
        "get_object",
        Params={"Bucket": "documents", "Key": "ws/report.pdf", "ResponseContentDisposition": "attachment", "ResponseContentType": "application/pdf"},
        ExpiresIn=3480,
    )
    assert url_kat.startswith("https://files.example.com/documents/ws/report.pdf?")
    qs = parse_qs(urlsplit(url_kat).query)
    assert qs["sig"][0] == expected_official_sdk_sig
    assert server.udk_calls == 1

    # Requesting a 24h SAS exceeds the 12h default UDK and must mint a longer-lived UDK.
    url_24h = client.generate_presigned_url("get_object", Params={"Bucket": "documents", "Key": "ws/report.pdf"}, ExpiresIn=86400)
    assert server.udk_calls == 2
    qs24 = parse_qs(urlsplit(url_24h).query)
    assert qs24["sig"][0] == _expected_2023_11_03_sas_sig(server.udk_key_b64, qs24, "strev1dt000001", "documents", "ws/report.pdf")
    client.generate_presigned_url("get_object", Params={"Bucket": "documents", "Key": "ws/other.pdf"}, ExpiresIn=3600)
    assert server.udk_calls == 2

    with pytest.raises(ValueError, match="Unsupported presigned ClientMethod"):
        client.generate_presigned_url("put_object", Params={"Bucket": "documents", "Key": "a"}, ExpiresIn=600)
    with pytest.raises(ValueError, match="Unsupported presigned ClientMethod"):
        client.generate_presigned_url("head_object", Params={"Bucket": "documents", "Key": "a"}, ExpiresIn=600)
    with pytest.raises(ValueError, match="ExpiresIn"):
        client.generate_presigned_url("get_object", Params={"Bucket": "documents", "Key": "a"}, ExpiresIn=0)
    with pytest.raises(ValueError, match="ExpiresIn"):
        client.generate_presigned_url("get_object", Params={"Bucket": "documents", "Key": "a"}, ExpiresIn=7 * 86400)


def test_azure_blob_delete_objects_collects_per_key_errors():
    server = _FakeAzureBlobServer()
    client = AzureBlobClient(
        account_url=ACCOUNT_URL,
        max_attempts=1,
        token_provider=lambda: "test-storage-token",
        http_client=httpx.Client(transport=httpx.MockTransport(server.handle)),
    )
    client.put_object(Bucket="documents", Key="ws/k1.txt", Body=b"1")
    client.put_object(Bucket="documents", Key="ws/k2.txt", Body=b"2")
    client.put_object(Bucket="documents", Key="ws/k3.txt", Body=b"3")
    # Second delete returns 403; first and third must still delete cleanly and Errors must report ws/k2.txt.
    server.fail_next_statuses = [202, 403, 202]
    res = client.delete_objects(
        Bucket="documents",
        Delete={"Objects": [{"Key": "ws/k1.txt"}, {"Key": "ws/k2.txt"}, {"Key": "ws/k3.txt"}]},
    )
    assert [d["Key"] for d in res["Deleted"]] == ["ws/k1.txt", "ws/k3.txt"]
    assert len(res["Errors"]) == 1 and res["Errors"][0]["Key"] == "ws/k2.txt"
    assert res["Errors"][0]["Code"] == "AccessDenied"


def test_azure_blob_paginator_upload_fileobj_range_and_last_modified():
    server = _FakeAzureBlobServer()
    client = AzureBlobClient(
        account_url=ACCOUNT_URL,
        token_provider=lambda: "test-storage-token",
        http_client=httpx.Client(transport=httpx.MockTransport(server.handle)),
    )
    for idx in range(5):
        client.upload_fileobj(io.BytesIO(f"payload-{idx}".encode()), "documents", f"ws/f{idx}.txt", ExtraArgs={"ContentType": "text/plain"})

    pages = list(client.get_paginator("list_objects_v2").paginate(Bucket="documents", Prefix="ws/", MaxKeys=2))
    assert len(pages) == 3
    keys = [o["Key"] for p in pages for o in p["Contents"]]
    assert keys == [f"ws/f{i}.txt" for i in range(5)]
    assert pages[0]["Contents"][0]["LastModified"] == datetime(2026, 12, 5, 9, 0, 0, tzinfo=timezone.utc)
    assert client.head_object(Bucket="documents", Key="ws/f0.txt")["LastModified"] == datetime(2026, 12, 5, 9, 0, 0, tzinfo=timezone.utc)

    part = client.get_object(Bucket="documents", Key="ws/f0.txt", Range="bytes=0-6")
    assert part["ContentRange"] == "bytes 0-6/9"
    assert part["Body"].read(3) == b"pay"
    assert part["Body"].read(4) == b"load"
    part["Body"].close()

    with pytest.raises(ClientError) as bad_range:
        client.get_object(Bucket="documents", Key="ws/f0.txt", Range="bytes=99-120")
    assert bad_range.value.response["Error"]["Code"] == "InvalidRange"
    with pytest.raises(ValueError, match="Unsupported paginator"):
        client.get_paginator("list_buckets")


def test_azure_blob_copy_polling_and_transient_retry(monkeypatch):
    import core.storage.azure_blob as ab

    monkeypatch.setattr(ab, "COPY_POLL_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(ab, "RETRY_BACKOFF_BASE_SECONDS", 0.0)
    server = _FakeAzureBlobServer()
    client = AzureBlobClient(
        account_url=ACCOUNT_URL,
        max_attempts=3,
        token_provider=lambda: "test-storage-token",
        http_client=httpx.Client(transport=httpx.MockTransport(server.handle)),
    )
    client.put_object(Bucket="documents", Key="ws/src.txt", Body=b"copy-me")

    server.pending_copy_polls[("documents", "ws/dst.txt")] = ["pending", "pending", "success"]
    copied = client.copy_object(Bucket="documents", Key="ws/dst.txt", CopySource={"Bucket": "documents", "Key": "ws/src.txt"})
    assert copied["CopyObjectResult"]["ETag"] == '"etag-1"'
    assert server.pending_copy_polls[("documents", "ws/dst.txt")] == []

    server.pending_copy_polls[("documents", "ws/fail.txt")] = ["pending", "failed"]
    with pytest.raises(ClientError) as failed_copy:
        client.copy_object(Bucket="documents", Key="ws/fail.txt", CopySource={"Bucket": "documents", "Key": "ws/src.txt"})
    assert failed_copy.value.response["Error"]["Code"] == "CopyFailed"

    # Transient 503 succeeds after retry under STANDARD (max_attempts=3), fails immediately under FAST_FAIL (1).
    server.fail_next_statuses = [503, 503]
    assert client.head_object(Bucket="documents", Key="ws/src.txt")["ContentLength"] == 7

    fast_client = AzureBlobClient(
        account_url=ACCOUNT_URL,
        max_attempts=1,
        token_provider=lambda: "test-storage-token",
        http_client=httpx.Client(transport=httpx.MockTransport(server.handle)),
    )
    server.fail_next_statuses = [503]
    with pytest.raises(ClientError) as fast_err:
        fast_client.head_object(Bucket="documents", Key="ws/src.txt")
    assert fast_err.value.response["ResponseMetadata"]["HTTPStatusCode"] == 503


def test_workload_identity_startup_refuses_static_azure_key_and_probes_container(monkeypatch, tmp_path):
    _configure_azure_storage(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "AZURE_OPENAI_API_KEY", "static-key-should-fail")
    with pytest.raises(wi.WorkloadIdentityError, match="AZURE_OPENAI_API_KEY"):
        asyncio.run(wi.verify_workload_identity())

    monkeypatch.setattr(config, "AZURE_OPENAI_API_KEY", None)
    probed = []

    class _FakeBlob:
        def head_bucket(self, *, Bucket):
            probed.append(Bucket)

    monkeypatch.setattr(wi, "get_s3_client", lambda profile=FAST_FAIL: _FakeBlob())
    asyncio.run(wi.verify_workload_identity())
    assert probed == ["documents"]

    class _DeniedBlob:
        def head_bucket(self, *, Bucket):
            raise ClientError({"Error": {"Code": "AccessDenied", "Message": "denied"}}, "HeadBucket")

    monkeypatch.setattr(wi, "get_s3_client", lambda profile=FAST_FAIL: _DeniedBlob())
    with pytest.raises(wi.WorkloadIdentityError, match="AZURE_USE_WORKLOAD_IDENTITY") as probe_err:
        asyncio.run(wi.verify_workload_identity())
    assert "AWS_USE_WORKLOAD_IDENTITY" not in str(probe_err.value)


# --------------------------------------------------------------------------- #
# Microsoft Foundry Entra Workload Identity auth
# --------------------------------------------------------------------------- #


def test_foundry_workload_identity_resolver_and_live_bearer_refresh(monkeypatch, tmp_path):
    _configure_azure_identity(monkeypatch, tmp_path, enabled=True)
    monkeypatch.setattr(config, "AZURE_OPENAI_API_KEY", None)
    monkeypatch.setattr(config, "AZURE_OPENAI_ENDPOINT", FOUNDRY_ENDPOINT)
    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", False)

    assert registry.runs_on_workload_identity("azure") is True
    assert registry.install_lane("azure") == registry.INSTALL_LANE_ROLE
    assert registry.workload_identity_region("azure", on_role=True) == FOUNDRY_ENDPOINT
    assert registry.workload_identity_region(
        "azure", "https://workspace-byok.openai.azure.com", on_role=False
    ) == "https://workspace-byok.openai.azure.com"

    resolved = key_resolver._role_key("azure", "test-agent", own_key_lookup_failed=False)
    assert resolved is not None
    assert key_resolver.is_workload_identity(resolved) is True
    assert key_resolver.carries_calls(resolved) is True
    assert resolved.api_key == ""
    assert resolved.base_url == FOUNDRY_ENDPOINT

    # Prove AzureProvider builds a real OpenAI client sending dynamic Entra Bearer tokens with zero static key.
    seen_headers = []
    monkeypatch.setattr(
        az_id.httpx,
        "post",
        lambda *a, **kw: httpx.Response(200, json={"access_token": "entra-foundry-bearer-1", "expires_in": 3600}),
    )

    def foundry_handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append((str(request.url), request.headers.get("authorization")))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-5.4-mini",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            },
        )

    mock_http = httpx.Client(transport=httpx.MockTransport(foundry_handler))
    monkeypatch.setattr(
        "core.llm.byok_endpoint.pinned_kwargs",
        lambda endpoint_from_key, timeout: {"http_client": mock_http},
    )

    llm_cfg = LLMConfig(
        provider=LLMProvider.AZURE,
        model="gpt-5-4-mini",
        api_key="",
        base_url=FOUNDRY_ENDPOINT,
        workload_identity=True,
    )
    provider = azure_client.AzureProvider(llm_cfg)
    reply = provider.generate_response_sync([{"role": "user", "content": "ping"}])
    assert reply.content == "ok"
    assert seen_headers == [
        (f"{FOUNDRY_ENDPOINT}/openai/v1/chat/completions", "Bearer entra-foundry-bearer-1"),
    ]


def test_foundry_workload_identity_never_sends_install_token_to_non_install_endpoint(monkeypatch, tmp_path):
    _configure_azure_identity(monkeypatch, tmp_path, enabled=True)
    monkeypatch.setattr(config, "AZURE_OPENAI_API_KEY", None)
    monkeypatch.setattr(config, "AZURE_OPENAI_ENDPOINT", FOUNDRY_ENDPOINT)

    token_calls = []
    monkeypatch.setattr(az_id, "foundry_token_provider", lambda: (token_calls.append("called") or (lambda: "should-never-run")))

    # Role-marked config pointing at a different host MUST refuse client init, never attach install Entra token.
    wrong_host = azure_client.AzureProvider(
        LLMConfig(
            provider=LLMProvider.AZURE,
            model="gpt-5-4-mini",
            api_key="",
            base_url="https://attacker-or-byok.openai.azure.com",
            workload_identity=True,
        )
    )
    assert wrong_host.client is None

    # Config marked endpoint_from_key=True even with same URL and empty key MUST NOT attach install Entra token.
    from_key = azure_client.AzureProvider(
        LLMConfig(
            provider=LLMProvider.AZURE,
            model="gpt-5-4-mini",
            api_key="",
            base_url=FOUNDRY_ENDPOINT,
            endpoint_from_key=True,
            workload_identity=True,
        )
    )
    assert from_key.client is None
    assert token_calls == []
