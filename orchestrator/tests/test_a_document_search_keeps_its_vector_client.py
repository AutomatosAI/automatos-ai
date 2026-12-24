"""A document search on S3 Vectors makes one AWS call: the client is kept, and an index
found to be there is not set up again before every search and write.

* backends built from the same settings share one client and one set-up;
* another region, key pair, bucket, index name or dimension gets a client or a check of its own;
* an index deleted since is set up again, and the call that found it gone is made once more;
* an index whose dimension could not be read is asked about again by the next backend;
* set-up runs off the event loop, and what is kept is bounded.

Pure tests: boto3's session is replaced and every client is a fake. No AWS.
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

import modules.search.vector_store.backends.s3_vectors_backend as s3v
from config import config

SETTINGS = {
    "AWS_USE_WORKLOAD_IDENTITY": False, "AWS_ACCESS_KEY_ID": "key-one", "AWS_SECRET_ACCESS_KEY": "not-a-secret",
    "AWS_REGION": "eu-west-2", "S3_VECTORS_BUCKET": "vectors-{workspace_id}", "S3_VECTORS_INDEX_NAME": "documents",
    "S3_VECTORS_DIMENSION": 4, "S3_VECTORS_METRIC": "cosine", "S3_VECTORS_CREATE_IF_MISSING": True,
}
VECTOR = [0.1, 0.2, 0.3, 0.4]


def _error(code: str, operation: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "no"}}, operation)


def _client() -> MagicMock:
    """A client whose bucket and index are already there, holding one passage of ws-a's."""
    client = MagicMock(name="s3vectors")
    client.create_vector_bucket.side_effect = _error("ConflictException", "CreateVectorBucket")
    client.create_index.side_effect = _error("ConflictException", "CreateIndex")
    client.get_index.return_value = {"index": {"dimension": 4}}
    client.query_vectors.return_value = {"vectors": [
        {"key": "doc_7_chunk_0", "distance": 0.1, "metadata": {"workspace_id": "ws-a", "external_file_id": "7"}}]}
    return client


@pytest.fixture
def clients(monkeypatch):
    """Every client built, in order."""
    for name, value in SETTINGS.items():
        monkeypatch.setattr(config, name, value)
    built = []

    def client(service, **kwargs):
        built.append(_client())
        return built[-1]

    monkeypatch.setattr(s3v.boto3.session, "Session", lambda: NS(client=client))
    s3v.reset_kept_clients()
    yield built
    s3v.reset_kept_clients()


def _search(workspace_id: str = "ws-a"):
    return s3v.S3VectorsBackend(workspace_id=workspace_id).search(VECTOR, min_score=0.5)


def test_the_second_search_makes_the_query_and_nothing_else(clients):
    assert [hit["key"] for hit in _search()] == ["doc_7_chunk_0"]
    [client] = clients
    client.reset_mock()

    assert [hit["key"] for hit in _search()] == ["doc_7_chunk_0"]
    assert len(clients) == 1
    assert [call[0] for call in client.method_calls] == ["query_vectors"]


def test_another_workspaces_bucket_is_checked_on_its_own_with_the_same_client(clients):
    _search("ws-a")
    _search("ws-b")
    [client] = clients
    checked = [call.kwargs["vectorBucketName"] for call in client.get_index.call_args_list]
    assert checked == ["vectors-ws-a", "vectors-ws-b"]


def test_a_kept_client_never_shows_one_workspace_anothers_passages(clients, monkeypatch):
    monkeypatch.setattr(config, "S3_VECTORS_BUCKET", "one-shared-bucket")
    assert len(_search("ws-a")) == 1
    assert _search("ws-b") == []


@pytest.mark.parametrize(("setting", "value"), [("AWS_REGION", "eu-west-1"), ("AWS_ACCESS_KEY_ID", "key-two"),
                                                ("AWS_USE_WORKLOAD_IDENTITY", True)])
def test_a_changed_region_or_key_builds_a_new_client_and_checks_again(clients, monkeypatch, setting, value):
    _search()
    monkeypatch.setattr(config, setting, value)
    _search()
    assert len(clients) == 2
    clients[1].get_index.assert_called_once()


@pytest.mark.parametrize(("setting", "value"), [("S3_VECTORS_BUCKET", "elsewhere"),
                                                ("S3_VECTORS_INDEX_NAME", "documents-2")])
def test_a_changed_bucket_or_index_is_checked_again(clients, monkeypatch, setting, value):
    _search()
    monkeypatch.setattr(config, setting, value)
    _search()
    [client] = clients
    assert client.get_index.call_count == 2


def test_a_changed_dimension_is_held_against_the_index_again(clients, monkeypatch):
    _search()
    monkeypatch.setattr(config, "S3_VECTORS_DIMENSION", 8)
    with pytest.raises(s3v.IndexDimensionMismatchError):
        s3v.S3VectorsBackend(workspace_id="ws-a")._ensure_setup()


def test_an_index_deleted_since_is_set_up_again_and_the_write_is_made_once_more(clients):
    _search()
    [client] = clients
    client.reset_mock()
    client.create_index.side_effect = None
    client.put_vectors.side_effect = [_error("NotFoundException", "PutVectors"), {}]

    document = {"external_file_id": "7", "chunk_index": 0, "chunk_text": "text"}
    keys = s3v.S3VectorsBackend(workspace_id="ws-a").add_documents([document], [VECTOR])

    assert keys == ["doc_7_chunk_0"]
    client.create_index.assert_called_once()
    assert client.put_vectors.call_count == 2


def test_an_index_that_stays_gone_fails_the_write(clients):
    _search()
    clients[0].put_vectors.side_effect = _error("NotFoundException", "PutVectors")
    document = {"external_file_id": "7", "chunk_index": 0, "chunk_text": "text"}
    with pytest.raises(ClientError):
        s3v.S3VectorsBackend(workspace_id="ws-a").add_documents([document], [VECTOR])
    assert clients[0].put_vectors.call_count == 2


def test_an_index_whose_dimension_could_not_be_read_is_asked_about_again(clients):
    first = s3v.S3VectorsBackend(workspace_id="ws-a")
    [client] = clients
    client.get_index.side_effect = _error("ThrottlingException", "GetIndex")
    assert len(first.search(VECTOR)) == 1

    client.get_index.side_effect = None
    client.get_index.return_value = {"index": {"dimension": 8}}
    with pytest.raises(s3v.IndexDimensionMismatchError):
        s3v.S3VectorsBackend(workspace_id="ws-a")._ensure_setup()


def test_set_up_runs_off_the_event_loop(clients):
    backend = s3v.S3VectorsBackend(workspace_id="ws-a")
    threads = []

    def get_index(**_kwargs):
        threads.append(threading.get_ident())
        return {"index": {"dimension": 4}}

    clients[0].get_index.side_effect = get_index
    asyncio.run(backend.initialize())
    assert threads and threading.get_ident() not in threads


def test_what_is_kept_is_bounded_and_holds_no_credentials(clients, monkeypatch):
    for number in range(s3v.CLIENTS_KEPT + 3):
        monkeypatch.setattr(config, "AWS_ACCESS_KEY_ID", f"key-{number}")
        s3v.S3VectorsBackend(workspace_id="ws-a")
    assert len(s3v._clients) == s3v.CLIENTS_KEPT
    assert "key-" not in repr(list(s3v._clients)) and "not-a-secret" not in repr(list(s3v._clients))

    for number in range(s3v.INDEXES_REMEMBERED + 5):
        s3v._remember_checked(("credentials", "region", f"bucket-{number}", "documents", 4))
    assert len(s3v._checked_indexes) == s3v.INDEXES_REMEMBERED
