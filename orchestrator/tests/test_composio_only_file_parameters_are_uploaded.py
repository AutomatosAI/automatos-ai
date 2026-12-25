"""Only a call's file parameters are uploaded to Composio, and a file that can't be stops the call.

A post whose text is a bare link had that text fetched and replaced by a file, and a file
that could not be uploaded was logged and the post sent without it, reported as a success.
Pure: Composio's upload and the workspace's files are faked.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from core.composio import file_uploads, tool_executor, upload_spec

LINK = "https://harvest.example/club"
PHOTO = "https://files.example/card.png"


@pytest.fixture
def uploaded(monkeypatch):
    """The links and the files' contents Composio was handed; ``fail`` in a link is refused."""
    seen = []

    class Uploadable:
        @staticmethod
        def from_url(*, url, **_):
            if "fail" in url:
                raise RuntimeError("404 not found")
            seen.append(url)
            return SimpleNamespace(s3key="key", model_dump=lambda: {"s3key": url})

        @staticmethod
        def from_path(*, file, **_):
            seen.append(file.read_bytes())
            return SimpleNamespace(s3key="key", model_dump=lambda: {"s3key": file.suffix})

    monkeypatch.setattr(upload_spec, "_file_uploadable_class", lambda: Uploadable)
    monkeypatch.setattr(file_uploads, "get_composio_client", lambda: SimpleNamespace(composio=SimpleNamespace(client="http")))
    return seen


def _workspace_answers(monkeypatch, answer):
    async def download_file(self, path):
        return answer

    monkeypatch.setattr("core.workspace_client.WorkspaceClient.download_file", download_file)


def _resolve(action, params):
    return asyncio.run(file_uploads.resolve_file_uploads(action, params, uuid4()))


@pytest.mark.parametrize("params", [
    {"commentary": LINK},
    {"text": PHOTO, "media_type": "image/png"},
    {"shareMedia": [{"originalUrl": LINK, "title": "Club"}]},
    {"media": [{"s3key": "already-there", "url": PHOTO}]},
])
def test_text_and_files_already_there_are_sent_as_given(uploaded, params):
    assert _resolve("LINKEDIN_CREATE_SHARE", params) == (params, [])
    assert uploaded == []


@pytest.mark.parametrize("name", ["media", "image", "mediaUrls", "image_path", "shareMedia"])
def test_a_file_parameter_is_uploaded_and_the_callers_params_are_not_changed(uploaded, name):
    params = {name: PHOTO, "text": LINK}

    converted, _ = _resolve("TWITTER_UPLOAD_MEDIA", params)

    assert converted == {name: {"s3key": PHOTO}, "text": LINK}
    assert params == {name: PHOTO, "text": LINK}


def test_each_file_of_a_list_is_uploaded(uploaded):
    converted, _ = _resolve("TWITTER_UPLOAD_MEDIA", {"media": [PHOTO, {"url": PHOTO}, "urn:li:image:1"]})

    assert converted == {"media": [{"s3key": PHOTO}, {"s3key": PHOTO}, "urn:li:image:1"]}


def test_a_workspace_file_is_uploaded_from_a_temporary_copy(uploaded, monkeypatch):
    _workspace_answers(monkeypatch, {"success": True, "content": b"png"})

    converted, temp_files = _resolve("TWITTER_UPLOAD_MEDIA", {"media": "posts/card.png"})

    assert (converted, uploaded) == ({"media": {"s3key": ".png"}}, [b"png"])
    file_uploads.remove_temp_files(temp_files)
    assert len(temp_files) == 1 and not temp_files[0].exists()


def test_a_file_that_cannot_be_uploaded_stops_the_call_and_leaves_no_copy(uploaded, monkeypatch):
    _workspace_answers(monkeypatch, {"success": True, "content": b"png"})
    removed = MagicMock(wraps=file_uploads.remove_temp_files)
    monkeypatch.setattr(file_uploads, "remove_temp_files", removed)

    with pytest.raises(upload_spec.FileUploadFailed, match=r"media\[1\]"):
        _resolve("TWITTER_UPLOAD_MEDIA", {"media": ["posts/card.png", "https://files.example/fail.png"]})
    (copies,) = removed.call_args.args
    assert len(copies) == 1 and not copies[0].exists()


def test_a_workspace_file_that_cannot_be_read_stops_the_call(uploaded, monkeypatch):
    _workspace_answers(monkeypatch, {"success": False, "error": "no such file"})

    with pytest.raises(upload_spec.FileUploadFailed, match="no such file"):
        _resolve("TWITTER_UPLOAD_MEDIA", {"media": "posts/card.png"})


def test_the_executor_reports_the_failed_file_and_runs_nothing(uploaded, monkeypatch):
    async def allowed(*args, **kwargs):
        return None

    monkeypatch.setattr("core.composio.gate.composio_disabled_reason", lambda: None)
    monkeypatch.setattr(tool_executor, "composio_action_denial_async", allowed)
    monkeypatch.setattr(tool_executor, "post_action_refusal", allowed)
    client = MagicMock(name="client")
    executor = tool_executor.ComposioToolExecutor(db=None, client=client)
    monkeypatch.setattr(executor, "get_entity_for_workspace", lambda workspace_id: {"composio_entity_id": "entity-1"})

    result = asyncio.run(executor.execute(
        "TWITTER_UPLOAD_MEDIA", {"media": "https://files.example/fail.png"}, agent_id=1, workspace_id=uuid4(),
        app_name="TWITTER", skip_validation=True,
    ))

    assert (result["success"], result["error_type"]) == (False, upload_spec.ERROR_TYPE_FILE_UPLOAD)
    client.execute_action.assert_not_called()
