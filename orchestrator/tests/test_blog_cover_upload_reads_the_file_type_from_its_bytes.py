"""POST /api/blog/cover-image/upload keeps a file only when its first bytes say it is a PNG, JPEG, WebP or GIF.

The label the browser sends is checked first, as before; then the bytes are read (``detect_mime``). A file whose
bytes are not one of the four image types is refused with 415 and nothing is saved; an image is saved, and
answered, as the type its bytes say.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
NOT_AN_IMAGE_BYTES = b"<html><body>a page, labelled as a picture</body></html>"


def _store(monkeypatch):
    import core.services.image_store as image_store

    store = NS(save_image=AsyncMock(return_value="img-1"))
    monkeypatch.setattr(image_store, "get_image_store", lambda: store)
    return store


def _upload(content_type, data):
    from api.blog import upload_cover_image

    upload = NS(content_type=content_type, read=AsyncMock(return_value=data))
    return asyncio.run(upload_cover_image(file=upload, ctx=NS(workspace_id=uuid4())))


def test_a_file_whose_bytes_are_not_an_image_is_refused_and_nothing_is_saved(monkeypatch):
    from fastapi import HTTPException

    from api.blog import NOT_AN_IMAGE

    store = _store(monkeypatch)
    with pytest.raises(HTTPException) as refused:
        _upload("image/png", NOT_AN_IMAGE_BYTES)
    assert (refused.value.status_code, refused.value.detail) == (415, NOT_AN_IMAGE)
    store.save_image.assert_not_awaited()


def test_an_image_is_saved_as_the_type_its_bytes_say(monkeypatch):
    store = _store(monkeypatch)
    answer = _upload("image/jpg", PNG)
    assert store.save_image.await_args.kwargs["mime_type"] == "image/png"
    assert answer["content_type"] == "image/png" and answer["image_id"] == "img-1"
