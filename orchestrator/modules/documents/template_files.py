"""An uploaded Word template's file: each upload under a name of its own, with a copy in object storage.

The file was kept under the name it was uploaded with, so a second ``template.docx`` replaced
the first template's file and every document made from the first took the second's layout. It
was also kept only on the container's disk, so where that disk does not outlive a deploy the
template stayed listed and could no longer be used.

* :func:`store_template_file` writes an upload to ``<workspace>/templates/<random>.docx`` under
  the document store and copies it to object storage when that is configured (the brand files'
  store, ``brand_logo.store_brand_file``).
* :func:`restore_template_file` brings that copy back before a document is made, when this
  container does not have the file.

A template uploaded before this keeps its path and works as it did: it has no copy to bring back.
"""
from __future__ import annotations

import os
from typing import Optional
from uuid import UUID, uuid4

from config import config
from modules.documents.brand_logo import load_brand_file, store_brand_file

TEMPLATES_SUBDIR = "templates"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
# The most an upload's whole request may hold (MAX_UPLOAD_SIZE in main.py), so no stored template is over it.
MAX_TEMPLATE_BYTES = 50 * 1024 * 1024


def _stored_path(workspace_id: UUID, name: str) -> str:
    """The template's path in the document store, as the store's functions take it."""
    return f"{workspace_id}/{TEMPLATES_SUBDIR}/{name}"


def _file_path(workspace_id: UUID, name: str) -> str:
    """The template's path on disk, as its row records it (``template_file_path``)."""
    return os.path.join(config.DOCUMENT_STORAGE_DIR, str(workspace_id), TEMPLATES_SUBDIR, name)


def store_template_file(workspace_id: UUID, data: bytes) -> str:
    """Keep an uploaded .docx under a name no other upload has; its path on disk."""
    name = f"{uuid4().hex}.docx"
    store_brand_file(_stored_path(workspace_id, name), data, DOCX_MIME)
    return _file_path(workspace_id, name)


def restore_template_file(workspace_id: UUID, file_path: Optional[str]) -> None:
    """Fetch the template at ``file_path`` from object storage when this container's disk lacks it.

    Only a path in ``workspace_id``'s own templates folder is fetched. With no copy to fetch
    nothing is written, and the render says the file is missing."""
    if not file_path or os.path.exists(file_path):
        return
    name = os.path.basename(file_path)
    if file_path == _file_path(workspace_id, name):
        load_brand_file(_stored_path(workspace_id, name), MAX_TEMPLATE_BYTES)


__all__ = ["MAX_TEMPLATE_BYTES", "restore_template_file", "store_template_file"]
