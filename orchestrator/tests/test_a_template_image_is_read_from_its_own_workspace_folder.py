"""A block template's local image is read only from the rendering workspace's own folder.

The document store keeps each workspace's files under ``<root>/<workspace_id>/``. A
Word or Excel render reads a template's local image (``source: upload``) and a local
logo from the rendering workspace's folder only: a path into another workspace's
folder prints the image's alt text, and with no workspace nothing local is read.
``data:`` and http(s) images are unchanged.

Pure at the boundary: a tmp storage root, no database.
"""
from __future__ import annotations

import re
import struct
import zipfile
import zlib
from pathlib import Path
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from config import config
from modules.documents.blocks import render_document_docx, validate_blocks
from modules.documents.blocks.docx_renderer import _safe_image_bytes
from modules.documents.brand_kit import get_brand_kit
from modules.documents.xlsx_render import write_xlsx
from services.brand_rules import brand_assets, forget_cached_kits

WS = UUID("00000000-0000-0000-0000-00000000a1a1")
OTHER_WS = UUID("00000000-0000-0000-0000-00000000b2b2")
OWN_PHOTO = f"{WS}/uploads/photo.png"
OTHER_LOGO = f"{OTHER_WS}/brand/logo.png"
ALT = "Team photo"
SHEET = {"columns": ["Coffee", "Kg left"], "rows": [["Kirinyaga", 41]]}


def _png(side: int = 8) -> bytes:
    """A real (tiny, opaque grey) PNG: signature, IHDR, IDAT, IEND."""
    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

    rows = b"".join(b"\x00" + b"\x80\x80\x80" * side for _ in range(side))
    header = struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


@pytest.fixture
def storage(tmp_path, monkeypatch) -> Path:
    """A storage root holding one image in this workspace's folder and one in another's."""
    monkeypatch.setattr(config, "DOCUMENT_STORAGE_DIR", str(tmp_path), raising=False)
    for relative in (OWN_PHOTO, OTHER_LOGO):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_bytes(_png())
    return tmp_path


def _word_pictures(src: str) -> tuple[int, str]:
    pytest.importorskip("docx")
    doc = validate_blocks({"blocks": [{"type": "image", "id": "photo", "source": "upload", "src": src, "alt": ALT}]})
    xml = render_document_docx(doc, {}, get_brand_kit(None), workspace_id=WS).document.element.body.xml
    return len(re.findall(r"<pic:pic[\s>]", xml)), xml


def test_a_word_render_embeds_an_image_from_its_own_workspace_folder(storage):
    pictures, _ = _word_pictures(OWN_PHOTO)
    assert pictures == 1


def test_a_word_render_prints_the_alt_text_for_another_workspaces_image(storage):
    pictures, xml = _word_pictures(OTHER_LOGO)
    assert pictures == 0 and ALT in xml


def test_a_local_image_is_read_only_with_its_own_workspace(storage):
    assert _safe_image_bytes(OWN_PHOTO, WS).read() == _png()
    assert _safe_image_bytes(OTHER_LOGO, WS) is None
    assert _safe_image_bytes(f"{WS}/../{OTHER_LOGO}", WS) is None
    assert _safe_image_bytes(OWN_PHOTO) is None  # no workspace: nothing local is read


def _sheet_media(tmp_path: Path, logo: str) -> list:
    """The pictures in the sheet ``write_xlsx`` writes for this workspace, its kit's logo at ``logo``."""
    pytest.importorskip("xlsxwriter")
    settings = {"brand_kit": {"name": "Harbourline Coffee Roasters"}}
    forget_cached_kits()
    db = NS(get=lambda model, key: NS(settings=settings), query=lambda *a, **k: None)
    brand = {**brand_assets(db, WS), "logo": logo}
    forget_cached_kits()
    path = tmp_path / "sheet.xlsx"
    write_xlsx(str(path), "Stock", SHEET, brand, workspace_id=WS)
    with zipfile.ZipFile(path) as book:
        return [name for name in book.namelist() if name.startswith("xl/media/")]


def test_a_spreadsheet_takes_a_logo_from_its_own_workspace_folder(storage):
    assert _sheet_media(storage, OWN_PHOTO) == ["xl/media/image1.png"]


def test_a_spreadsheet_leaves_out_a_logo_from_another_workspaces_folder(storage):
    assert _sheet_media(storage, OTHER_LOGO) == []
