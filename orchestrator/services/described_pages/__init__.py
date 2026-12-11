"""What remains of ``automatos-page/v1``'s package after PRD-300 Wave 2: ``labels.py`` alone.

A module's pages are A2UI now (``services.a2ui_pages``, ``services.module_host.page_format``), and the old format's
checks, catalogue and compare are gone. ``labels.py`` stays at this path, unchanged, because a module author's tool
outside this repository runs that file by its path (``tests/test_prd290_signed_bytes_and_key_kinds.py`` lists the
files such tools run). Its one rule, for a label a person reads, is used by ``module_host.manifest_pages``,
``module_host.room_kinds`` and ``a2ui_pages.kinds``.
"""
