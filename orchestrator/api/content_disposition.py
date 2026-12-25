"""The ``Content-Disposition`` header for a file whose name a person or an agent chose."""

from __future__ import annotations

import re
from urllib.parse import quote

# What a quoted ``filename="..."`` cannot carry: anything outside printable ASCII, a quote, a backslash.
_NOT_PLAIN = re.compile(r'[^\x20-\x7e]|["\\]')


def content_disposition(kind: str, filename: str) -> str:
    """``kind`` ("attachment" or "inline") with ``filename``, in a form every name fits.

    A response header is latin-1, so a name in another script or with an emoji cannot be
    written as it is. Such a name goes in ``filename*`` (RFC 6266), which browsers prefer,
    beside a plain ``filename`` for a client that reads only that one.
    """
    plain = _NOT_PLAIN.sub("_", filename)
    header = f'{kind}; filename="{plain}"'
    if plain == filename:
        return header
    return f"{header}; filename*=UTF-8''{quote(filename, safe='', errors='replace')}"
