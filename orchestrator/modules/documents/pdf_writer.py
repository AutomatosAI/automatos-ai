"""A rendered page written as a PDF by the brand kit's name (F331, night 10).

F331 (5 Oct): the invoices' PDF metadata named the wrong author ("Automatos", or
another brand's name). The file's author is now the workspace's brand kit:
its company name, else the brand's name (``services.brand_rules.document_author``).
A workspace that never set a kit keeps WeasyPrint's default.

Laying out and writing a PDF takes seconds of CPU, and each remote image is a blocking
fetch, so the work runs on a thread of its own (:func:`on_the_pdf_thread`) and the event
loop goes on answering other requests.

``services`` is imported when a PDF is written, never when this module loads:
the document modules load before the services.
"""
from __future__ import annotations

import asyncio
import contextvars
import functools
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional

# One thread, so two documents are never laid out at once: WeasyPrint registers a page's
# @font-face fonts through fontconfig, which is not reliably safe to use from several threads.
_pdf_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="document-pdf")


async def on_the_pdf_thread(work: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """``work``'s result, run on the PDF thread with the caller's context variables (as
    ``asyncio.to_thread`` carries them). ``work`` must not use the caller's database session."""
    call = functools.partial(contextvars.copy_context().run, work, *args, **kwargs)
    return await asyncio.get_running_loop().run_in_executor(_pdf_thread, call)


def _print(build_page: Callable[[], Any], output_path: str, author: Optional[str]) -> None:
    document = build_page().render()
    if author:
        document.metadata.authors = [author]
    document.write_pdf(output_path)


async def write_pdf(build_page: Callable[[], Any], output_path: str, db: Any, workspace_id: Any) -> None:
    """Write the page ``build_page`` returns (a WeasyPrint ``HTML``, parsed on the PDF thread
    too) to ``output_path``; RuntimeError when it cannot."""
    from services.brand_rules import document_author, kit_off_loop

    author = document_author(await kit_off_loop(db, workspace_id))
    try:
        await on_the_pdf_thread(_print, build_page, output_path, author)
    except Exception as e:
        raise RuntimeError(f"PDF generation failed: {e}") from e


__all__ = ["on_the_pdf_thread", "write_pdf"]
