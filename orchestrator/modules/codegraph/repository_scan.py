"""Reads a cloned repository for the code map: its code files, which of them changed, and what is in them.

It reads and parses one file after another, which takes minutes on a large repository, so
``CodeGraphService`` runs ``scan_repository`` in a thread. Nothing here touches the database.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Callable, Collection, Dict, FrozenSet, List, Mapping, Optional, Tuple

if TYPE_CHECKING:
    from modules.codegraph.codegraph_service import ParseResult

logger = logging.getLogger(__name__)

PROGRESS_EVERY = 100  # files between two lines of progress in the log


@dataclass(frozen=True)
class RepositoryScan:
    """What a scan found: every code file's path, and the rows of the files that are new or changed."""
    paths: FrozenSet[str]
    files: List[Dict[str, Any]]
    symbols: List[Dict[str, Any]]
    relationships: List[Dict[str, Any]]
    unchanged: int

    @property
    def total_files(self) -> int:
        """The files the map now covers: the ones read again and the ones left as they were."""
        return self.unchanged + len(self.files)


def read_code_file(path: str) -> Tuple[str, str]:
    """A code file's text and its hash, by which the next run knows whether the file changed."""
    with open(path, "r", encoding="utf-8", errors="ignore") as file:
        content = file.read()
    return content, hashlib.sha256(content.encode()).hexdigest()


def is_excluded(path: str, pattern: str) -> bool:
    """Whether an exclude pattern leaves out ``path``, a path relative to the repository.

    - A name (``build``, ``docs/``) is a whole folder or file name, at any depth: ``build`` leaves
      ``builder.py`` in. One that starts with a dot (``.min.js``) is also a file's ending.
    - A pattern of several parts (``src/generated``) is a piece of the path.
    - ``*`` stands for any characters; such a pattern is matched from the start of the path.
    """
    if "*" in pattern:
        return re.match(re.escape(pattern).replace(r"\*", ".*"), path) is not None
    wanted = pattern.strip("/")
    if not wanted:
        return False
    if "/" in wanted:
        return wanted in path
    return wanted in PurePosixPath(path).parts or (wanted.startswith(".") and path.endswith(wanted))


def discover_files(root: str, extensions: Collection[str], excludes: Collection[str]) -> List[str]:
    """The code files under ``root`` that no exclude pattern leaves out."""
    root_path = Path(root)
    found = []
    for path in root_path.rglob("*"):
        if path.suffix not in extensions or not path.is_file():
            continue
        relative = path.relative_to(root_path).as_posix()
        if not any(is_excluded(relative, pattern) for pattern in excludes):
            found.append(str(path))
    return found


def scan_repository(
    root: str,
    *,
    extensions: Collection[str],
    excludes: Collection[str],
    parse_file: Callable[[str, str], Optional["ParseResult"]],
    known_hashes: Mapping[str, str],
    owner: Mapping[str, Any],
    stopped: threading.Event,
) -> RepositoryScan:
    """Read the code files under ``root``, except those whose hash is the one in ``known_hashes``.

    ``owner`` (the project and its workspace) goes into every row. ``stopped`` ends the scan at the next
    file: a thread cannot be cancelled, and nobody waits for the rest of a cancelled run.
    """
    paths = discover_files(root, extensions, excludes)
    logger.info("[CodeGraph] Found %s code files", len(paths))
    files: List[Dict[str, Any]] = []
    symbols: List[Dict[str, Any]] = []
    relationships: List[Dict[str, Any]] = []
    unchanged = 0
    for path in paths:
        if stopped.is_set():
            break
        relative = os.path.relpath(path, root)
        try:
            if _is_unchanged(path, known_hashes.get(relative)):
                unchanged += 1
                continue
            parsed = parse_file(path, root)
            if parsed is None:
                continue
            files.append({**owner, **_file_row(path, relative, parsed)})
        except OSError:
            logger.warning("Could not read %s", relative, exc_info=True)
            continue
        symbols.extend({**owner, **_symbol_row(symbol, relative)} for symbol in parsed.symbols)
        relationships.extend({**owner, **_relationship_row(found)} for found in parsed.relationships)
        if len(files) % PROGRESS_EVERY == 0:
            logger.info("[CodeGraph] Read %s files, %s symbols so far", len(files), len(symbols))
    logger.info("[CodeGraph] Read %s files, %s unchanged: %s symbols, %s relationships",
                len(files), unchanged, len(symbols), len(relationships))
    return RepositoryScan(
        paths=frozenset(os.path.relpath(path, root) for path in paths),
        files=files, symbols=symbols, relationships=relationships, unchanged=unchanged,
    )


def _is_unchanged(path: str, known_hash: Optional[str]) -> bool:
    return known_hash is not None and read_code_file(path)[1] == known_hash


def _file_row(path: str, relative: str, parsed: "ParseResult") -> Dict[str, Any]:
    return {
        "file_path": relative,
        "file_hash": parsed.file_hash,
        "file_size": os.path.getsize(path),
        "lines_of_code": parsed.lines_of_code,
        "language": parsed.language,
    }


def _symbol_row(symbol: Any, relative: str) -> Dict[str, Any]:
    return {
        "symbol_type": symbol.symbol_type,
        "name": symbol.name,
        "qualified_name": symbol.qualified_name,
        "file_path": relative,
        "line_number": symbol.line_number,
        "signature": symbol.signature,
        "docstring": symbol.docstring,
        "code_snippet": symbol.code_snippet,
        "metadata": symbol.metadata,
    }


def _relationship_row(found: Any) -> Dict[str, Any]:
    return {
        "from_symbol": found.from_symbol,
        "to_symbol": found.to_symbol,
        "relationship_type": found.relationship_type,
        "metadata": found.metadata,
    }


__all__ = ["RepositoryScan", "discover_files", "is_excluded", "read_code_file", "scan_repository"]
