"""How the code map reads a repository.

- An exclude pattern that is a name matches whole folder and file names: ``build`` leaves ``builder.py`` in.
- Files whose hash is the stored one are not parsed again.
- The reading runs in a thread, so the event loop goes on, and the clone is removed when it ends, fails or
  is cancelled; a cancelled run reads no further file.
"""
from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import tests.conftest as _conftest

_conftest._restore_real_app_modules()

from modules.codegraph.codegraph_service import CodeGraphService, ParseResult  # noqa: E402
from modules.codegraph.repository_scan import discover_files, is_excluded, read_code_file, scan_repository  # noqa: E402

WAIT_SECONDS = 20
OWNER = {"project_id": 7, "workspace_id": "ws-1"}


@pytest.mark.parametrize("path, pattern, excluded", [
    ("services/context_builder.py", "build", False),
    ("web/builder.ts", "build", False),
    ("geo/distance.py", "dist", False),
    (".github/scripts/release.py", ".git", False),
    ("contests/entry.py", "tests", False),
    ("web/build/index.js", "build", True),
    ("build/index.js", "build", True),
    ("pkg/tests/test_app.py", "tests/", True),
    ("setup.py", "setup.py", True),
    ("web/app.min.js", ".min.js", True),
    ("src/generated/client.ts", "src/generated", True),
    ("src/client.ts", "src/generated", False),
    ("app.egg-info/top.py", "*.egg-info", True),
    ("docs/guide/conf.py", "docs/**", True),
    ("app(1).py", "*(1)*", True),
    ("app.py", "", False),
    ("app.py", "/", False),
])
def test_a_name_leaves_out_whole_folders_and_files_only(path, pattern, excluded):
    assert is_excluded(path, pattern) is excluded


def _write(root: Path, files):
    for name, code in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(code)


def test_only_code_files_that_are_not_excluded_are_found(tmp_path):
    _write(tmp_path, {"builder.py": "", "build/out.py": "", "docs/notes.md": "", "src/app.py": ""})
    found = discover_files(str(tmp_path), {".py"}, ["build"])
    assert sorted(Path(path).relative_to(tmp_path).as_posix() for path in found) == ["builder.py", "src/app.py"]


def _parsed(path):
    symbol = NS(symbol_type="function", name="run", qualified_name="run", line_number=1, signature="def run()",
                docstring=None, code_snippet="", metadata={})
    link = NS(from_symbol="run", to_symbol="go", relationship_type="calls", metadata={})
    return ParseResult(symbols=[symbol], relationships=[link], file_hash=read_code_file(path)[1], lines_of_code=1,
                       language="python")


def test_a_file_with_the_stored_hash_is_counted_and_not_parsed(tmp_path):
    _write(tmp_path, {"same.py": "a = 1\n", "changed.py": "b = 2\n", "new.py": "c = 3\n"})
    parsed = []

    def parse(path, _root):
        parsed.append(Path(path).name)
        return _parsed(path)

    scan = scan_repository(
        str(tmp_path), extensions={".py"}, excludes=[], parse_file=parse, owner=OWNER, stopped=threading.Event(),
        known_hashes={"same.py": read_code_file(str(tmp_path / "same.py"))[1], "changed.py": "another"})

    assert sorted(parsed) == ["changed.py", "new.py"]
    assert scan.paths == {"same.py", "changed.py", "new.py"}
    assert (scan.unchanged, scan.total_files) == (1, 3)
    for rows in (scan.files, scan.symbols):
        assert sorted(row["file_path"] for row in rows) == ["changed.py", "new.py"]
    assert all(OWNER.items() <= row.items() for row in [*scan.files, *scan.symbols, *scan.relationships])


@pytest.fixture
def clone(tmp_path):
    folder = tmp_path / "clone"
    folder.mkdir()
    _write(folder, {"a.py": "a = 1\n", "b.py": "b = 1\n", "c.py": "c = 1\n"})
    return folder


def _service(clone, parse_file):
    """A service whose clone is ``clone`` and whose parser is ``parse_file``."""
    async def cloned(_url, _branch, _token):
        return str(clone)

    service = CodeGraphService.__new__(CodeGraphService)
    service.language_extensions = {"python": [".py"]}
    service.default_excludes = []
    service._clone_github_repo = cloned
    service._parse_file = parse_file
    return service


def _read(service):
    return service._read_repository("https://github.com/acme/shop", "main", None, excludes=[], known_hashes={},
                                    owner=OWNER)


def test_the_event_loop_goes_on_while_the_files_are_read(clone):
    reading, loop_went_on = threading.Event(), threading.Event()

    def parse(path, _root):
        reading.set()
        assert loop_went_on.wait(WAIT_SECONDS), "the event loop stood still while a file was parsed"
        return _parsed(path)

    async def run():
        task = asyncio.create_task(_read(_service(clone, parse)))
        while not reading.is_set():
            await asyncio.sleep(0.01)
        loop_went_on.set()
        return await task

    assert asyncio.run(run()).total_files == 3
    assert not clone.exists()


def test_a_scan_that_fails_leaves_no_clone(clone):
    def parse(_path, _root):
        raise ValueError("no parser")

    with pytest.raises(ValueError, match="no parser"):
        asyncio.run(_read(_service(clone, parse)))
    assert not clone.exists()


def test_a_cancelled_run_leaves_no_clone_and_reads_no_further_file(clone):
    reading, go_on, parsed = threading.Event(), threading.Event(), []

    def parse(path, _root):
        parsed.append(path)
        reading.set()
        assert go_on.wait(WAIT_SECONDS)
        return None

    async def run():
        task = asyncio.create_task(_read(_service(clone, parse)))
        try:
            assert await asyncio.to_thread(reading.wait, WAIT_SECONDS)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not clone.exists()
        finally:
            go_on.set()

    asyncio.run(run())  # returns when the reading thread has ended
    assert len(parsed) == 1


def test_a_run_cancelled_while_git_clones_leaves_no_folder(monkeypatch):
    cloning, go_on, folders = threading.Event(), threading.Event(), []

    def clone_from(_url, folder, **_options):
        folders.append(Path(folder))
        cloning.set()
        assert go_on.wait(WAIT_SECONDS)
        _write(Path(folder), {"late.py": "written after the cancel\n"})

    monkeypatch.setattr("git.Repo.clone_from", clone_from)
    service = CodeGraphService.__new__(CodeGraphService)

    async def run():
        task = asyncio.create_task(service._clone_github_repo("https://github.com/acme/shop", "main", None))
        try:
            assert await asyncio.to_thread(cloning.wait, WAIT_SECONDS)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            go_on.set()

    asyncio.run(run())  # returns when git's thread has ended
    assert len(folders) == 1 and not folders[0].exists()
