"""``automatos pdlc home``, ``apps open-changes`` and ``changes send-back``: the server's words, in a terminal."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List

import httpx
from test_prd321_pdlc_cli import APP_ID, RUN_ID, _invoke, _save_human

from automatos_cli.output import OutputMode

CHANGE = {"run_id": RUN_ID, "what": "Add card payments", "headline": "Don't release this yet", "why": "2 of its 48 tests failed."}
HOME = {"waiting": [CHANGE], "waiting_total": 1, "checking": [], "finished": [],
        "apps": [{"id": APP_ID, "name": "Customer Portal", "state": "working", "text": "Working."}]}
OPEN = {"items": [{"pull": 42, "title": "Add card payments", "made_by": "Alice", "last_check": CHANGE},
                  {"pull": 7, "title": "Labels", "made_by": "Bob", "last_check": None}]}


def _transport(seen: List[Any]) -> httpx.MockTransport:
    answers = {
        ("GET", "/api/v1/pdlc/home"): HOME, ("GET", f"/api/v1/pdlc/apps/{APP_ID}/open-changes"): OPEN,
        ("POST", f"/api/v1/pdlc/changes/{RUN_ID}/send-back"): {"run_id": RUN_ID, "state": "finished", "in_words": CHANGE}}

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, json.loads(request.content) if request.content else None))
        return httpx.Response(200, json=answers[(request.method, request.url.path)])

    return httpx.MockTransport(answer)


def _run(tmp_path: Path, seen: List[Any], *args: str, mode: OutputMode = OutputMode.TABLE):
    config = tmp_path / "config.toml"
    _save_human(config)
    return _invoke(["pdlc", *args], transport=_transport(seen), config_path=config, mode=mode)


def test_home_says_what_waits_and_how_the_apps_stand(tmp_path: Path):
    shown = _run(tmp_path, [], "home")
    assert shown.exit_code == 0 and "Don't release this yet" in shown.stdout and "Customer Portal" in shown.stdout
    assert json.loads(_run(tmp_path, [], "home", mode=OutputMode.JSON).stdout) == HOME


def test_open_changes_name_the_last_check_or_say_that_there_is_none(tmp_path: Path):
    shown = _run(tmp_path, [], "apps", "open-changes", APP_ID)
    assert shown.exit_code == 0 and "Not checked yet" in shown.stdout and "Alice" in shown.stdout


def test_send_back_posts_the_note_and_shows_the_words(tmp_path: Path):
    seen: List[Any] = []
    shown = _run(tmp_path, seen, "changes", "send-back", RUN_ID, "--note", "Look at the reset.")
    assert shown.exit_code == 0 and "2 of its 48 tests failed." in shown.stdout
    assert seen == [("POST", f"/api/v1/pdlc/changes/{RUN_ID}/send-back", {"note": "Look at the reset."})]
    _run(tmp_path, seen, "changes", "send-back", RUN_ID)
    assert seen[-1][2] == {"note": None}


def test_a_run_id_that_is_none_is_refused_before_anything_is_sent(tmp_path: Path):
    seen: List[Any] = []
    assert _run(tmp_path, seen, "changes", "send-back", "nope").exit_code != 0
    assert seen == []
