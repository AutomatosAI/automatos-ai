"""``automatos dashboards``: each command's action and parameters, the whole document put together, the delete's wait."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List

import httpx
import pytest
from click.testing import CliRunner

from automatos_cli.commands.dashboards import document_from
from automatos_cli.config import ENV_API_KEY, ENV_URL
from automatos_cli.context import AppContext
from automatos_cli.errors import ActionError
from automatos_cli.exit_codes import ExitCode
from automatos_cli.main import cli
from automatos_cli.output import OutputMode
from automatos_cli.verbs import CURATED_VERBS
from automatos_cli.waiting import FEED_ACTION_TIMEOUT

ENV = {ENV_URL: "https://api.example.com", ENV_API_KEY: "fake-test-aaaaaaaaaa"}
FEEDS = {"orders": {"source": {"automatos": {"read": "tasks"}}, "shape": {"kind": "count"}}}
FIGURE = {"id": "orders", "component": "Figure"}
DOCUMENT: Dict[str, Any] = {
    "version": "v1.0",
    "createSurface": {
        "components": [{"id": "root", "component": "Stack", "children": ["orders"]}, FIGURE],
        "metadata": {"extensions": {"app_automatos_feeds": FEEDS}},
    },
}
FRAME = {"version": "v1.0", "createSurface": {"components": [], "metadata": {"extensions": {"app_automatos_feeds": {}}}}}
PIECES: List[Dict[str, Any]] = [
    {"frame": FRAME}, *({"component": item} for item in DOCUMENT["createSurface"]["components"]),
    {"feed": "orders", "definition": FEEDS["orders"]},
]


class Server:
    """A stand-in MCP endpoint: keeps what each call asked for and answers ``answer(params)``, a text as a refusal."""

    def __init__(self, answer: Callable[[Dict[str, Any]], Any]) -> None:
        self.answer, self.calls, self.timeouts = answer, [], []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        asked = body["params"]["arguments"]
        self.calls.append((asked["action"], asked["params"]))
        self.timeouts.append(req.extensions["timeout"]["read"])
        said = self.answer(asked["params"])
        result = {"content": [{"type": "text", "text": said if isinstance(said, str) else json.dumps(said)}],
                  "isError": isinstance(said, str)}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})


def _run(server: Server, tmp_path: Path, *args: str, stdin: str | None = None) -> Any:
    obj = AppContext(output_mode=OutputMode.TABLE, config_path=tmp_path / "none.toml", env=ENV,
                     transport=httpx.MockTransport(server))
    return CliRunner().invoke(cli, ["dashboards", *args], input=stdin, obj=obj)


@pytest.mark.parametrize(("args", "action", "params"), [
    (["list"], "platform_read_dashboard", {}),
    (["get", "d-1"], "platform_read_dashboard", {"dashboard_id": "d-1"}),
    (["guide", "charts"], "platform_read_dashboard", {"part": "charts"}),
    (["sources", "--app", "shop", "--search", "orders"], "platform_list_dashboard_sources",
     {"app": "shop", "search": "orders"}),
    (["try-feed", "--feed", json.dumps(FEEDS["orders"])], "platform_try_dashboard_feed", {"feed": FEEDS["orders"]}),
    (["check", "--title", "Orders", "--document", json.dumps(DOCUMENT)], "platform_draft_dashboard",
     {"title": "Orders", "document": DOCUMENT}),
    (["create", "--title", "Orders", "--document", json.dumps(DOCUMENT), "--audience", "workspace"],
     "platform_save_dashboard", {"title": "Orders", "document": DOCUMENT, "audience": "workspace"}),
    (["save", "d-1", "--document", json.dumps(DOCUMENT), "--note", "wider"], "platform_save_dashboard",
     {"dashboard_id": "d-1", "document": DOCUMENT, "note": "wider"}),
    (["change", "d-1", "orders", "--kind", "line", "--one-colour"], "platform_change_dashboard",
     {"dashboard_id": "d-1", "tile": "orders", "kind": "line", "colour_each_bar": False}),
    (["change", "d-1", "orders", "--remove"], "platform_change_dashboard",
     {"dashboard_id": "d-1", "tile": "orders", "remove": True}),
    (["update", "d-1", "--title", "Sales"], "platform_update_dashboard", {"dashboard_id": "d-1", "title": "Sales"}),
    (["history", "d-1", "--against", "previous"], "platform_read_dashboard_history",
     {"dashboard_id": "d-1", "against": "previous"}),
    (["restore", "d-1", "v-1"], "platform_restore_dashboard_version", {"dashboard_id": "d-1", "version": "v-1"}),
    (["save", "d-1", "--document", json.dumps(DOCUMENT), "--base-version", "v-3"], "platform_save_dashboard",
     {"dashboard_id": "d-1", "document": DOCUMENT, "base_version": "v-3"}),
    (["restore", "d-1", "v-1", "--base-version", "v-3"], "platform_restore_dashboard_version",
     {"dashboard_id": "d-1", "version": "v-1", "base_version": "v-3"}),
    (["refresh", "d-1"], "platform_refresh_dashboard", {"dashboard_id": "d-1"}),
    (["delete", "d-1"], "platform_delete_dashboard", {"dashboard_id": "d-1"}),
])
def test_each_command_calls_its_action_with_its_parameters(args, action, params, tmp_path):
    server = Server(lambda _params: {"success": True})
    res = _run(server, tmp_path, *args)
    assert res.exit_code == 0, res.output
    assert server.calls == [(action, params)]
    spec = next(v for v in CURATED_VERBS if v.command == f"dashboards {args[0]}" and v.action == action)
    assert set(params) <= set(spec.all_params) and set(spec.required_params) <= set(params)


def test_a_document_is_read_from_a_file_and_from_stdin(tmp_path):
    server = Server(lambda _params: {"success": True})
    path = tmp_path / "orders.json"
    path.write_text(json.dumps(DOCUMENT), encoding="utf-8")
    assert _run(server, tmp_path, "save", "d-1", "--document", f"@{path}").exit_code == 0
    assert _run(server, tmp_path, "save", "d-1", "--document", "-", stdin=json.dumps(DOCUMENT)).exit_code == 0
    assert [params["document"] for _action, params in server.calls] == [DOCUMENT, DOCUMENT]


def test_a_broken_document_is_refused_by_its_option_and_nothing_is_sent(tmp_path):
    server = Server(lambda _params: {"success": True})
    res = _run(server, tmp_path, "save", "d-1", "--document", "{not json")
    assert res.exit_code == int(ExitCode.AUTH_OR_USAGE) and "--document" in res.stderr
    assert server.calls == []


@pytest.mark.parametrize("args", [["change", "d-1", "orders"], ["update", "d-1"]])
def test_a_change_of_nothing_is_a_usage_error(args, tmp_path):
    server = Server(lambda _params: {"success": True})
    assert _run(server, tmp_path, *args).exit_code == int(ExitCode.AUTH_OR_USAGE)
    assert server.calls == []


def test_a_call_that_runs_feeds_is_given_longer_than_a_read(tmp_path):
    server = Server(lambda _params: {"success": True})
    _run(server, tmp_path, "check", "--title", "Orders", "--document", json.dumps(DOCUMENT))
    _run(server, tmp_path, "list")
    assert server.timeouts == [FEED_ACTION_TIMEOUT, 30.0]


def test_the_document_is_printed_whole_from_every_page(tmp_path):
    def answer(params: Dict[str, Any]) -> Dict[str, Any]:
        offset = params.get("offset", 0)
        following = offset + 2 if offset + 2 < len(PIECES) else None
        return {"document_pieces": PIECES[offset:offset + 2], "page": {"next_offset": following}}

    server = Server(answer)
    res = _run(server, tmp_path, "get", "d-1", "--document")
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout) == DOCUMENT
    assert [params.get("offset") for _action, params in server.calls] == [None, 2]


def test_a_document_that_fits_is_printed_as_it_came(tmp_path):
    server = Server(lambda _params: {"document_data": DOCUMENT})
    assert json.loads(_run(server, tmp_path, "get", "d-1", "--document").stdout) == DOCUMENT


def test_a_document_with_a_piece_left_out_is_never_written_out():
    with pytest.raises(ActionError, match="could not be read whole"):
        document_from([{"document_pieces": [*PIECES, {"feed": "big", "too_long": "left out"}]}])


def test_the_list_is_a_table_says_there_is_more_and_is_ids_when_quiet(tmp_path):
    listed = {"dashboards": [{"id": "d-1", "title": "Orders", "audience": "managers"}], "page": {"next_offset": 1}}
    server = Server(lambda _params: listed)
    table = _run(server, tmp_path, "list")
    assert "Orders" in table.stdout and "--offset 1" in table.stderr
    assert _run(server, tmp_path, "list", "-q").stdout == "d-1\n"


def test_a_delete_waits_for_a_person(tmp_path):
    waiting = {"waiting_on_a_person": True, "approval_id": 41, "status": "pending", "action": "platform_delete_dashboard"}
    res = _run(Server(lambda _params: waiting), tmp_path, "delete", "d-1")
    assert res.exit_code == int(ExitCode.WAITING_APPROVAL) and "#41" in res.stderr


def test_the_guides_example_is_printed_as_json_to_copy(tmp_path):
    lines = ["Save it with platform_save_dashboard.", {"version": "v1.0", "wide": True, "note": None}]
    res = _run(Server(lambda _params: {"lines": lines}), tmp_path, "guide", "example")
    first, _, rest = res.stdout.partition("\n")
    assert first == "Save it with 'automatos dashboards create' (or save)."
    assert json.loads(rest) == lines[1]


def test_an_answers_sentences_name_commands_and_its_document_is_untouched(tmp_path):
    answer = {"message": "Try it with platform_try_dashboard_feed, or platform_show_dashboard_tile.",
              "document_data": {"text": "platform_try_dashboard_feed"}}
    said = json.loads(_run(Server(lambda _params: answer), tmp_path, "get", "d-1", "--json").stdout)
    assert said["message"] == "Try it with 'automatos dashboards try-feed', or platform_show_dashboard_tile."
    assert said["document_data"] == answer["document_data"]


def test_a_refusal_names_commands_too(tmp_path):
    refuses = Server(lambda _params: "Read platform_read_dashboard_history first.")
    res = _run(refuses, tmp_path, "restore", "d-1", "v-1")
    assert res.exit_code == int(ExitCode.ACTION_ERROR)
    assert "Read 'automatos dashboards history' first." in res.stderr


def test_the_raw_answer_is_as_the_server_sent_it(tmp_path):
    res = _run(Server(lambda _params: {"message": "platform_try_dashboard_feed"}), tmp_path, "get", "d-1", "--raw")
    assert "platform_try_dashboard_feed" in res.stdout and "automatos dashboards" not in res.stdout
