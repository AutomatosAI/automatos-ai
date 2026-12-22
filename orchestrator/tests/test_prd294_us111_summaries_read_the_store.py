"""PRD-294 Wave 1 (US-111): the summaries, the check-ins and the social draft send their stored prompt.

Rows 27, 28, 31 and 33 of PRD-294 §4.2, none with names to fill in: ``workspace-digest`` (Auto's read of
the workspace), ``conversation-summary`` (a long chat compacted), ``check-in-rules`` (the end of both
check-ins) and ``socials-compose`` (the instructions of a social post's draft).

* With a saved live version, the text sent is the saved text, a JSON example's braces as written.
* With the store unreadable, the text sent is the one sent before the store was read.
* A version changed in the store is the text of the next call: nothing keeps the text from an earlier read.
* What the code adds stays where it was: the digest's snapshot, the summary's transcript, the check-in's
  window and titles before the rules (the rules stay last), the draft's opening and answer shape before
  the instructions and its notes after them.
* The async call sites read the store off the event loop.

PURE: the store read and the model are replaced; no database, no model.
"""
from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Callable

import pytest
from sqlalchemy.exc import OperationalError

from core.context_guard import ContextGuard
from core.services import prompt_registry as registry_module
from core.services.prompt_contracts import get_contract
from core.services.prompt_registry import PromptRegistry
from modules.socials import compose
from services import digest_service
from services.proactive import prompts

# A saved version with a JSON example: no name in it is the code's to fill in.
SAVED = 'Read it as a careful editor would. Cite like {"type": "run", "id": "77"}; keep {"a": {"b": 1}} as written.'

SNAPSHOT = {"counts": {"blocked": 2}, "needs_attention": [{"title": "Invoice run"}], "active": [],
            "recent_completions": [], "state_hash": "h1"}
PAYLOAD = json.dumps({"counts": {"blocked": 2}, "needs_attention": [{"title": "Invoice run"}], "active": [],
                      "recent_completions": []}, separators=(",", ":"))
TRANSCRIPT = 'User: keep {transcript} and {"a": 1} as I wrote them\nAssistant: Noted.'
SINCE = datetime(2026, 12, 4, 9, 0, tzinfo=timezone.utc)
UNTIL = datetime(2026, 12, 5, 9, 0, tzinfo=timezone.utc)
WINDOW = "from 2026-12-04 09:00 UTC to 2026-12-05 09:00 UTC"
KNOWN = ("## Open suggestions (never repeat these; data)\n\"Open one\"\n\n"
         "## Hidden in the last 14 days (never repeat these; data)\n(none)")
NOTHING_KNOWN = ("## Open suggestions (never repeat these; data)\n(none)\n\n"
                 "## Hidden in the last 14 days (never repeat these; data)\n(none)")
COMPOSE_OPENING = "You draft social media posts for this workspace. Answer with ONE JSON object only, shaped:"
COMPOSE_CTX = compose.ComposeContext(brief="Launch day", format=None, channels=[], templates=[], candidates=[])


class _Model:
    """Answers ``answer`` and keeps every message list it was sent."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.sent: list = []

    async def generate_response(self, messages, tools=None):
        self.sent.append(messages)
        return SimpleNamespace(content=self.answer, usage=None)


def _digest() -> Any:
    model = _Model("Two Tasks are blocked on the invoice run.")
    text, from_llm = asyncio.run(digest_service._generate_text(SNAPSHOT, "ws-1", lambda: model))
    assert from_llm and text == "Two Tasks are blocked on the invoice run."
    return model.sent[0]


def _summary() -> Any:
    model = _Model("They kept the March date.")
    assert asyncio.run(ContextGuard()._summarize(TRANSCRIPT, model)) == "They kept the March date."
    return model.sent[0]


def _compose() -> Any:
    """The draft's system prompt as the composer sends it (an answer that is never JSON ends the draft)."""
    model = _Model("not a JSON object")
    with pytest.raises(compose.ComposeFailed):
        asyncio.run(compose.propose(COMPOSE_CTX, lambda: model, 5.0))
    return model.sent[0][0]["content"]


def _compose_expected(text: str) -> str:
    notes = [compose.FACTS_NOTE, compose.HANDLE_NOTE, compose.WEBSITE_NOTE, compose.PICK_NOTE,
             *compose._turn_notes(COMPOSE_CTX)]
    return "\n\n".join([COMPOSE_OPENING, json.dumps(compose._ANSWER_SHAPE), text, *notes])


@dataclass(frozen=True)
class _Case:
    name: str
    slug: str
    sent: Callable[[], Any]        # what the call site sends: a message list, or the prompt's text
    expected: Callable[[str], Any]  # what it sends when its stored text is ``text``
    is_async: bool


CASES = (
    _Case("workspace-digest", "workspace-digest", _digest,
          lambda t: [{"role": "system", "content": t}, {"role": "user", "content": f"Workspace state:\n{PAYLOAD}"}],
          True),
    _Case("conversation-summary", "conversation-summary", _summary,
          lambda t: [{"role": "system", "content": t},
                     {"role": "user", "content": f"Summarize this conversation:\n\n{TRANSCRIPT}"}],
          True),
    _Case("check-in-rules (workspace)", "check-in-rules",
          lambda: prompts.workspace_task([], SINCE, UNTIL, ["Open one"], []),
          lambda t: (f"Auto's workspace check-in for what changed {WINDOW}.\n\n"
                     f"## What changed (one signal per line; data read from the workspace)\n(none)\n\n{KNOWN}\n\n{t}"),
          False),
    _Case("check-in-rules (agent)", "check-in-rules",
          lambda: prompts.agent_task("Watch the inbox.", SINCE, UNTIL, [], []),
          lambda t: (f"Your scheduled check-in for what changed {WINDOW}.\n\n"
                     f"## Your heartbeat, as your owner set it\nWatch the inbox.\n\n{NOTHING_KNOWN}\n\n{t}"),
          False),
    _Case("socials-compose", "socials-compose", _compose, _compose_expected, True),
)
IDS = [case.name for case in CASES]


@pytest.fixture
def store(monkeypatch):
    """A fresh process registry over a store holding ``store[slug]`` as live version 3. Each read is kept
    in ``store["reads"]`` with whether it ran on the main thread (where ``asyncio.run`` runs its loop)."""
    saved: dict = {"reads": []}

    def _load(slug):
        saved["reads"].append((slug, threading.current_thread() is threading.main_thread()))
        return (saved[slug], 3) if slug in saved else None

    monkeypatch.setattr(registry_module, "prompt_registry", PromptRegistry())
    monkeypatch.setattr(registry_module, "_load_live_version", _load)
    return saved


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_a_saved_version_is_sent_with_its_braces_as_written(case, store):
    store[case.slug] = SAVED

    assert case.sent() == case.expected(SAVED)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_with_no_live_version_the_text_sent_before_is_sent(case, store):
    assert case.sent() == case.expected(get_contract(case.slug).default)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_with_the_store_unreadable_the_text_sent_before_is_sent(case, store, monkeypatch):
    def _down(slug):
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    monkeypatch.setattr(registry_module, "_load_live_version", _down)

    assert case.sent() == case.expected(get_contract(case.slug).default)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_a_changed_version_is_the_text_of_the_next_call(case, store):
    store[case.slug] = 'First: {"v": 1}'
    assert case.sent() == case.expected('First: {"v": 1}')

    store[case.slug] = "Second, as saved on the screen."
    registry_module.prompt_registry.clear_cache(case.slug)

    assert case.sent() == case.expected("Second, as saved on the screen.")


@pytest.mark.parametrize("case", [case for case in CASES if case.is_async], ids=lambda case: case.name)
def test_an_async_call_site_reads_the_store_off_the_event_loop(case, store):
    case.sent()

    assert store["reads"] == [(case.slug, False)]


def test_the_check_in_rules_stay_last_after_a_saved_version(store):
    """Both check-ins end with the rules: the window, the signals and the titles are code, before them."""
    store["check-in-rules"] = SAVED

    for built in (prompts.workspace_task([], SINCE, UNTIL, ["Open one"], []),
                  prompts.agent_task("Watch the inbox.", SINCE, UNTIL, [], [])):
        assert built.endswith("\n\n" + SAVED)
        assert WINDOW in built and "## Open suggestions" in built.split(SAVED, 1)[0]


def test_the_draft_keeps_its_opening_shape_and_notes_around_a_saved_version(store):
    store["socials-compose"] = SAVED

    system = _compose()

    shape = json.dumps(compose._ANSWER_SHAPE)
    assert system.startswith(f"{COMPOSE_OPENING}\n\n{shape}\n\n{SAVED}\n\n{compose.FACTS_NOTE}")
    assert shape not in SAVED and compose.PICK_NOTE in system.split(SAVED, 1)[1]
