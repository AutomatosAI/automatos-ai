"""PRD-268 §6.11.3 — the readiness vocabulary: states, items, what each is needed by, and the fixes.

A probe answers with a :class:`Finding`: its state, the strings key of its detail, the key of
its fix (when a person can fix it in the app) and the host it reached, which only the local
edition shows. A probe that does not answer in time is never asked what it found: the runner
(``services.readiness.service``) writes ``not_checked`` for it. Every fix is an app path, a
Settings section's own address (``/settings/<section>``, PRD-293 §4.3), never an outside URL.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.llm.embedding_status import NO_EMBEDDING_PROVIDER
from core.settings_links import (
    SECTION_AUTO, SECTION_CHANNELS, SECTION_MODELS, SECTION_PHONES_DEVICES, settings_section_href,
)

READY = "ready"
NOT_CHECKED = "not_checked"
NEEDS_SETUP = "needs_setup"
STATES = (READY, NOT_CHECKED, NEEDS_SETUP)

# The server's items (§6.11.3); the client adds microphone, speech and the phone's own push.
CORE = "core"
MODEL_ROUTE = "model_route"
WEB_SEARCH = "web_search"
PUSH = "push"
EMBEDDINGS = "embeddings"  # memory and knowledge search (7 Nov 2026)
QUESTIONS_CHANNEL = "questions_channel"  # where Auto's questions go (PRD-293 US-212)

# What an item is needed by.
FOR_BRIEF = "brief"
FOR_VOICE = "voice"
FOR_PUSH = "push"
FOR_CHECK_IN = "check_in"
NEEDED_BY = (FOR_BRIEF, FOR_VOICE, FOR_PUSH, FOR_CHECK_IN)

# Details: the strings keys a finding names (services/readiness/strings.py).
CORE_READY = "core_ready"
CORE_DOWN = "core_down"
MODEL_READY = "model_ready"
MODEL_UNSET = "model_unset"
MODEL_NO_KEY = "model_no_key"
SEARCH_OPENROUTER = "search_openrouter"
SEARCH_COMPOSIO = "search_composio"
SEARCH_SEARXNG = "search_searxng"
SEARCH_NONE = "search_none"
SEARCH_OFF = "search_off"
PUSH_READY = "push_ready"
PUSH_UNANSWERED = "push_unanswered"
PUSH_DECLINED = "push_declined"
EMBEDDINGS_READY = "embeddings_ready"
EMBEDDINGS_NONE = NO_EMBEDDING_PROVIDER  # the reason code the memory tile and Auto's tools use too
QUESTIONS_READY = "questions_ready"
QUESTIONS_IN_APP = "questions_in_app"
QUESTIONS_NOT_CONNECTED = "questions_not_connected"
NOT_ANSWERED = "not_answered"
UNREADABLE = "unreadable"

# Fixes: the strings key of the fix's label, and where it opens.
CHOOSE_MODEL = "fix_choose_model"
ADD_KEY = "fix_add_key"
ANSWER_PUSH = "fix_answer_push"
CONNECT_CHANNEL = "fix_connect_channel"


@dataclass(frozen=True)
class Finding:
    """What a probe found."""

    state: str
    detail: str
    fix: Optional[str] = None
    where: Optional[str] = None


@dataclass(frozen=True)
class Fix:
    """A fix's label (a strings key) and the app path it opens."""

    label: str
    href: str


FIXES: Mapping[str, Fix] = MappingProxyType({
    CHOOSE_MODEL: Fix(CHOOSE_MODEL, settings_section_href(SECTION_AUTO)),
    ADD_KEY: Fix(ADD_KEY, settings_section_href(SECTION_MODELS)),
    ANSWER_PUSH: Fix(ANSWER_PUSH, settings_section_href(SECTION_PHONES_DEVICES)),
    CONNECT_CHANNEL: Fix(CONNECT_CHANNEL, settings_section_href(SECTION_CHANNELS)),
})

Probe = Callable[[Session, UUID], Finding]


@dataclass(frozen=True)
class Item:
    """One server item: its id (also its label's strings key), what needs it, and its probe."""

    id: str
    needed_by: Tuple[str, ...]
    probe: Probe
