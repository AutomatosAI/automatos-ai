"""The ``POST /api/chat`` request body (PRD-27): ``ChatRequest`` and its parts.

PRD-266 US-007a moved these out of ``api/chat.py``, which is over AGENTS.md's 800-line limit,
so that file shrinks instead of growing; ``api/chat.py`` imports them from here.

``spokenMode`` (PRD-266 §4.7, D32): the reply is heard, not read (the app's quick-ask voice).
Auto is told so (``modules.voice.spoken_style.SPOKEN_OUTPUT_CONTRACT``) and the turn's text
frames are speechified (``modules.voice.spoken_stream``). False, the default, changes nothing.

``locale``: the person's language and region as a BCP 47 tag (``pt-BR``: Automatos Go's "I speak"
setting). Auto is told to reply in that variant (``consumers.chatbot.reply_locale``), on a spoken
turn and a typed one alike; without it the model picked the variant itself, and from Lisbon a
Brazilian speaker got European Portuguese. A value that is not a tag is dropped, never a 422, so
no client's turn fails over it; left out, the turn is exactly as before.

``turnRef``: a voice turn's reference, built by the phone (``vt-<send time>-<count>``), so the
turn's timing line and its speech requests can be read together (``core.monitoring.turn_clock``).
A value that does not fit ``core.monitoring.turn_ref.REF_PATTERN`` is dropped, never a 422.

``agentId``: an integer (``agents.id``, what the web app's agent picker sends) or a UUID (the agent's
``public_id``); anything else is a 422. A person's turn names the agent by integer, a server key's by
UUID; ``api.chat_server_key.with_its_agents_id`` checks which and hands the turn the integer.

``heldDashboard`` (PRD-300, 12 Dec 2026): ``{"id": <dashboard id>, "document": <the A2UI document>}``, the change
waiting unsaved on the person's screen, sent only by the dashboards' Tell Auto bar. Read by
``services.dashboards.held.clean_held_dashboard``: anything that is not one is dropped with a logged warning, never
a 422. It reaches only the turn's tool caller context: never the page context, the prompt or the saved message.

``picture`` (PRD-310): a server key's one picture for this turn, ``{"mediaType": "image/jpeg" | "image/png", "data":
<base64>}``. It is typed ``Any`` on purpose: ``api.chat_server_key`` checks it in code
(``modules.attachments.turn_picture``), so no validation error can repeat its data. A person's turn that sends it is
a 422: people send pictures as attachments. The saved message keeps a ``{"type": "picture", "mediaType"}`` part in
its place, which only the server writes.
"""

import re
from typing import Annotated, Any, Dict, List, Optional, Union
from uuid import UUID

from pydantic import BaseModel, Field, StringConstraints, field_validator

from core.models.end_users import END_USER_ID_PATTERN

from core.monitoring.turn_ref import clean_ref
from services.dashboards.held import clean_held_dashboard

# A language, then up to two subtags (``pt-BR``, ``zh-Hant-TW``); RFC 5646 §4.4.1 recommends
# at most 35 characters for a tag.
LOCALE_PATTERN = re.compile(r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8}){0,2}$")
LOCALE_MAX_LENGTH = 35
REGION_LETTERS = 2
SCRIPT_LETTERS = 4
TITLE_MAX_CHARS = 255  # the length of ``chats.title``


def _conventional_case(subtag: str) -> str:
    """BCP 47's conventional case for a subtag: a region upper (``BR``), a script title (``Hant``)."""
    if subtag.isalpha() and len(subtag) == REGION_LETTERS:
        return subtag.upper()
    if subtag.isalpha() and len(subtag) == SCRIPT_LETTERS:
        return subtag.title()
    return subtag.lower()


def clean_locale(value: Any) -> Optional[str]:
    """``value`` as a BCP 47 tag in its conventional case (``pt-br`` becomes ``pt-BR``), or
    ``None`` when it is not one (``pt_BR``, a sentence, a number, too long)."""
    if not isinstance(value, str):
        return None
    tag = value.strip()
    if len(tag) > LOCALE_MAX_LENGTH or not LOCALE_PATTERN.fullmatch(tag):
        return None
    language, *subtags = tag.split("-")
    return "-".join([language.lower(), *(_conventional_case(subtag) for subtag in subtags)])


class MessagePart(BaseModel):
    """One part of a chat message: text, a file, or an ephemeral attachment reference."""

    type: str
    text: Optional[str] = None
    filename: Optional[str] = None
    mediaType: Optional[str] = None
    url: Optional[str] = None
    # PRD-127: ephemeral attachment reference (sent by multimodal-input.tsx)
    attachment_id: Optional[str] = None


class ChatMessageRequest(BaseModel):
    """The message being sent: AI SDK ``parts``, or a plain ``content`` string."""

    role: str = "user"
    parts: Optional[List[MessagePart]] = None
    # Compatibility with older/alternate clients
    content: Optional[str] = None
    # PRD-127: top-level list of ephemeral attachment ids for the current message
    attachment_ids: Optional[List[str]] = None


class ChatRequest(BaseModel):
    """The body of ``POST /api/chat``."""

    id: Optional[str] = None
    message: ChatMessageRequest
    # Compatibility with AI SDK "messages" payloads
    messages: Optional[List[ChatMessageRequest]] = None
    # PRD-180 S3 (F035): the per-message model selector was a placebo — nothing
    # ever read the chosen model. Field removed; the model resolves via the Auto
    # tier / the selected agent's own config. The one exception is a lean agent's turn
    # (Wave 2): ``model`` picks from that agent's own allow-list, and the turn answers on it.
    model: Optional[str] = None
    # A lean agent's turn: what the host app knows, JSON or text, for this turn's prompt only
    # (never stored). Both are refused (422) for any other agent: consumers.chatbot.lean_request.
    appContext: Optional[Union[Dict[str, Any], List[Any], str]] = None
    # PRD-274 W3: the end user a server key's turn is for, the product's own id for the person
    # (/api/memory/end-users). Their consent must be on record; a person's turn names none.
    endUserId: Optional[str] = Field(None, pattern=END_USER_ID_PATTERN)
    selectedVisibilityType: Optional[str] = "private"
    context: Optional[dict] = None
    # PRD: Unified Agent-Chat System
    agentId: Optional[Union[int, UUID]] = None  # the chosen agent: its integer id, or its public_id (a key's)
    # PRD-82A: Mission mode — conversational mission planning
    missionMode: Optional[bool] = False
    # Plan mode — research and strategy output, no execution
    planMode: Optional[bool] = False
    # PRD-266 US-007a (D32): the reply is spoken aloud — short sentences, no markdown
    spokenMode: bool = False
    # The person's language and region (BCP 47, ``pt-BR``): the variant Auto replies in.
    locale: Optional[str] = None

    # A voice turn's reference from the phone: it joins the turn's timing to its speech requests.
    turnRef: Optional[str] = None
    # The change waiting unsaved on the open dashboard (PRD-300): Auto's read of that dashboard returns it this turn.
    heldDashboard: Optional[Dict[str, Any]] = None
    # PRD-310: a server key's one picture for this turn; checked in code (api.chat_server_key), never by a model error.
    picture: Optional[Any] = None

    @field_validator("locale", mode="before")
    @classmethod
    def _not_a_tag_is_dropped(cls, value: Any) -> Optional[str]:
        return clean_locale(value)

    @field_validator("turnRef", mode="before")
    @classmethod
    def _not_a_ref_is_dropped(cls, value: Any) -> Optional[str]:
        return clean_ref(value)

    @field_validator("heldDashboard", mode="before")
    @classmethod
    def _not_a_held_dashboard_is_dropped(cls, value: Any) -> Optional[Dict[str, Any]]:
        return clean_held_dashboard(value)


class UpdateTitleRequest(BaseModel):
    """The body of ``PATCH /api/chat/{chat_id}``: the chat's new title.

    ``automatic`` (PRD-315 5.1): the app made this title up, nobody typed it. It is taken only while the
    chat still has the title it started with, so it never undoes a rename."""

    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=TITLE_MAX_CHARS)]
    automatic: bool = False


__all__ = ["ChatMessageRequest", "ChatRequest", "MessagePart", "UpdateTitleRequest", "clean_locale"]
