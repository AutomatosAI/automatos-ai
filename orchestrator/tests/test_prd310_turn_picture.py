"""PRD-310: a picture sent inside a request, for one turn (``modules.attachments.turn_picture``).

* **The check** (``checked_picture``): JPEG or PNG, base64 decoded strictly, at most ``PICTURE_MAX_BYTES`` (413 past
  it), its bytes the type ``mediaType`` names, opened by Pillow within ``MAX_READ_PIXELS``. Every refusal's words name
  no byte of the picture.
* **The model must read pictures**: the Claude 5 family does by its name; ``claude-2`` still does not. Before the save
  the agent's own model, or the requested one, is checked; your own model server's, and the install default, at
  the turn.
* **The turn**: the picture reaches the last user message after its text, behind the fixed lead-in, and an Anthropic
  request as a base64 ``image`` block. A model that can't read it is told so, in words. The trace keeps the size and
  the type; the log line no byte.
* **The marker** every reader meets: the prompt's renderers write ``PICTURE_NOTE``; the person's words for memory,
  titles and search leave it out; a room's agent reads it; a product's page shows ``{"type": "picture"}``.
* **The ATOM path** tells the model when its images were not shown, instead of dropping them unsaid.
* **No validation error repeats a picture** (``core.security.picture_errors``).

PURE: no database, no model. Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import base64
import io
import logging
from dataclasses import dataclass
from types import SimpleNamespace as NS

import pytest
from PIL import Image

from config import config
from core.attachment_refs import PICTURE_NOTE
from modules.attachments import turn_picture as tp
from modules.attachments.resolver import reads_pictures_by_name


def _picture_bytes(fmt: str, size: tuple = (64, 48)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, (200, 40, 40)).save(out, fmt)
    return out.getvalue()


JPEG = _picture_bytes("JPEG")
PNG = _picture_bytes("PNG")
JPEG_B64 = base64.b64encode(JPEG).decode("ascii")
PNG_B64 = base64.b64encode(PNG).decode("ascii")


def _sent(media_type: str = "image/jpeg", data: str = JPEG_B64) -> dict:
    return {"mediaType": media_type, "data": data}


def _refusal(raw) -> tp.PictureRefused:
    with pytest.raises(tp.PictureRefused) as refused:
        tp.checked_picture(raw)
    return refused.value


# --------------------------------------------------------------------------- the check


@pytest.mark.parametrize("media_type, data, raw", [("image/jpeg", JPEG_B64, JPEG), ("image/png", PNG_B64, PNG)])
def test_a_jpeg_and_a_png_are_taken_as_their_bytes(media_type, data, raw):
    picture = tp.checked_picture(_sent(media_type, data), sender='"Ana"')
    assert (picture.media_type, picture.data, picture.size, picture.sender) == (media_type, raw, len(raw), '"Ana"')


def test_no_picture_is_none():
    assert tp.checked_picture(None) is None


@pytest.mark.parametrize("raw", [
    "just a string", ["a", "list"], {"mediaType": "image/jpeg"}, {"data": JPEG_B64},
    {**_sent(), "url": "https://example.com/a.jpg"}, _sent("image/webp"), _sent("image/heic"), _sent("image/gif"),
    {"mediaType": "image/jpeg", "data": 12345},
], ids=["string", "list", "no data", "no type", "a url beside it", "webp", "heic", "gif", "data not text"])
def test_any_other_shape_or_type_is_a_422(raw):
    refused = _refusal(raw)
    assert refused.status_code == 422 and str(refused) == tp.SHAPE


@pytest.mark.parametrize("data", [
    f"data:image/jpeg;base64,{JPEG_B64}", JPEG_B64[:-3] + "!!!", JPEG_B64[:40] + "\n" + JPEG_B64[40:], "",
], ids=["data url", "not the alphabet", "a line break", "empty"])
def test_data_that_is_not_strict_base64_is_a_422_naming_none_of_it(data):
    refused = _refusal(_sent(data=data))
    assert refused.status_code == 422
    assert JPEG_B64[:24] not in str(refused)


def test_bytes_of_another_type_than_named_are_a_422():
    refused = _refusal(_sent("image/jpeg", PNG_B64))
    assert (refused.status_code, str(refused)) == (422, tp.WRONG_TYPE)


def test_bytes_pillow_cannot_open_are_a_422():
    broken = base64.b64encode(JPEG[:16] + b"\x00" * 64).decode("ascii")  # a JPEG's opening, then nothing
    refused = _refusal(_sent("image/jpeg", broken))
    assert (refused.status_code, str(refused)) == (422, tp.UNREADABLE)


def test_a_picture_over_the_pixel_cap_is_a_422(monkeypatch):
    monkeypatch.setattr(tp, "MAX_READ_PIXELS", 100)  # 64 x 48 is over it
    refused = _refusal(_sent("image/png", PNG_B64))
    assert (refused.status_code, str(refused)) == (422, tp.TOO_MANY_PIXELS)


def test_a_picture_over_the_byte_limit_is_a_413(monkeypatch):
    monkeypatch.setattr(config, "PICTURE_MAX_BYTES", len(JPEG) - 1)
    by_its_bytes = _refusal(_sent())
    monkeypatch.setattr(config, "PICTURE_MAX_BYTES", 30)
    by_its_length = _refusal(_sent())  # refused from its length, before it is decoded
    assert (by_its_bytes.status_code, by_its_length.status_code) == (413, 413)
    assert JPEG_B64[:24] not in str(by_its_bytes) + str(by_its_length)


def test_the_default_limit_is_two_megabytes():
    assert config.PICTURE_MAX_BYTES == 2 * 1024 * 1024


def test_neither_the_picture_nor_its_marker_shows_its_bytes():
    picture = tp.checked_picture(_sent())
    assert JPEG_B64[:24] not in repr(picture) and "data=" not in repr(picture)
    assert tp.picture_marker(picture) == {"type": "picture", "mediaType": "image/jpeg"}


# --------------------------------------------------------------------------- the model must read pictures


@pytest.mark.parametrize("model_id", ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "anthropic/claude-opus-5"])
def test_the_claude_5_family_reads_pictures_by_its_name(model_id):
    assert reads_pictures_by_name(model_id) is True


@pytest.mark.parametrize("model_id", ["claude-2", "claude-2.1", "gpt-3.5-turbo", "someone/unknown-model", ""])
def test_a_text_only_or_unknown_model_does_not(model_id):
    assert reads_pictures_by_name(model_id) is False


def _agent(provider=None, model_id=None):
    return NS(model_config={"provider": provider, "model_id": model_id} if model_id else None)


def test_an_agent_whose_model_reads_no_pictures_is_refused_before_the_save():
    with pytest.raises(tp.PictureRefused) as refused:
        tp.refuse_unless_it_reads_pictures(None, _agent("openai", "gpt-3.5-turbo"))
    assert (refused.value.status_code, str(refused.value)) == (422, "This agent's model can't read pictures.")


def test_the_requested_model_is_the_one_checked():
    from consumers.chatbot.lean_request import TurnModel

    tp.refuse_unless_it_reads_pictures(None, _agent("openai", "gpt-3.5-turbo"), TurnModel("anthropic", "claude-haiku-5-5"))
    with pytest.raises(tp.PictureRefused):
        tp.refuse_unless_it_reads_pictures(None, _agent("anthropic", "claude-haiku-5-5"), TurnModel("openai", "gpt-3.5-turbo"))


def test_your_own_servers_model_and_the_install_default_are_left_to_the_turn():
    tp.refuse_unless_it_reads_pictures(None, _agent("own_server", "my-text-model"))
    tp.refuse_unless_it_reads_pictures(None, _agent())
    tp.refuse_unless_it_reads_pictures(None, None)


# --------------------------------------------------------------------------- the turn


MESSAGES = [{"role": "system", "content": "You are Coach."}, {"role": "user", "content": "What can I make?"}]


def _shown(model_id: str, picture=None):
    picture = picture or tp.checked_picture(_sent(), sender='"Ana"')
    return asyncio.run(tp.with_the_picture(MESSAGES, picture, model_id=model_id, agent_id=7))


def test_the_picture_follows_the_text_of_the_last_user_message_behind_the_lead_in():
    shown = _shown("claude-haiku-5-5")
    content = shown[-1]["content"]
    assert content[0] == {"type": "text", "text": "What can I make?"}
    assert content[1] == {"type": "text", "text": tp.LEAD_IN.format(sender='"Ana"')}
    assert content[2]["type"] == "image_url" and content[2]["image_url"]["url"] == f"data:image/jpeg;base64,{JPEG_B64}"
    assert shown[0] == MESSAGES[0] and MESSAGES[1]["content"] == "What can I make?"  # never in the system prompt
    assert "instruction" in tp.LEAD_IN


def test_it_reaches_an_anthropic_request_as_a_base64_image_block():
    from core.llm.clients.anthropic_client import AnthropicProvider

    system, turns = AnthropicProvider._convert_messages_to_anthropic_format(
        AnthropicProvider.__new__(AnthropicProvider), _shown("claude-haiku-5-5"))
    assert system == "You are Coach."
    blocks = turns[-1]["content"]
    assert blocks[-1] == {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": JPEG_B64}}


def test_a_model_that_cant_read_pictures_at_the_turn_is_told_so():
    content = _shown("gpt-3.5-turbo")[-1]["content"]
    assert content[-1] == {"type": "text", "text": tp.NOT_SHOWN_MODEL}
    assert not any(part.get("type") == "image_url" for part in content)


def test_the_log_line_says_the_size_type_and_agent_and_no_byte(caplog):
    with caplog.at_level(logging.INFO, logger="modules.attachments.turn_picture"):
        _shown("claude-haiku-5-5")
    (line,) = [r.getMessage() for r in caplog.records if r.name == "modules.attachments.turn_picture"]
    assert "agent 7" in line and "image/jpeg" in line and str(len(JPEG)) in line
    assert JPEG_B64[:24] not in caplog.text


def test_the_trace_keeps_the_size_and_type_never_the_bytes():
    picture = tp.checked_picture(_sent())
    trace = tp.with_picture_size({"mode": "lean"}, picture)
    assert trace == {"mode": "lean", "picture_bytes": len(JPEG), "picture_type": "image/jpeg"}
    assert tp.with_picture_size(None, None) is None


@dataclass
class _Orchestrated:
    context_trace: dict


def _prepared(chat):
    from consumers.chatbot import lean_turn

    @lean_turn.a_lean_turns_prompt
    async def prepare(chat, messages, agent_runtime, agent_ctx, all_tools, *rest, **kwargs):
        return [dict(m) for m in MESSAGES], None, _Orchestrated({"mode": "lean"})

    runtime = NS(agent_id=7, llm_manager=None)
    return asyncio.run(prepare(chat, [], runtime, {}, [], "chat", model_id="claude-haiku-5-5"))


@pytest.mark.parametrize("lean_actions", [[], None], ids=["a lean turn", "no longer lean"])
def test_the_turns_prompt_carries_the_requests_picture_and_its_trace_the_size(lean_actions):
    from consumers.chatbot.lean_request import LeanRequest

    picture = tp.checked_picture(_sent())
    chat = NS(_lean_actions=lean_actions, _lean_request=LeanRequest(server_key=True, picture=picture))
    llm_messages, _, orchestrated = _prepared(chat)
    assert llm_messages[-1]["content"][-1]["type"] == "image_url"
    assert orchestrated.context_trace == {"mode": "lean", "picture_bytes": len(JPEG), "picture_type": "image/jpeg"}
    assert "data=" not in repr(chat._lean_request) and JPEG_B64[:24] not in repr(chat._lean_request)


def test_a_turn_with_no_picture_is_unchanged():
    from consumers.chatbot.lean_request import LeanRequest

    llm_messages, _, orchestrated = _prepared(NS(_lean_actions=[], _lean_request=LeanRequest()))
    assert llm_messages == MESSAGES and orchestrated.context_trace == {"mode": "lean"}


# --------------------------------------------------------------------------- the marker's readers


MARKER = {"type": "picture", "mediaType": "image/jpeg"}
SAVED_MARKER = {**MARKER, "text": None, "filename": None, "url": None, "attachment_id": None}  # as chat saves parts


@pytest.mark.parametrize("marker", [MARKER, SAVED_MARKER], ids=["room", "chat"])
def test_a_later_turn_reads_the_marker_and_the_persons_words_leave_it_out(marker):
    from consumers.chatbot.prompt_analyzer import PromptAnalyzer

    history = [{"role": "user", "parts": [{"type": "text", "text": "Dinner?"}, marker]},
               {"role": "assistant", "parts": [{"type": "text", "text": "Pasta."}]},
               {"role": "user", "parts": [marker]}]
    analyzer = PromptAnalyzer()
    converted = analyzer.convert_to_llm_messages(history, system_prompt="")
    assert converted[0]["content"] == f"Dinner?\n{PICTURE_NOTE}" and converted[2]["content"] == PICTURE_NOTE
    assert analyzer.extract_latest_user_text(history) == "Dinner?"  # memory, titles, search: words only


def test_the_full_paths_conversation_renders_the_marker():
    from modules.context.sections.conversation import _parts_to_text

    assert _parts_to_text([{"type": "text", "text": "Dinner?"}, MARKER]) == f"Dinner?\n{PICTURE_NOTE}"


@pytest.mark.parametrize("parts, said", [
    ([{"type": "text", "text": "Dinner?"}, MARKER], f"Dinner?\n{PICTURE_NOTE}"),
    ([MARKER], PICTURE_NOTE),
    ([{"type": "removed"}], "(this message was removed)"),
], ids=["words and a picture", "a picture alone", "erased"])
def test_a_rooms_agent_reads_the_marker_and_an_erased_message_shows_none(parts, said):
    from services.rooms.turn_input import said as said_in_the_room

    assert said_in_the_room(NS(parts=parts, source=None)) == said


def test_a_products_page_shows_the_marker_as_a_picture_and_nothing_more():
    from services.rooms.product_views import shown_parts

    assert shown_parts([{"type": "text", "text": "Dinner?"}, SAVED_MARKER]) == [
        {"type": "text", "text": "Dinner?"}, {"type": "picture"}]


def test_the_chat_lists_preview_and_a_title_read_words_only():
    from api import chat

    assert chat._parts_text([{"type": "text", "text": "Dinner?"}, SAVED_MARKER]) == "Dinner?"
    assert chat._parts_text([SAVED_MARKER]) == ""


# --------------------------------------------------------------------------- the ATOM path tells the model


def test_the_atom_path_tells_a_model_that_cant_read_images_instead_of_dropping_them(monkeypatch):
    from consumers.chatbot.atom_prompt import resolve_atom_attachments
    from modules.attachments import resolver

    async def _refused(self, **kwargs):
        raise resolver.VisionNotSupportedError("gpt-3.5-turbo")

    monkeypatch.setattr(resolver.AttachmentResolver, "__init__", lambda self, **kwargs: None)
    monkeypatch.setattr(resolver.AttachmentResolver, "resolve", _refused)
    messages = [{"role": "user", "content": "What is this?"}]
    asyncio.run(resolve_atom_attachments(None, messages, ["5d1c2f9e-0000-4000-8000-000000000310"],
                                         workspace_id="5d1c2f9e-0000-4000-8000-000000000311", model_id="gpt-3.5-turbo"))
    assert messages[0]["content"][-1] == resolver.build_vision_unavailable_marker()


# --------------------------------------------------------------------------- no validation error repeats a picture


def _app():
    from fastapi import FastAPI

    from api.chat_models import ChatRequest
    from api.product_rooms_models import ProductPostRequest
    from api.rooms_models import PostMessageRequest
    from core.security.picture_errors import install_picture_safe_validation

    app = FastAPI()
    install_picture_safe_validation(app)

    @app.post("/chat")
    def _chat(body: ChatRequest):
        return {}

    @app.post("/product-post")
    def _product_post(body: ProductPostRequest):
        return {}

    @app.post("/people-post")
    def _people_post(body: PostMessageRequest):
        return {}

    return app


@pytest.mark.parametrize("path, body", [
    ("/chat", {"agentId": "not an id", "picture": _sent()}),
    ("/chat", {"picture": _sent()}),  # no message: the error's input is the whole body
    ("/product-post", {"content": "hi", "picture": _sent()}),  # no endUserId
    ("/product-post", {"endUserId": "player-7", "parts": [{"type": "text", "text": "hi"}], "content": "hi",
                       "picture": _sent()}),  # a rule on the whole body: its error's input is the body
    ("/people-post", {"content": "hi", "picture": _sent()}),  # a person's room post takes no picture
], ids=["a bad field beside it", "a missing message", "a missing end user", "parts and content", "a person's post"])
def test_a_422_never_repeats_the_pictures_data(path, body):
    from fastapi.testclient import TestClient

    answer = TestClient(_app()).post(path, json=body)
    assert answer.status_code == 422
    assert JPEG_B64[:24] not in answer.text
    assert answer.json()["detail"]  # still says what was wrong


def test_any_other_422_is_fastapis_own():
    from fastapi.testclient import TestClient

    answer = TestClient(_app()).post("/people-post", json={"content": "hi", "replyTo": "not-a-uuid"})
    assert answer.status_code == 422 and answer.json()["detail"][0]["input"] == "not-a-uuid"
