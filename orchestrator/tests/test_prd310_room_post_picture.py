"""PRD-310 shape B: a product room's post (``POST /api/product-rooms/{room}/messages``) may carry one picture.

* The picture is checked before anything is saved (422, or 413 past ``PICTURE_MAX_BYTES``), and so is EVERY
  mentioned agent's model: one that can't read pictures is a 422 and nothing is saved.
* The saved message keeps a ``{"type": "picture", "mediaType"}`` part after its words, never the bytes; a page
  shows it as ``{"type": "picture"}``. A post may be a picture with no words.
* Each mentioned agent's turn carries the picture (``LeanRequest.picture``); its request holds the post's words and a
  picture part, which the prompt reads as the marker's note and the turn's searches leave out.
* A person's post in a people's room takes no picture (422). An end user's erase leaves no marker.

Real Postgres and the real routers, as ``test_prd303_product_room_posts`` runs them. Not run locally: CI is the
first run.
"""
from __future__ import annotations

import base64
import io
import json
from types import SimpleNamespace as NS

import pytest
from PIL import Image
from sqlalchemy import text

from config import config
from consumers.chatbot.prompt_analyzer import PromptAnalyzer
from core.attachment_refs import PICTURE_NOTE
from modules.attachments import turn_picture as tp
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_turns import FakeAgent, Kept
from tests.helpers_prd303_rooms import (  # noqa: F401 - fixtures used by name
    ROUTE, an_agent, end_user, make_product_room, people_client, product, products_on,
)

FIXTURES = (db_session, rooms_on, world, products_on, product)


def _png_b64() -> str:
    out = io.BytesIO()
    Image.new("RGB", (40, 30), (30, 160, 90)).save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


PNG_B64 = _png_b64()
PICTURE = {"mediaType": "image/png", "data": PNG_B64}
MARKER = {"type": "picture", "mediaType": "image/png"}
TEXT_ONLY = {"provider": "openai", "model_id": "gpt-3.5-turbo"}
READS = {"provider": "anthropic", "model_id": "claude-haiku-5-5"}


class _Recorded(FakeAgent):
    """The PRD-289 stand-in, also recording the turn's lean request."""

    def __init__(self, db, workspace_id, calls, script, seen):
        super().__init__(db, workspace_id, calls, script)
        self._seen = seen

    async def stream_response_with_agent(self, *, lean_request=None, **kwargs):
        self._seen.append(lean_request)
        async for chunk in super().stream_response_with_agent(**kwargs):
            yield chunk


@pytest.fixture
def product_turns(world, product, monkeypatch) -> NS:
    """The turns' session is the test's; each agent is a recording stand-in."""
    calls, script, seen = [], {}, []
    monkeypatch.setattr("services.rooms.turns.SessionLocal", lambda: Kept(world.db))
    monkeypatch.setattr("services.rooms.turns.streaming_service",
                        lambda db, workspace_id: _Recorded(db, workspace_id, calls, script, seen))
    return NS(calls=calls, script=script, seen=seen)


def _model(db, agent, model_config):
    db.execute(text("UPDATE agents SET model_config = CAST(:m AS json) WHERE id = :id"),
               {"m": json.dumps(model_config), "id": agent.id})
    settle(db)


def _both_agents(product):
    return make_product_room(product, end_user("player-7", "Ana"), an_agent(product.coach.public_id),
                             an_agent(product.helper.public_id))


def _post(product, room, **body):
    return product.client.post(f"{ROUTE}/{room['id']}/messages", json={"endUserId": "player-7", **body})


def _parts(db, room):
    return [row.parts for row in db.execute(text(
        "SELECT parts FROM messages WHERE chat_id = CAST(:c AS uuid) ORDER BY created_at, id"), {"c": room["id"]})]


def _stored_anywhere(db, room) -> bool:
    rows = db.execute(text("SELECT parts, mentions, source, context_trace FROM messages "
                           "WHERE chat_id = CAST(:c AS uuid)"), {"c": room["id"]}).all()
    return PNG_B64[:24] in json.dumps([list(row) for row in rows], default=str)


def test_every_mentioned_agents_turn_carries_the_picture_and_the_message_keeps_its_marker(world, product,
                                                                                          product_turns):
    for agent in (product.coach, product.helper):
        _model(world.db, agent, READS)
    room = _both_agents(product)
    answer = _post(product, room, content="What can I cook?", picture=PICTURE,
                   mentions=[an_agent(product.coach.public_id), an_agent(product.helper.public_id)])

    assert answer.status_code == 200, answer.text
    assert len(product_turns.seen) == 2
    for lean in product_turns.seen:
        assert lean.picture.media_type == "image/png" and lean.picture.sender == '"Ana"'
    asked = product_turns.calls[0]["messages"][-1]  # the request: the room's note, the words, the picture's part
    assert asked["parts"][-2:] == [{"type": "text", "text": "What can I cook?"}, {"type": "picture"}]
    analyzer = PromptAnalyzer()
    assert analyzer.extract_latest_user_text([asked]) == "What can I cook?"  # its searches read the words only
    assert PICTURE_NOTE in analyzer.convert_to_llm_messages([asked], system_prompt="")[0]["content"]
    assert _parts(world.db, room)[0] == [{"type": "text", "text": "What can I cook?"}, MARKER]
    assert not _stored_anywhere(world.db, room) and PNG_B64[:24] not in answer.text


def test_a_page_shows_the_marker_and_never_the_bytes(product, product_turns):
    room = make_product_room(product)
    posted = _post(product, room, content="Look", picture=PICTURE)

    assert posted.status_code == 201, posted.text
    assert posted.json()["parts"] == [{"type": "text", "text": "Look"}, {"type": "picture"}]
    page = product.client.get(f"{ROUTE}/{room['id']}/messages", params={"endUserId": "player-7"})
    assert page.json()["messages"][0]["parts"] == [{"type": "text", "text": "Look"}, {"type": "picture"}]
    assert PNG_B64[:24] not in page.text + posted.text and product_turns.calls == []


def test_a_post_may_be_a_picture_with_no_words_and_a_wordless_post_without_one_is_still_refused(world, product,
                                                                                                product_turns):
    room = make_product_room(product)
    alone = _post(product, room, content="", picture=PICTURE)
    nothing = _post(product, room, content="")

    assert (alone.status_code, nothing.status_code) == (201, 422)
    assert _parts(world.db, room) == [[MARKER]]


def test_a_picture_alone_gives_the_turn_no_words_to_search_or_remember(world, product, product_turns):
    _model(world.db, product.coach, READS)
    room = make_product_room(product)
    answer = _post(product, room, content="", picture=PICTURE, mentions=[an_agent(product.coach.public_id)])

    assert answer.status_code == 200, answer.text
    asked = product_turns.calls[0]["messages"][-1]
    assert asked["parts"][-1] == {"type": "picture"}
    assert PromptAnalyzer().extract_latest_user_text(product_turns.calls[0]["messages"]) == ""


@pytest.mark.parametrize("picture, status", [
    ({"mediaType": "image/webp", "data": PNG_B64}, 422),
    ({"mediaType": "image/png", "url": "https://example.com/a.png"}, 422),
    ({"mediaType": "image/png", "data": f"data:image/png;base64,{PNG_B64}"}, 422),
    ({"mediaType": "image/jpeg", "data": PNG_B64}, 422),
    ("a picture", 422),
    ({"mediaType": ["image/png"], "data": PNG_B64}, 422),
    ({"mediaType": {"type": "image/png"}, "data": PNG_B64}, 422),
], ids=["webp", "a url", "a data url", "the wrong type", "not an object", "a list as its type", "a dict as its type"])
def test_a_picture_that_cant_be_used_is_refused_and_nothing_is_saved(world, product, product_turns, picture,
                                                                     status):
    room = make_product_room(product)
    refused = _post(product, room, content="hi", picture=picture, mentions=[an_agent(product.coach.public_id)])

    assert refused.status_code == status and PNG_B64[:24] not in refused.text
    assert _parts(world.db, room) == [] and product_turns.calls == []


def test_a_picture_over_the_limit_is_a_413_and_nothing_is_saved(world, product, product_turns, monkeypatch):
    monkeypatch.setattr(config, "PICTURE_MAX_BYTES", 64)
    room = make_product_room(product)
    refused = _post(product, room, content="hi", picture=PICTURE)

    assert refused.status_code == 413
    assert _parts(world.db, room) == []


def test_one_mentioned_agent_that_cant_read_pictures_refuses_the_post_and_nothing_is_saved(world, product,
                                                                                          product_turns):
    _model(world.db, product.coach, READS)
    _model(world.db, product.helper, TEXT_ONLY)
    room = _both_agents(product)
    refused = _post(product, room, content="What is this?", picture=PICTURE,
                    mentions=[an_agent(product.coach.public_id), an_agent(product.helper.public_id)])

    assert (refused.status_code, refused.json()["detail"]) == (422, tp.CANNOT_READ_PICTURES)
    assert _parts(world.db, room) == [] and product_turns.calls == []
    words_only = _post(product, room, content="What is this?", mentions=[an_agent(product.helper.public_id)])
    assert words_only.status_code == 200  # without a picture, as before


def test_a_persons_room_post_takes_no_picture(world):
    client = people_client(world, "ed")
    refused = client.post(f"/api/rooms/{world.room.id}/messages", json={"content": "hi", "picture": PICTURE})
    assert refused.status_code == 422


def test_an_erased_end_users_picture_post_keeps_no_marker(world, product, product_turns, monkeypatch):
    from services.rooms import product_erasure
    from services.rooms.erasure import MESSAGE_PART_REMOVED

    room = make_product_room(product, end_user("player-7", "Ana"), end_user("player-8", "Bo"),
                             an_agent(product.coach.public_id))
    assert _post(product, room, content="Mine", picture=PICTURE).status_code == 201
    monkeypatch.setattr(product_erasure, "clear_fields", lambda marked: 0)
    product_erasure.erase_end_user_from_product_rooms(world.db, product.records["player-7"])

    assert _parts(world.db, room) == [[{"type": MESSAGE_PART_REMOVED}]]
