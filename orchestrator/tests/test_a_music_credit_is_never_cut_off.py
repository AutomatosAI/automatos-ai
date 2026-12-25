"""The caption label and a music credit both reach the channel whole, whatever its limit.

A labelled post's caption gains "AI-generated." at its start, which can take a caption that fitted over
the channel's limit. The words are cut to make the room, never the credit the music's licence asks for.
"""
from __future__ import annotations

import sys
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

from modules.socials import deepfake_label, publish_sources  # noqa: E402
from modules.socials.credits import row_credit, trim_keeping_credits, with_credits  # noqa: E402
from modules.socials.media_urls import MediaFile  # noqa: E402

CREDIT = 'Music: "Calm Harbour" by A. Composer, CC BY 4.0'
X_LIMIT = 280
FILE = MediaFile(aspect="9:16", deliverable_id=str(uuid.uuid4()), name="v.mp4", key="k/v.mp4", content_type="video/mp4", bytes=9)


def _full_caption():
    """Copy whose credit ends it, exactly as long as X allows."""
    words = "word " * 80
    room = X_LIMIT - len(CREDIT) - len("\n\n")
    copy = with_credits({"base": words[:room - 1].strip()}, [CREDIT])
    assert X_LIMIT - 6 <= len(copy["base"]) <= X_LIMIT
    return copy


def test_the_label_takes_its_room_from_the_words_and_keeps_the_credit():
    caption = deepfake_label.caption_for(_full_caption(), "twitter", True, (CREDIT,))
    assert len(caption.text) <= X_LIMIT
    assert caption.text.startswith("AI-generated. word") and caption.text.endswith(f"\n\n{CREDIT}")


def test_a_publish_keeps_the_credit_its_files_music_asks_for():
    post = NS(id=uuid.uuid4(), workspace_id=uuid.uuid4(), format="video", copy=_full_caption(), title="Countdown",
              media={}, targets=[], voice=None, footage=None,
              review_log=[{"at": "2026-10-20T09:05:00+00:00", "by": "member-1", "action": "ai_label", "comment": None, "on": True}])
    target = NS(toolkit="twitter", post_kind="video", options={}, idempotency_key="k-1")

    ctx = publish_sources.context_for(post, target, (replace(FILE, credit=CREDIT),))

    assert len(ctx.copy) <= X_LIMIT and ctx.copy.endswith(CREDIT)


def test_a_credit_that_does_not_fit_even_alone_is_left_whole_for_the_channel_to_refuse():
    assert trim_keeping_credits(f"Hello there.\n\n{CREDIT}", 20, (CREDIT,)) == CREDIT


def test_text_without_a_credit_is_cut_at_a_word_as_before():
    assert trim_keeping_credits("one two three", 8, ()) == "one two"
    assert trim_keeping_credits("one two", 8, (CREDIT,)) == "one two"


def test_a_files_credit_is_read_from_its_row():
    assert row_credit(NS(extra={"music": {"credit": CREDIT}})) == CREDIT
    assert row_credit(NS(extra=None)) is None
