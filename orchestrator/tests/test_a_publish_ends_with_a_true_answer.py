"""An error of our own during a publish ends one step, never the run, and nothing is sent twice.

On the publisher's harness (``test_prd251w3_publisher``), with the executor mocked:

* storage that cannot link the still leaves the video published, with its receipt and a note;
* a publish call that raises instead of answering is sent once: its channel says the post may be
  live, the other channels are still tried, and the workspace is told;
* an error nothing expected still ends the post and tells the workspace.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

import tests.test_prd251w3_publisher as harness  # noqa: E402
from modules.socials import publishing  # noqa: E402
from modules.socials.publish_steps import FILE_NOT_READY, MAY_BE_LIVE  # noqa: E402
from tests.test_prd251w3_publisher import IMAGE, LINKEDIN, VIDEO, FakeExecutor, _approved_post, _target, _targets  # noqa: E402
from tests.test_prd251w3_youtube import OPTIONS, VIDEO_ID, WATCH, YOUTUBE, _publish  # noqa: E402

env = harness.env
CREATE = "LINKEDIN_CREATE_LINKED_IN_POST"


class _RaisingExecutor(FakeExecutor):
    """Records every call, and raises on ``raises`` as a dropped connection does."""

    raises = CREATE

    async def execute_with_uploads(self, action, params, **kwargs):
        answer = await super().execute_with_uploads(action, params, **kwargs)
        if action == self.raises:
            raise ConnectionResetError("the connection dropped")
        return answer


def _link(post, media):
    return "https://public.example/still.png?sig=1"


def _storage_down(post, media):
    raise ConnectionError("storage did not answer")


def test_storage_that_cannot_link_the_still_leaves_the_video_published(env):
    env.media = [VIDEO, IMAGE]
    post_id = _approved_post(env, _target("youtube", "video", **OPTIONS))
    executor = FakeExecutor(YOUTUBE)

    ended, _ = _publish(env, post_id, executor, _storage_down)

    assert ended == "published"
    assert executor.actions == ["YOUTUBE_UPLOAD_VIDEO"]
    target = _targets(env, post_id)["youtube", "video"]
    assert (target["status"], target["remote_id"], target["permalink"]) == ("published", VIDEO_ID, WATCH)
    assert len(target["notes"]) == 1 and FILE_NOT_READY in target["notes"][0]


def test_a_publish_call_that_raises_is_sent_once_and_the_other_channel_is_still_tried(env):
    env.media = [VIDEO, IMAGE]
    post_id = _approved_post(env, _target("linkedin", "text"), _target("youtube", "video", **OPTIONS))
    executor = _RaisingExecutor({**LINKEDIN, **YOUTUBE})

    ended, _ = _publish(env, post_id, executor, _link)

    assert ended == "partially_published"
    assert executor.actions.count(CREATE) == 1 and env.sleeps == []
    targets = _targets(env, post_id)
    assert targets["linkedin", "text"]["status"] == "failed" and MAY_BE_LIVE in targets["linkedin", "text"]["error"]
    assert "the connection dropped" not in targets["linkedin", "text"]["error"]  # ours: it goes to the log
    assert targets["youtube", "video"]["status"] == "published"
    assert [n["event_type"] for n in env.notices] == ["social_post_failed"]


def test_an_error_nothing_expected_still_ends_the_post_and_tells_the_workspace(env, monkeypatch):
    async def broken(*_args, **_kwargs):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(publishing, "run_steps", broken)
    post_id = _approved_post(env, _target("linkedin", "text"))

    ended, _ = _publish(env, post_id, FakeExecutor(LINKEDIN), _link)

    assert ended == "failed" and _targets(env, post_id)["linkedin", "text"]["status"] == "failed"
    assert [n["event_type"] for n in env.notices] == ["social_post_failed"]
