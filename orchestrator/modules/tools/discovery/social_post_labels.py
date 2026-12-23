"""PRD-299 Wave 4 (socials): ``platform_get_social_post``'s answer, with the post's AI labels when asked.

The post is read as this turn reads a post (``social_post_key_view.read_for_this_turn``). With ``ai_labels`` true
the answer gains ``ai_labels``, what ``GET /api/socials/posts/{post_id}/ai-labels`` answers
(``modules/socials/ai_media.labels_for``): the post's AI media, its AI-generated label setting, and each channel's
AI label line, the one its publish used once one ran (``at_publish``), else the one its publish will use. Each line
is built from the post's own copy and media and names no person, so every turn, a server key's included, reads it
whole under the post's own read.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping

AI_LABELS = "ai_labels"
NOT_A_FLAG = "ai_labels must be true or false."


def post_answer(post: Any, params: Mapping[str, Any]) -> Dict[str, Any]:
    """The tool's answer for ``post`` (a ``SocialPost``), with ``ai_labels`` when the call asks for them."""
    from modules.socials.ai_media import labels_for
    from modules.tools.discovery.social_post_key_view import read_for_this_turn

    asked = params.get(AI_LABELS)
    if asked is not None and not isinstance(asked, bool):
        return {"success": False, "error": NOT_A_FLAG}
    answer = {"success": True, "post": read_for_this_turn(post.to_dict())}
    return {**answer, AI_LABELS: labels_for(post)} if asked else answer


__all__ = ["AI_LABELS", "NOT_A_FLAG", "post_answer"]
