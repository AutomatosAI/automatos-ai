"""PRD-299 Wave 4 (socials): what a server key reads and sets of the workspace's Socials campaigns.

A campaign is a named set of posts (``modules/socials/campaigns.py``); its ``approval_mode`` says whether a person
approves its posts one by one (``per_post``) or may approve them as one series (``series``). The campaign tools
(``handlers_social_campaigns``) act only on rows of kind campaign, on every turn: a plan is read and changed by the
plan tools. On a server key's turn:

- **what it reads (R3, R5).** A campaign is read by its documented names (``CAMPAIGN_KEYS``): its id, name, approval
  mode, the hashes a series approval approved and when, its kind, its dates, and how many posts it holds. Who made
  it (``created_by``) and who approved its series (``approved_by``) are left out: they hold a member's sign-in id
  or email. Its posts are read as a key reads a post (``social_post_key_view``), as rows. Every other turn reads
  the same names and, as well, who made the campaign and who approved its series.
- **what it sets (W1, W2).** A campaign a key makes is recorded as the key's (``created_by`` is its ``sdk:<key
  id>``, server-set: ``social_tool_common.actor``). ``approval_mode`` is refused by name on create and on change:
  how a campaign's posts are reviewed is the owner's choice (``NO_APPROVAL_MODE``), and nothing is saved. A key
  moves a post into or out of a campaign only while the post is one it may change
  (``social_key_writes.KEY_EDITS``): any other is refused with ``NOT_EDITABLE``'s sentence.

None of these waits for a person: a campaign is an empty named set, and membership is not content (its hash and
any approval stay, and a series approval given before a post joined does not cover it).
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

CAMPAIGN_KEYS = ("id", "name", "approval_mode", "approved_hash_set", "approved_at", "kind", "created_at",
                 "updated_at")
PERSON_KEYS = ("created_by", "approved_by")
APPROVAL_MODE = "approval_mode"
NO_APPROVAL_MODE = ("approval_mode is not something a server key sets: how a campaign's posts are approved is the "
                    "owner's choice in Studio. Nothing was saved.")


def _keys_turn() -> bool:
    from modules.tools.discovery.social_tool_common import on_a_keys_turn

    return on_a_keys_turn()


def campaign_for_this_turn(campaign: Mapping[str, Any]) -> Dict[str, Any]:
    """A campaign (``SocialCampaign.to_dict``) as this turn reads it: ``CAMPAIGN_KEYS``, and on any turn but a
    server key's who made it and who approved its series (a new dict)."""
    names = CAMPAIGN_KEYS if _keys_turn() else (*CAMPAIGN_KEYS, *PERSON_KEYS)
    return {name: campaign.get(name) for name in names}


def posts_for_this_turn(posts: Any) -> list:
    """A campaign's posts (each ``SocialPost.to_dict``) as rows, each read as this turn reads a post."""
    from modules.tools.discovery.social_post_key_view import posts_for_this_turn as as_read
    from modules.tools.discovery.social_post_list import post_row

    return [post_row(post) for post in as_read(post for post in posts or [] if isinstance(post, Mapping))]


def approval_mode_refused(params: Mapping[str, Any]) -> Optional[str]:
    """On a server key's turn, ``NO_APPROVAL_MODE`` when the call sets an approval mode; None otherwise."""
    return NO_APPROVAL_MODE if _keys_turn() and params.get(APPROVAL_MODE) is not None else None


def post_refused_to_a_key(post: Any) -> Optional[str]:
    """On a server key's turn, why the key may not move ``post`` into or out of a campaign: its status is not one a
    key changes a post in (``NOT_EDITABLE``); None otherwise, and on every other turn."""
    from modules.tools.discovery.social_key_writes import KEY_EDITS, NOT_EDITABLE

    if not _keys_turn() or post.status in KEY_EDITS:
        return None
    return NOT_EDITABLE.format(status=post.status)


__all__ = ["CAMPAIGN_KEYS", "NO_APPROVAL_MODE", "PERSON_KEYS", "approval_mode_refused", "campaign_for_this_turn",
           "post_refused_to_a_key", "posts_for_this_turn"]
