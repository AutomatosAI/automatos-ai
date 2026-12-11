"""PRD-299 Wave 4 (socials): five more Socials ActionDefinitions, over the /api/socials routes.

Three reads (the music library, the voice examples, the sources a post can cite) and two writes on a post (a
Library picture in a photo spot of its template, and its delete, which a person confirms first). Their handlers
are ``handlers_social_post_tools``. None approves, schedules or publishes.
"""
from __future__ import annotations

from .action_registry import ActionDefinition, ActionRegistry

# modules/socials/service.py SOURCE_KINDS; modules/socials/sources.py SEARCH_QUERY_MAX_CHARS and SEARCH_MAX_LIMIT.
SOURCE_KINDS = ["deliverable", "report", "document", "url", "metric"]
QUERY_MAX_CHARS = 200
SEARCH_MAX_LIMIT = 50
ID_MAX_CHARS = 36
SLOT_MAX_CHARS = 64
DELIVERABLE_ID_MAX_CHARS = 64
TAGS = ["socials", "social media", "post"]


def _post_id() -> dict:
    return {"type": "string", "maxLength": ID_MAX_CHARS, "description": "The post's id or a unique prefix of it."}


def register_social_post_tool_actions(registry: ActionRegistry) -> None:
    """Register the Socials music, voice-example and source reads, and the photo and delete writes."""
    _register_library_reads(registry)
    _register_sources(registry)
    _register_photo(registry)
    _register_delete(registry)


def _register_library_reads(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_list_social_music",
        description=(
            "List the music library a Socials video may use instead of its template's own track: each track's id, "
            "title, artist, style, length and whether it asks for credit. Pass a track's id as music when drafting "
            "a post."
        ),
        category="socials",
        parameters={"type": "object", "properties": {}, "required": []},
        permission_level="read",
        tags=[*TAGS, "music", "video", "soundtrack"],
        examples=["which music can a social video use?", "list the Socials music library"],
    ))
    registry.register(ActionDefinition(
        name="platform_list_social_voice_examples",
        description=(
            "List the workspace's voice examples, newest first: each pairs the copy an agent drafted for a post "
            "with the copy that was approved instead. Read them before writing copy, so it sounds like what gets "
            "approved."
        ),
        category="socials",
        parameters={"type": "object", "properties": {}, "required": []},
        permission_level="read",
        tags=[*TAGS, "voice", "copy", "examples", "tone"],
        examples=["how does the owner like social copy written?", "show the Socials voice examples"],
    ))


def _register_sources(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_search_social_sources",
        description=(
            "Find what a Socials post's fact or figure can cite: the workspace's Deliverables, reports and "
            "documents whose title or summary contains q, metrics whose name does (each with its latest figure "
            "and its report), or q itself as a web address. Each result's kind, ref and as_of are the source to "
            "store in the post's sources."
        ),
        category="socials",
        parameters={"type": "object", "properties": {
            "kind": {"type": "string", "enum": SOURCE_KINDS, "description": "One kind of source; every kind when left out."},
            "q": {"type": "string", "maxLength": QUERY_MAX_CHARS, "description": "Words in the title, summary or name."},
            "limit": {"type": "integer", "minimum": 1, "maximum": SEARCH_MAX_LIMIT,
                      "description": "At most this many of each kind (10 when left out)."},
        }, "required": []},
        permission_level="read",
        tags=[*TAGS, "sources", "facts", "figures", "citation"],
        examples=["find a source for the revenue figure in the post", "which report can this social claim cite?"],
    ))


def _register_photo(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_set_social_post_photo",
        description=(
            "Fill a photo spot of a Socials post's template with a picture from the workspace's Deliverables (an "
            "image Deliverable, by its id). The template stays and its words sit over the picture. The post must "
            "use a template with that photo spot."
        ),
        category="socials",
        parameters={"type": "object", "properties": {
            "post_id": _post_id(),
            "slot": {"type": "string", "minLength": 1, "maxLength": SLOT_MAX_CHARS,
                     "description": "The photo spot's name in the post's template."},
            "deliverable_id": {"type": "string", "minLength": 1, "maxLength": DELIVERABLE_ID_MAX_CHARS,
                               "description": "The image Deliverable's id."},
        }, "required": ["post_id", "slot", "deliverable_id"]},
        permission_level="write",
        requires_confirmation=False,
        tags=[*TAGS, "photo", "picture", "image", "template"],
        examples=["use our shop photo in the post's picture spot", "put that Deliverable image in the post"],
    ))


def _register_delete(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_delete_social_post",
        description=(
            "Delete a Socials post that has not gone out: its channel rows go with it, a scheduled publish is "
            "cancelled, a plan's slot is skipped and its idea freed, and the files it made leave Deliverables. "
            "Refused while it renders or publishes, and once any of it went out. A person confirms it first."
        ),
        category="socials",
        parameters={"type": "object", "properties": {"post_id": _post_id()}, "required": ["post_id"]},
        permission_level="destructive",
        requires_confirmation=True,
        tags=[*TAGS, "delete", "remove"],
        examples=["delete that draft social post", "remove the duplicate Socials post"],
    ))


__all__ = ["register_social_post_tool_actions"]
