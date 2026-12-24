"""Blog handlers for PlatformActionExecutor."""

import json
import logging
import re
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.blog_key_writes import a_keys_blog_mission, a_keys_blog_write, made_by_the_key
from modules.tools.discovery.mission_key_writes import CREATE, a_keys_mission_write
from services.chat_messenger import strip_caller_narration_origin

logger = logging.getLogger(__name__)

MIN_CONTENT_CHARS = 500
PUBLISH_IMMEDIATELY = "publish_immediately"
PLACEHOLDER_PATTERNS = (
    re.compile(r"^\s*\[[^\[\]]+\]\s*$", re.IGNORECASE),
    re.compile(r"\[(blog post|article|post)\s+content[^\]]*\]", re.IGNORECASE),
    re.compile(r"\[insert[^\]]+\]", re.IGNORECASE),
    re.compile(r"\[your\s+\w+\s+here\]", re.IGNORECASE),
    # Capitals only: "todo" is an ordinary word in English ("a todo list"), Spanish and Portuguese.
    re.compile(r"\bTODO\b|\bTBD\b"),
    re.compile(r"\blorem ipsum\b", re.IGNORECASE),
)


def _validate_content(content: str) -> Optional[str]:
    """Reject placeholder or stub blog content. Returns error message if invalid, None if OK."""
    stripped = (content or "").strip()
    if len(stripped) < MIN_CONTENT_CHARS:
        return (
            f"content too short ({len(stripped)} chars, min {MIN_CONTENT_CHARS}). "
            "Pass the full article body, not a summary or placeholder."
        )
    for pattern in PLACEHOLDER_PATTERNS:
        if pattern.search(stripped):
            return (
                "content appears to contain placeholder text "
                f"(matched pattern: {pattern.pattern!r}). "
                "Pass the FULL article body — actual paragraphs of writing, "
                "not bracketed descriptions of what should go there."
            )
    return None


def _normalize_tags(raw) -> List[str]:
    """Normalize tags from LLM input — handles strings, JSON strings, and lists."""
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = raw.strip()
        if raw.startswith("["):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    return [str(t).strip() for t in parsed if t]
            except (json.JSONDecodeError, ValueError):
                pass
        # Comma-separated string fallback
        return [t.strip() for t in raw.split(",") if t.strip()]
    if isinstance(raw, list):
        # Ensure all elements are strings (not nested)
        result = []
        for item in raw:
            if isinstance(item, str) and len(item) > 1:
                result.append(item.strip())
            elif isinstance(item, str) and len(item) <= 1:
                # Single char — likely from a broken string iteration, skip
                continue
            else:
                result.append(str(item).strip())
        return result if result else []
    return []


def goes_live(params: Dict[str, Any]) -> bool:
    """Whether a publish_blog_post call puts the post live: ``publish_immediately`` true, or the
    string 'true'. P256-FIX-N17-11 (F443): the string 'false' was truthy here, so a call that
    asked for a draft published the post; its card now says which (``card_question_publish``)."""
    said = params.get(PUBLISH_IMMEDIATELY)
    return said is True or (isinstance(said, str) and said.strip().lower() == "true")


@a_keys_blog_write("platform_publish_blog_post")  # PRD-299 W3: a key's draft, its author the key (blog_key_writes)
async def publish_blog_post(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Create and optionally publish a blog post."""
    from core.services.blog_service import BlogService

    title = params.get("title")
    content = params.get("content")
    if not title or not content:
        return {"success": False, "error": "title and content are required"}

    content_error = _validate_content(content)
    if content_error:
        logger.warning("publish_blog_post rejected: %s | title=%r", content_error, title)
        return {"success": False, "error": content_error}

    status = "published" if goes_live(params) else "draft"

    agent_name = params.get("_agent_name", "AI Agent")
    agent_id = params.get("_agent_id")

    svc = BlogService(db, workspace_id)
    post = await svc.create_post(
        title=title,
        content=content,
        author_name=agent_name,
        author_agent_id=agent_id,
        excerpt=params.get("excerpt"),
        cover_image_url=params.get("cover_image_url"),
        tags=_normalize_tags(params.get("tags")),
        category=params.get("category"),
        status=status,
    )

    return {
        "success": True,
        "post_id": str(post.id),
        "title": post.title,
        "slug": post.slug,
        "status": post.status,
        "file_path": post.file_path,
        "url": f"/api/widgets/blog/posts/{post.slug}?workspace_id={workspace_id}",
    }


PUBLISHED = "published"
DEFAULT_LIST_LIMIT = 10
MAX_LIST_LIMIT = 50
MIN_LIST_LIMIT = 1
LIMIT_REFUSED = "limit must be a whole number"
POST_ID_REFUSED = "post_id must be a UUID"
POST_NOT_FOUND = "Post not found"
POST_TEXT_UNREAD = "The post's text could not be read just now, so it is not shown. Try again later."


def _list_limit(raw: Any) -> Optional[int]:
    """The page size a list call asks for, at most ``MAX_LIST_LIMIT``; None when
    ``raw`` is not a whole number (a number, or text that reads as one) of at
    least ``MIN_LIST_LIMIT``."""
    if raw is None:
        return DEFAULT_LIST_LIMIT
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        return None
    try:
        value = float(raw)
    except (ValueError, OverflowError):
        return None
    if not value.is_integer() or value < MIN_LIST_LIMIT:
        return None
    return min(int(value), MAX_LIST_LIMIT)


def _post_uuid(raw: Any) -> Optional[UUID]:
    """``raw`` as a post id, or None when it is not a UUID."""
    try:
        return UUID(str(raw))
    except ValueError:
        return None


async def list_blog_posts(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """List blog posts in the workspace. A website visitor's turn lists published
    posts only, whatever status the call names."""
    from core.security.surface import widget_turn
    from core.services.blog_service import BlogService

    status = PUBLISHED if widget_turn() else params.get("status", PUBLISHED)
    limit = _list_limit(params.get("limit"))
    if limit is None:
        return {"success": False, "error": LIMIT_REFUSED}
    category = params.get("category")

    svc = BlogService(db, workspace_id)
    result = svc.list_posts(
        status=status,
        category=category,
        page=1,
        per_page=limit,
    )

    posts = [
        {
            "post_id": str(p.id),
            "title": p.title,
            "slug": p.slug,
            "status": p.status,
            "published_at": p.published_at.isoformat() if p.published_at else None,
            "category": p.category,
            "tags": p.tags or [],
            "reading_time_minutes": p.reading_time_minutes,
        }
        for p in result["posts"]
    ]

    return {
        "success": True,
        "posts": posts,
        "total": result["total"],
    }


async def get_blog_post(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Get full blog post content by ID or slug. On a website visitor's turn a
    post that is not published answers exactly as one that does not exist."""
    from core.security.surface import widget_turn
    from core.services.blog_service import BlogService

    post_id = params.get("post_id")
    slug = params.get("slug")
    if not post_id and not slug:
        return {"success": False, "error": "post_id or slug is required"}
    post_uuid = _post_uuid(post_id) if post_id else None
    if post_id and post_uuid is None:
        return {"success": False, "error": POST_ID_REFUSED}

    svc = BlogService(db, workspace_id)
    post = svc.get_post(post_uuid) if post_uuid else svc.get_post_by_slug(slug)

    if not post or (widget_turn() and post.status != PUBLISHED):
        return {"success": False, "error": POST_NOT_FOUND}

    content = await svc.get_content(post)
    if content is None:
        return {"success": False, "error": POST_TEXT_UNREAD}

    return {
        "success": True,
        "post_id": str(post.id),
        "title": post.title,
        "slug": post.slug,
        "status": post.status,
        "content": content,
        "excerpt": post.excerpt,
        "cover_image_url": post.cover_image_url,
        "tags": post.tags or [],
        "category": post.category,
        "published_at": post.published_at.isoformat() if post.published_at else None,
        "reading_time_minutes": post.reading_time_minutes,
    }


@a_keys_blog_write("platform_update_blog_post")  # PRD-299 W3: a key's change (blog_key_writes)
async def update_blog_post(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Update fields on an existing blog post."""
    from core.services.blog_service import BlogService

    post_id = params.get("post_id")
    if not post_id:
        return {"success": False, "error": "post_id is required"}

    # Extract only the updatable fields that were provided
    updatable = ("title", "content", "excerpt", "tags", "category", "cover_image_url", "seo_title", "seo_description")
    updates = {k: params[k] for k in updatable if k in params and params[k] is not None}
    if "tags" in updates:
        updates["tags"] = _normalize_tags(updates["tags"])

    if "content" in updates:
        content_error = _validate_content(updates["content"])
        if content_error:
            logger.warning("update_blog_post rejected: %s | post_id=%s", content_error, post_id)
            return {"success": False, "error": content_error}

    if not updates:
        return {"success": False, "error": "No fields to update"}

    svc = BlogService(db, workspace_id)
    post = await svc.update_post(UUID(post_id), **updates)
    if not post:
        return {"success": False, "error": "Post not found"}

    return {
        "success": True,
        "post_id": str(post.id),
        "title": post.title,
        "slug": post.slug,
        "status": post.status,
    }


# ---------------------------------------------------------------------------
# Standardized blog mission goal — used by platform_create_blog_post so every
# call site (UI button, scheduled playbook, agent suggestion) produces the same
# pipeline. Encodes the content quality bar and the cover-image substep.
# ---------------------------------------------------------------------------

_BLOG_MISSION_GOAL_TEMPLATE = (
    "Research, write, and publish a 1000-2000 word blog post about: {topic} "
    "(category: {category}). Target audience: technical professionals.\n\n"
    "Pipeline: research the topic → write the full article (real prose, not "
    "an outline) → call platform_publish_blog_post(content=full article, "
    "category={category}, publish_immediately=false) → call "
    "platform_generate_cover_image(post_id, prompt) → call platform_create_task "
    "with approval_action.type=publish_blog for human review."
)


@a_keys_blog_mission  # PRD-299 W3: a key's topic, bounded, and its answer (blog_key_writes)
@a_keys_mission_write(CREATE)  # PRD-299 W2: a key's Mission, its record and its plan's wait (mission_key_writes)
async def create_blog_post_from_topic(
    db: Session, workspace_id: UUID, params: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Single entry point for blog creation. Builds a standardized mission goal from
    the topic + category, then dispatches it to the mission coordinator. Used by
    the 'Create Blog' UI button, scheduled playbooks, and agents that suggest
    topics. All paths converge on the same pipeline.
    """
    topic = (params.get("topic") or "").strip()
    if not topic:
        return {"success": False, "error": "topic is required"}

    category = (params.get("category") or "AI & Automation").strip()
    goal = _BLOG_MISSION_GOAL_TEMPLATE.format(topic=topic, category=category)
    from services.mission_key_record import key_principal

    created_by = key_principal() or str(params.get("_agent_id") or params.get("_user_id") or "system")

    try:
        from services.coordinator_service import CoordinatorService

        coordinator = CoordinatorService()
        run = await coordinator.create_mission(
            db=db,
            workspace_id=workspace_id,
            goal=goal,
            created_by=created_by,
            # PRD-227 P227-RVW-2: strip caller/LLM-supplied origin_chat_id/chat_id
            # before they reach run.config. This handler's created_by is an
            # agent-id (unresolvable to a user), so a caller-supplied origin would
            # otherwise slip through the messenger's no-owner branch straight into
            # a victim's private chat — the exact cross-user hole RVW-2 closes.
            config=strip_caller_narration_origin(params.get("config")),
        )

        plan = run.plan or {}
        tasks = plan.get("tasks", [])
        return {
            "success": True,
            "mission_id": run.id,
            "state": run.state,
            "topic": topic,
            "category": category,
            "task_count": len(tasks),
            "message": (
                f"Blog mission {run.id} created for topic '{topic}'. "
                f"{len(tasks)} tasks queued — research, write, publish, cover image, review."
            ),
        }

    except Exception as e:
        logger.error("create_blog_post_from_topic failed: %s", e, exc_info=True)
        return {"success": False, "error": f"Failed to create blog mission: {str(e)[:300]}"}


# ---------------------------------------------------------------------------
# platform_generate_cover_image — the one image tool (CLAUDE.md §4). The image
# model (config.BLOG_COVER_MODEL, default Gemini Nano Banana Pro) runs
# server-side and the image goes to the platform image store.
#   With a post_id: a 16:9 cover, attached as blog_posts.cover_image_url.
#   Without (PRD-251 US-117): a still in the aspect ratio asked for (a social
#   post's image, a slide), registered as an image Deliverable; no blog post
#   is read or written. A Socials post can carry its deliverable_id in media.
# CANVAS (or any agent) calls this with a single tool call.
# ---------------------------------------------------------------------------

_DATA_URL_RE = re.compile(
    r"data:(image/(?:png|jpeg|jpg|webp|gif));base64,([A-Za-z0-9+/=\n\r]+)"
)

COVER_ASPECT_RATIO = "16:9"
# The shapes a still is asked for: 9:16 stories and reels, 4:5 and 1:1 feed
# posts, 16:9 links and slides (actions_blog.py repeats them as literals).
IMAGE_ASPECT_RATIOS = ("16:9", "1:1", "4:5", "9:16")
IMAGE_TITLE_CHARS = 80
# Where the generation guard says a refusal came from (ART5-1): logged, never the prompt.
IMAGE_GUARD_PATH = "tools.image"
IMAGE_SOURCE_TYPE = "agent_output"
_ERROR_DETAIL_CHARS = 200


class ImageNotMade(Exception):
    """The image model or the image store failed; the message is the tool's error."""


def _extract_image_from_response(content: str) -> Optional[tuple]:
    """Find the first base64 image in an LLM response. Returns (mime, b64) or None."""
    if not content:
        return None
    match = _DATA_URL_RE.search(content)
    if not match:
        return None
    mime = match.group(1)
    # Strip whitespace/newlines from the base64 chunk
    b64 = re.sub(r"\s+", "", match.group(2))
    return mime, b64


async def _image_from_model(workspace_id: UUID, full_prompt: str, context: str) -> tuple:
    """(mime, base64) from the configured image model; raises :class:`ImageNotMade`.

    The cost path of every image this tool makes: one call through the LLM manager, on the
    provider and model the settings name (``BLOG_COVER_PROVIDER``, OpenRouter by default, and
    ``BLOG_COVER_MODEL``: PRD-285 US-202), tracked as ``blog_cover_gen`` / ``cover_image``.
    Your own model server makes no images and is refused with a sentence. The prompt goes
    through the generation guard first (PRD-264 ART5-1): a refusal makes nothing.
    """
    from core import generation_guard
    from core.llm import create_llm_manager
    from core.llm.caller_routes import cover_image_refusal, cover_image_route
    from core.llm.model_policy_install import DisallowedModelError, enforce_install_chat_model

    provider, model = cover_image_route()
    refused = cover_image_refusal(provider)
    if refused:
        raise ImageNotMade(refused)
    try:
        enforce_install_chat_model(provider, model)
    except DisallowedModelError as exc:
        raise ImageNotMade(str(exc)) from exc
    request = generation_guard.GenerationRequest(path=IMAGE_GUARD_PATH, texts=(full_prompt,))
    verdict = await generation_guard.check(request, workspace_id=workspace_id)
    if not verdict.allowed:
        raise ImageNotMade(verdict.message)
    try:
        llm = create_llm_manager(
            service_name="blog_cover_gen",
            provider=provider,
            model=model,
            workspace_id=str(workspace_id),
            request_type="cover_image",
        )
        response = await llm.generate_response(
            messages=[{"role": "user", "content": full_prompt}],
        )
    except Exception as e:
        logger.error("Cover image LLM call failed: %s", e, exc_info=True)
        raise ImageNotMade(f"Image generation failed: {str(e)[:_ERROR_DETAIL_CHARS]}") from e

    content = getattr(response, "content", "") or ""
    extracted = _extract_image_from_response(content)
    if not extracted:
        logger.warning(
            "Cover image generation returned no image data | %s | content_len=%d", context, len(content),
        )
        raise ImageNotMade("Image model did not return base64 image data — try a clearer prompt")
    return _ai_marked(*extracted, context=context)


def _ai_marked(mime: str, b64: str, context: str) -> tuple:
    """PRD-264 EUAI-09: the model's image with the AI mark, before anything keeps it.
    One that cannot be read to mark it is not kept: :class:`ImageNotMade`."""
    from modules.documents.marked_images import marked_model_image

    try:
        return marked_model_image(mime, b64)
    except ValueError as e:
        logger.warning("Cover image could not be marked as AI-generated | %s | %s", context, e)
        raise ImageNotMade("The image model returned an image that could not be read — try again") from e


async def _saved_image(workspace_id: UUID, mime: str, b64: str) -> str:
    """The image store's id for the image (its provenance row recorded once it is kept,
    PRD-264 EUAI-09); raises :class:`ImageNotMade`."""
    from core.services.image_store import get_image_store
    from modules.documents.marked_images import record_model_image

    try:
        image_id = await get_image_store().save_image(b64, mime_type=mime, workspace_id=str(workspace_id))
    except Exception as e:
        logger.error("Image store save failed: %s", e, exc_info=True)
        raise ImageNotMade(f"Image upload failed: {str(e)[:_ERROR_DETAIL_CHARS]}") from e
    record_model_image(workspace_id, mime, b64)  # PRD-264 EUAI-09: the kept image's provenance row
    return image_id


def _image_url(image_id: str) -> str:
    from config import config
    from core.services.image_store import generated_image_path

    return f"{config.BACKEND_URL.rstrip('/')}{generated_image_path(image_id)}"


@a_keys_blog_write("platform_generate_cover_image")  # PRD-299 W3: a key's image (blog_key_writes)
async def generate_cover_image(
    db: Session, workspace_id: UUID, params: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Generate an image and save it to the standard image_store (S3 or local).
    With a post_id it is the post's 16:9 cover (blog_posts.cover_image_url);
    without one it is registered as an image Deliverable (PRD-251 US-117).
    """
    post_id = params.get("post_id")
    prompt = (params.get("prompt") or "").strip()
    aspect = params.get("aspect_ratio") or COVER_ASPECT_RATIO
    if not prompt:
        return {"success": False, "error": "prompt is required"}
    if aspect not in IMAGE_ASPECT_RATIOS:
        return {"success": False, "error": f"aspect_ratio must be one of {', '.join(IMAGE_ASPECT_RATIOS)}"}
    try:
        if post_id:
            if aspect != COVER_ASPECT_RATIO:
                return {"success": False, "error": f"A blog cover is {COVER_ASPECT_RATIO}; leave out aspect_ratio or post_id"}
            return await _cover_for_post(db, workspace_id, post_id, prompt)
        return await _image_deliverable(db, workspace_id, params, prompt, aspect)
    except ImageNotMade as e:
        return {"success": False, "error": str(e)}


async def _cover_for_post(db: Session, workspace_id: UUID, post_id: Any, prompt: str) -> Dict[str, Any]:
    """The blog cover: generated, saved, attached to the post."""
    from core.services.blog_service import BlogService

    svc = BlogService(db, workspace_id)
    try:
        post = svc.get_post(UUID(str(post_id)))
    except (ValueError, AttributeError):
        return {"success": False, "error": "Invalid post_id"}
    if not post:
        return {"success": False, "error": f"Post {post_id} not found"}

    full_prompt = (
        f"Generate a {COVER_ASPECT_RATIO} cover image for a blog post titled: '{post.title}'. "
        f"Image direction: {prompt}. "
        "Style: abstract/conceptual, modern and clean, no embedded text "
        "(title overlay handled by CSS). Output the image only."
    )
    mime, b64 = await _image_from_model(workspace_id, full_prompt, context=f"post_id={post_id}")
    image_id = await _saved_image(workspace_id, mime, b64)
    cover_url = _image_url(image_id)

    try:
        updated = await svc.update_post(post.id, cover_image_url=cover_url)
    except Exception as e:
        logger.error("Update post cover failed: %s", e, exc_info=True)
        return {"success": False, "error": f"Cover saved but post update failed: {str(e)[:_ERROR_DETAIL_CHARS]}"}

    if not updated:
        return {"success": False, "error": "Post not found during cover attach"}

    return {
        "success": True,
        "post_id": str(updated.id),
        "title": updated.title,
        "slug": updated.slug,
        "cover_image_url": cover_url,
        "image_id": image_id,
        "message": f"Cover image generated and attached to post '{updated.title}'.",
    }


async def _image_deliverable(
    db: Session, workspace_id: UUID, params: Dict[str, Any], prompt: str, aspect: str
) -> Dict[str, Any]:
    """A still with no blog post: generated, saved, registered as an image Deliverable."""
    full_prompt = (
        f"Generate a {aspect} image. Image direction: {prompt}. "
        "Style: modern and clean, no embedded text or lettering (any words are set "
        "by the template or the post). Output the image only."
    )
    style = _brand_style(db, workspace_id)  # PRD-251B US-B303: the brand kit's style profile
    if style:
        full_prompt = f"{full_prompt} {style}"
    mime, b64 = await _image_from_model(workspace_id, full_prompt, context=f"aspect={aspect}")
    image_id = await _saved_image(workspace_id, mime, b64)
    image_url = _image_url(image_id)
    title = (params.get("title") or "").strip()[:IMAGE_TITLE_CHARS] or prompt[:IMAGE_TITLE_CHARS]
    registration = _register_image(db, workspace_id, params, image_id=image_id, mime=mime, b64=b64,
                                   title=title, prompt=prompt, aspect=aspect)
    if not registration.get("success") or not registration.get("deliverable_id"):
        return {
            "success": False,
            "error": f"The image was saved ({image_url}) but not added to Deliverables: {registration.get('error')}",
            "image_id": image_id,
            "image_url": image_url,
        }
    return {
        "success": True,
        "deliverable_id": registration["deliverable_id"],
        "image_id": image_id,
        "image_url": image_url,
        "title": title,
        "aspect_ratio": aspect,
        "message": f"Image '{title}' ({aspect}) saved to Deliverables.",
    }


def _brand_style(db: Session, workspace_id: UUID) -> str:
    """The brand kit's style profile as one paragraph (PRD-251B US-B303); empty without one."""
    from core.models.workspaces import Workspace
    from modules.documents.brand_style import style_prompt

    workspace = db.get(Workspace, workspace_id)
    return style_prompt(workspace.settings if workspace is not None else None)


def _register_image(db: Session, workspace_id: UUID, params: Dict[str, Any], *, image_id: str, mime: str,
                    b64: str, title: str, prompt: str, aspect: str) -> Dict[str, Any]:
    """The image's Deliverable: its file is the image store's object, served by the image route."""
    import base64

    from core.services.image_store import generated_image_path, image_extension, image_key
    from services.deliverable_service import DeliverableService

    return DeliverableService(db, workspace_id).register(
        file_path=image_key(image_id, mime, str(workspace_id)),
        title=title,
        source_type=IMAGE_SOURCE_TYPE,
        agent_id=params.get("_agent_id"),
        agent_name=params.get("_agent_name"),
        artifact_type="image",
        storage_type="s3",
        file_type=image_extension(mime),
        file_size_bytes=len(base64.b64decode(b64)),
        preview_url=generated_image_path(image_id),
        preview_type="image",
        extra={"image_id": image_id, "prompt": prompt, "aspect_ratio": aspect, **made_by_the_key()},
    )
