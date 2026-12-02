"""The provider and model two self-choosing callers ask for (PRD-285 US-202, §5.11).

Memory distilling and the blog cover image each read a model setting, and chose their provider
on their own: the distiller from the model's name (``vendor_fit.fitted``), the cover image by
naming OpenRouter in code. Each now reads a provider setting beside its model setting
(``config.MEMORY_DISTILL_PROVIDER``, ``config.BLOG_COVER_PROVIDER``). One function per caller
answers both, so the caller and "where model calls go" (``core.llm.call_map``) read them the same
way.

- **Memory distilling.** A provider set is used as given with the model. Empty, the provider is
  left to ``create_llm_manager``, which fits it from the model's name as before: a name alone
  never selects your own model server, because a name can exist under two providers.
- **The blog cover image.** It makes an image, which a plain chat server does not do, so your own
  model server is refused with a sentence the tool returns.
"""
from __future__ import annotations

from typing import Optional, Tuple

from config import config
from core.llm.providers import normalize_slug

OWN_SERVER = "own_server"
# Providers that answer chat only: an image is never asked of them.
NO_IMAGE_PROVIDERS = frozenset({OWN_SERVER})
NO_IMAGES_ON_OWN_SERVER = (
    "Blog cover images can't be made on your own model server: it answers chat, not images. "
    "Set content_creation.blog_cover_provider (or BLOG_COVER_PROVIDER) to a provider that makes "
    "images, such as openrouter."
)


def distill_route() -> Tuple[Optional[str], str]:
    """``(provider, model)`` memory distilling asks ``create_llm_manager`` for: the provider setting
    as given, or None when it is empty (the provider is then fitted from the model's name)."""
    provider = (config.MEMORY_DISTILL_PROVIDER or "").strip().lower() or None
    return provider, config.MEMORY_DISTILL_MODEL


def cover_image_route() -> Tuple[str, str]:
    """``(provider, model)`` the blog cover image is made on (``BLOG_COVER_PROVIDER``, ``BLOG_COVER_MODEL``)."""
    return config.BLOG_COVER_PROVIDER, config.BLOG_COVER_MODEL


def cover_image_refusal(provider: Optional[str]) -> Optional[str]:
    """The sentence the cover image tool answers when ``provider`` makes no images, else None."""
    slug = normalize_slug(provider) or (provider or "").strip().lower()
    return NO_IMAGES_ON_OWN_SERVER if slug in NO_IMAGE_PROVIDERS else None


__all__ = [
    "NO_IMAGES_ON_OWN_SERVER", "NO_IMAGE_PROVIDERS", "cover_image_refusal", "cover_image_route", "distill_route",
]
