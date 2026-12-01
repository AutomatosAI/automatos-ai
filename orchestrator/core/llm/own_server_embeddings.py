"""Embeddings on your own model server (PRD-285 §5.10, US-201).

The embedding provider ``own_server`` is served by the OpenAI embeddings client at an address the
install names. Everything is an install setting, read from ``config``; a workspace's saved address and
key (Settings → Model keys) are never read for embeddings, and neither is the credential store.

- **The address** is ``OWN_MODEL_EMBEDDING_BASE_URL``, else the chat address ``OWN_MODEL_BASE_URL``.
  With neither, nothing is built (:data:`NO_ADDRESS`): the SDK's own default address is never used.
- **Each address has its own key.** Embeddings sent to the chat address carry ``OWN_MODEL_API_KEY``.
  Sent to a different address, they carry ``OWN_MODEL_EMBEDDING_API_KEY``, or the no-key placeholder
  when that is empty, so ``OWN_MODEL_API_KEY`` never leaves for another address. "The same address"
  means the same text after trimming, compared as written.
- **The size is declared, never guessed:** ``OWN_MODEL_EMBEDDING_DIMENSION``. With none, nothing is
  built, and start-up refuses (``core.llm.embedding_sizes``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from config import config

OWN_SERVER = "own_server"
SIZE_SETTING = "OWN_MODEL_EMBEDDING_DIMENSION"
PAGE = "docs/deployment-infrastructure/your-own-model-server.md"

NO_ADDRESS = (
    "no address is set for embeddings on your own model server: set OWN_MODEL_EMBEDDING_BASE_URL, or "
    "OWN_MODEL_BASE_URL to use the chat server's address"
)
NO_SIZE = (
    "OWN_MODEL_EMBEDDING_DIMENSION is not set to the size of the vectors your own model server's "
    "embedding model gives"
)
NO_MODEL = "no embedding model is named for your own model server: set EMBEDDING_MODEL"
# Saving embeddings.provider=own_server before the environment can serve it is refused: at the next
# start a missing size would leave embeddings refused (core.llm.embedding_sizes).
PROVIDER_SETTING = ("embeddings", "provider")
SAVE_NEEDS_ADDRESS = "set OWN_MODEL_EMBEDDING_BASE_URL, or OWN_MODEL_BASE_URL, to your server's address"
SAVE_NEEDS_SIZE = "set OWN_MODEL_EMBEDDING_DIMENSION to the size of the vectors its embedding model gives"
SAVE_REFUSED = ("Embeddings cannot be moved to your own model server until the install is set up for it: "
                "{missing}, in the environment, then restart and choose it again.")


@dataclass(frozen=True)
class EmbeddingRoute:
    """Where embeddings on your own model server go, and the key that address is given. The key is
    never part of the text form, so a log line of a route never shows it."""

    base_url: str
    api_key: str = field(repr=False)


def _trimmed(value: Any) -> str:
    return str(value or "").strip()


def embedding_address() -> str:
    """``OWN_MODEL_EMBEDDING_BASE_URL``, else ``OWN_MODEL_BASE_URL``, trimmed; empty when neither is set."""
    return _trimmed(config.OWN_MODEL_EMBEDDING_BASE_URL) or _trimmed(config.OWN_MODEL_BASE_URL)


def _key_for(address: str) -> str:
    """The key ``address`` is given: the chat key at the chat address, the embedding key anywhere else,
    and the no-key placeholder when that key is empty."""
    from core.llm.providers import NO_KEY_PLACEHOLDER

    at_chat_address = address == _trimmed(config.OWN_MODEL_BASE_URL)
    key = config.OWN_MODEL_API_KEY if at_chat_address else config.OWN_MODEL_EMBEDDING_API_KEY
    return _trimmed(key) or NO_KEY_PLACEHOLDER


def embedding_route() -> Optional[EmbeddingRoute]:
    """The address embeddings go to and its key; None when no address is set."""
    address = embedding_address()
    if not address:
        return None
    return EmbeddingRoute(base_url=address, api_key=_key_for(address))


def declared_size() -> int:
    """``OWN_MODEL_EMBEDDING_DIMENSION``; 0 when it is not a positive whole number (not declared)."""
    size = config.OWN_MODEL_EMBEDDING_DIMENSION
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        return 0
    return size


def refusal(model: Optional[str]) -> Optional[str]:
    """Why embeddings on your own model server cannot be built, as a plain sentence; None when they can.
    Reads settings only: no call is made."""
    if not embedding_address():
        return NO_ADDRESS
    if not declared_size():
        return NO_SIZE
    if not _trimmed(model):
        return NO_MODEL
    return None


def save_refusal(category: Optional[str], key: Optional[str], value: Optional[str]) -> Optional[str]:
    """Why writing ``value`` to the ``embeddings.provider`` system setting is refused, as a plain
    sentence naming the settings to set; None when it may be saved. ``own_server`` is refused while no
    address or no declared size is set in the environment, so a choice in Settings can never leave the
    install with embeddings it cannot serve. Every other setting and value: None. Reads settings only."""
    if ((category or "").strip(), (key or "").strip()) != PROVIDER_SETTING:
        return None
    if _trimmed(value).lower() != OWN_SERVER:
        return None
    missing = [need for need, gap in ((SAVE_NEEDS_ADDRESS, not embedding_address()),
                                      (SAVE_NEEDS_SIZE, not declared_size())) if gap]
    return SAVE_REFUSED.format(missing=" and ".join(missing)) if missing else None


def embedding_config(model: str, cache_dir: Optional[str] = None) -> Any:
    """The client settings for embeddings on your own model server: its address, its key and the
    declared size. Call it only when :func:`refusal` says nothing stops them."""
    from core.llm.clients.base import EmbeddingConfig, EmbeddingProvider

    route = embedding_route()
    if route is None:
        raise ValueError(NO_ADDRESS)
    return EmbeddingConfig(provider=EmbeddingProvider.OWN_SERVER, model=_trimmed(model), dimension=declared_size(),
                           api_key=route.api_key, base_url=route.base_url, cache_dir=cache_dir)


__all__ = ["EmbeddingRoute", "NO_ADDRESS", "NO_MODEL", "NO_SIZE", "OWN_SERVER", "PAGE", "SAVE_REFUSED", "SIZE_SETTING",
           "declared_size", "embedding_address", "embedding_config", "embedding_route", "refusal", "save_refusal"]
