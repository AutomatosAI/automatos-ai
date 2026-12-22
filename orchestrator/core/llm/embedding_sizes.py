"""Sizes that agree at start-up (PRD-278 US-502, as the Wave 5 review settled it).

An index takes vectors of one size. Start-up compares the provider's vectors with each index
that is really in use:

- ``S3_VECTORS_DIMENSION``, the document index's, when ``S3_VECTORS_ENABLED`` is on (the index
  is made at that size and refuses any other);
- ``FIELD_EMBEDDING_DIM``, the memory store's collections', when the memory store answers at
  start (``memory_store_answers``). Its address has a default, so a set address says nothing.

**Bedrock refuses to start** when an index in use expects another size than its vectors have:
``VECTOR_STORE_DIMENSIONS``, cut to the model's largest output when that is smaller. Bedrock
is new, so no running deployment is stopped by this, and every new install meets it (Titan V2
gives 1,024; the sizes default to 2,048). With Bedrock every one of these settings is read from
the environment, never from a stored setting, so the message's fix needs no settings page.

**Your own model server refuses to start** (PRD-285 §5.10) when an index in use expects another size
than ``OWN_MODEL_EMBEDDING_DIMENSION``, the size declared for its vectors, and when that size is not
set and the environment chose it (``EMBEDDING_PROVIDER=own_server``). Chosen by the stored setting
with no size, the start goes on with an error logged: a choice in Settings never stops a start. The
size is never guessed: a name on your own server is the server's own and says nothing of it. It is
read from the environment, as Bedrock's is, and no call is made to the server.

**Any other provider never refuses.** When its model is known (OpenRouter's and OpenAI's
tables) and smaller than an index in use, one warning names the settings and both numbers,
and the install starts, as it did before Wave 5.

The size the vectors are cut to is not compared on its own: nothing a write reaches is made at
that size for Bedrock (its vectors report their real length, which ingestion and the code index
follow), and for another provider the comparison would refuse installs that work today.

It runs once per worker, before that worker listens. For Bedrock it reads only the
environment, so every worker and replica sees the same. For another provider it reads the
``embeddings`` system settings: a replica that starts before the boot leader has seeded them
reads the environment instead, and can only warn. A stored size that is not a number never
stops a start (``embedding_manager``: logged once, ``VECTOR_STORE_DIMENSIONS`` used).
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, List, Optional, Tuple

from config import config

logger = logging.getLogger(__name__)

PAGE = "docs/deployment-infrastructure/bedrock-embeddings.md"
OWN_SERVER_PAGE = "docs/deployment-infrastructure/your-own-model-server.md"
BEDROCK = "bedrock"
OWN_SERVER = "own_server"
# How long start-up waits for the memory store to answer before treating it as not in use.
MEMORY_STORE_PROBE_TIMEOUT_S = 3.0
# Logged at start when the stored embeddings.provider setting is own_server with no declared size.
STORED_CHOICE_SIZE_MISSING = (
    "The embeddings 'provider' system setting is own_server, but OWN_MODEL_EMBEDDING_DIMENSION is not set to "
    "the size of the vectors your own model server's embedding model gives: embeddings are refused until it "
    "is set in the environment. Starting anyway. See %s.")


class EmbeddingSettingsError(RuntimeError):
    """The embedding settings cannot work: Bedrock vectors an index in use cannot take, or a
    Bedrock model that is not supported."""


def model_dimension(provider: str, model: Optional[str]) -> Optional[int]:
    """The most dimensions ``provider``'s ``model`` produces, from a table; None when unknown.
    Raises ``EmbeddingSettingsError`` for a Bedrock model that is not supported."""
    from core.llm.clients.bedrock_embedding import UnsupportedBedrockEmbeddingModel, supported_model
    from core.llm.clients.openai_embedding import openai_model_dimension
    from core.llm.clients.openrouter_embedding import OPENROUTER_EMBEDDING_MODELS

    if provider == BEDROCK:
        try:
            return supported_model(model or "").dimension
        except UnsupportedBedrockEmbeddingModel as exc:
            raise EmbeddingSettingsError(str(exc)) from None
    if provider == "openrouter":
        known = OPENROUTER_EMBEDDING_MODELS.get(model or "")
        return known[0] if known else None
    if provider in ("openai", "azure"):
        return openai_model_dimension(model)
    return None


async def memory_store_answers(transport: Any = None) -> bool:
    """True when the memory store (``QDRANT_URL``) answers a listing of its collections within
    ``MEMORY_STORE_PROBE_TIMEOUT_S``: the sign it is in use. No address, or no answer: False."""
    if not config.QDRANT_URL:
        return False
    from core.qdrant.client import QdrantRestClient

    client = QdrantRestClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY or None,
                              timeout=MEMORY_STORE_PROBE_TIMEOUT_S, transport=transport)
    try:
        await client.get_collections()
        return True
    except Exception as exc:  # noqa: BLE001 — logged; a store that does not answer is not compared
        logger.info("Embedding sizes: the memory store did not answer at start (%s); FIELD_EMBEDDING_DIM "
                    "is not compared", type(exc).__name__)
        return False
    finally:
        await client.aclose()


async def indexes_in_use(field_matters: bool) -> List[Tuple[str, int]]:
    """Each index size setting whose index is in use, with its value. The memory store is asked
    only when ``field_matters`` (its size would not agree), so an agreeing install sends nothing."""
    sizes = []
    if config.S3_VECTORS_ENABLED:
        sizes.append(("S3_VECTORS_DIMENSION", int(config.S3_VECTORS_DIMENSION)))
    if field_matters and await memory_store_answers():
        sizes.append(("FIELD_EMBEDDING_DIM", int(config.FIELD_EMBEDDING_DIM)))
    return sizes


def _named(sizes: List[Tuple[str, int]]) -> str:
    return "; ".join(f"{name} is {size}" for name, size in sizes)


def bedrock_refusal(model: str, produced: int, length: int, gaps: List[Tuple[str, int]]) -> EmbeddingSettingsError:
    """The refusal: the model, its vectors' length, each index in use that expects another size,
    and the fix, made in the environment (the API is down while an operator reads it)."""
    cut = f"VECTOR_STORE_DIMENSIONS is {config.VECTOR_STORE_DIMENSIONS}"
    if int(config.VECTOR_STORE_DIMENSIONS) > produced:
        cut += f", more than the model's {produced}"
    return EmbeddingSettingsError(
        f"EMBEDDING_PROVIDER is bedrock: the model '{model}' produces at most {produced} dimensions, so its "
        f"vectors here are {length} long ({cut}). These indexes in use expect another size: {_named(gaps)}. "
        f"Set each of them to {length} in the environment and start again. With Bedrock every size is read "
        f"from the environment: VECTOR_STORE_DIMENSIONS wins over the stored 'dimensions' system setting, and "
        f"EMBEDDING_PROVIDER and EMBEDDING_MODEL over the stored 'provider' and 'model', so no settings page is "
        f"needed. An index already built at another size has to be built again. See {PAGE}.")


async def _check_bedrock(model: str, produced: int, cut_to: int) -> None:
    length = min(cut_to, produced)
    sizes = await indexes_in_use(field_matters=int(config.FIELD_EMBEDDING_DIM) != length)
    gaps = [(name, size) for name, size in sizes if size != length]
    if gaps:
        raise bedrock_refusal(model, produced, length, gaps)
    logger.info("Embedding sizes agree: Bedrock '%s' vectors are %d long", model, length)


async def _warn_if_small(provider: str, model: Optional[str], produced: int) -> None:
    sizes = await indexes_in_use(field_matters=int(config.FIELD_EMBEDDING_DIM) > produced)
    small_for = [(name, size) for name, size in sizes if size > produced]
    if not small_for:
        return
    logger.warning(
        "The embedding model '%s' (provider %s) produces at most %d dimensions, fewer than these indexes in use "
        "expect: %s. Writes to them will fail until each is set to %d in the environment and the index is built "
        "again. The stored 'provider', 'model' and 'dimensions' system settings win over EMBEDDING_PROVIDER, "
        "EMBEDDING_MODEL and VECTOR_STORE_DIMENSIONS. Starting anyway. See %s.",
        model, provider, produced, _named(small_for), produced, PAGE)


def own_server_size_missing() -> EmbeddingSettingsError:
    """The refusal for your own model server with no declared size: the size is never guessed."""
    return EmbeddingSettingsError(
        f"The embedding provider is {OWN_SERVER}, and OWN_MODEL_EMBEDDING_DIMENSION is "
        f"{config.OWN_MODEL_EMBEDDING_DIMENSION!r}: it must be the size of the vectors your own model server's "
        f"embedding model gives. The size is never guessed. Set it in the environment, set each index in use "
        f"(S3_VECTORS_DIMENSION, FIELD_EMBEDDING_DIM) to the same size, and start again. See {OWN_SERVER_PAGE}.")


def own_server_refusal(model: Optional[str], declared: int, gaps: List[Tuple[str, int]]) -> EmbeddingSettingsError:
    """The refusal for your own model server: the declared size, each index in use that expects
    another size, and the fix, made in the environment."""
    return EmbeddingSettingsError(
        f"The embedding provider is {OWN_SERVER}: OWN_MODEL_EMBEDDING_DIMENSION is {declared}, the size "
        f"declared for the vectors of '{model}' on your own model server. These indexes in use expect another "
        f"size: {_named(gaps)}. Set OWN_MODEL_EMBEDDING_DIMENSION to the model's real size and each of these "
        f"to the same size in the environment, and start again. An index already built at another size has to "
        f"be built again. See {OWN_SERVER_PAGE}.")


def own_server_from_environment() -> bool:
    """Your own model server is chosen in the environment (``EMBEDDING_PROVIDER=own_server``, or an
    install model lock, which the environment sets), not by the stored ``embeddings.provider`` setting."""
    from core.llm.model_policy_install import current_install_policy

    named = (config.EMBEDDING_PROVIDER or "").strip().lower()
    return named == OWN_SERVER or current_install_policy() is not None


async def _check_own_server(model: Optional[str], declared: int) -> None:
    """Your own model server refuses the start with a declared size that an index in use does not take,
    and with no declared size when the environment chose it (PRD-285 §5.10). Chosen by the stored
    setting with no declared size, the start goes on with an error logged that names the setting:
    a choice in Settings never stops the install from starting, and embeddings are refused when used
    (``own_server_embeddings.refusal``). No call is made to the server."""
    if declared <= 0:
        if own_server_from_environment():
            raise own_server_size_missing()
        logger.error(STORED_CHOICE_SIZE_MISSING, OWN_SERVER_PAGE)
        return
    sizes = await indexes_in_use(field_matters=int(config.FIELD_EMBEDDING_DIM) != declared)
    gaps = [(name, size) for name, size in sizes if size != declared]
    if gaps:
        raise own_server_refusal(model, declared, gaps)
    logger.info("Embedding sizes agree: your own model server's '%s' vectors are declared %d long", model, declared)


async def verify_embedding_sizes() -> None:
    """Start-up: compare the provider's vectors with the indexes in use. Raises, aborting boot,
    for Bedrock (a size an index cannot take, or a model that is not supported) and for your own
    model server (a declared size an index in use cannot take, or no declared size when the
    environment chose it; chosen by the stored setting, a missing size is logged); for any other
    provider at most one warning. The settings read runs in a worker thread."""
    from core.llm.embedding_manager import read_embedding_choice

    choice = await asyncio.to_thread(read_embedding_choice)
    if not choice.is_set:
        return
    if choice.provider == OWN_SERVER:
        await _check_own_server(choice.model, choice.dimension)
        return
    produced = model_dimension(choice.provider, choice.model)
    if produced is None:
        logger.info("Embedding sizes not checked: the dimensions of '%s' (%s) are not known here",
                    choice.model, choice.provider)
        return
    if choice.provider == BEDROCK:
        await _check_bedrock(choice.model, produced, choice.dimension)
    else:
        await _warn_if_small(choice.provider, choice.model, produced)


__all__ = ["EmbeddingSettingsError", "MEMORY_STORE_PROBE_TIMEOUT_S", "bedrock_refusal", "indexes_in_use",
           "memory_store_answers", "model_dimension", "own_server_from_environment", "own_server_refusal",
           "own_server_size_missing", "verify_embedding_sizes"]
