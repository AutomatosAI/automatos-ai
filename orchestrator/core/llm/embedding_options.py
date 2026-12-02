"""The in-process embedder is offered only where it can load (PRD-285 D-10, row B13).

``huggingface_local`` runs a model inside the API process with the ``sentence-transformers`` library,
which the shipped image does not install. Where the library is missing:

- the settings screen is not offered it: :func:`offered_rules` takes it out of the ``embeddings.provider``
  setting's allowed values as the settings API hands them out (the stored row is never changed, so an
  image that has the library offers it again with no seed run);
- choosing it by a setting gives :data:`LOCAL_EMBEDDER_MISSING`, a plain sentence that says the library
  is not installed and names ``own_server`` as the way to run an embedder you host
  (``EmbeddingManager``), never a set-up failure named by its exception class.

Where the library is present, nothing changes. The library is never added here.
"""
from __future__ import annotations

from typing import Any, Optional

LOCAL_EMBEDDER = "huggingface_local"
EMBEDDINGS_CATEGORY = "embeddings"
PROVIDER_KEY = "provider"
OPTIONS_RULE = "options"

LOCAL_EMBEDDER_MISSING = (
    "the sentence-transformers library it needs is not installed in this image. To run an embedder "
    "you host, set the embedding provider to own_server (your own model server)"
)


def local_embedder_installed() -> bool:
    """Can ``huggingface_local`` load here: did its client import ``sentence-transformers``?

    The client's own import is read, so this says what building the provider would find."""
    from core.llm.clients import huggingface_embedding

    return huggingface_embedding.SentenceTransformer is not None


def offered_rules(category: Optional[str], key: Optional[str], rules: Any) -> Any:
    """A setting's validation rules as the settings screen is given them.

    For the ``embeddings.provider`` setting where the in-process embedder cannot load, a new dict
    without ``huggingface_local`` in its allowed values. Every other setting, and this one where the
    library is present, gets ``rules`` back unchanged. ``rules`` itself is never changed."""
    if category != EMBEDDINGS_CATEGORY or key != PROVIDER_KEY or not isinstance(rules, dict):
        return rules
    options = rules.get(OPTIONS_RULE)
    if not isinstance(options, list) or LOCAL_EMBEDDER not in options or local_embedder_installed():
        return rules
    return {**rules, OPTIONS_RULE: [option for option in options if option != LOCAL_EMBEDDER]}


__all__ = ["LOCAL_EMBEDDER", "LOCAL_EMBEDDER_MISSING", "local_embedder_installed", "offered_rules"]
