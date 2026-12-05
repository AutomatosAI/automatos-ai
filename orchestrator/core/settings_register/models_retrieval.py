"""PRD-293 §4.8, D30 and US-413: document search's switches under ``rag``, in Models' Advanced card.

``config.py`` reads each with ``core.llm.manager.get_system_setting("rag", <key>, <default>)``: the
row when it holds a value, else the default written beside the read. No seed wrote them before
US-413; each is now seeded with that same default, so search runs as it did. The environment is
read only when the database cannot be, so none names an environment twin.

``rag.min_similarity`` and ``rag.top_k`` have readers in ``config.py`` that nothing calls, and the
reranking keys belong to the one reranking place (D14): none of those is here.
"""
from __future__ import annotations

from core.settings_register.entry import OPERATOR, SettingEntry, seed_fields

SECTION = "models"
RAG = "rag"

_CONFIG = "orchestrator/config.py"
_ON_OFF = {"options": ["true", "false"]}


def _retrieval(key: str, label: str, default: str, value_type: str, description: str, help: str) -> SettingEntry:
    rules = _ON_OFF if value_type == "boolean" else None
    return SettingEntry(
        category=RAG, key=key, section=SECTION, label=label, changed_by=OPERATOR, readers=(_CONFIG,),
        default=default, advanced=True, help=help, seed=seed_fields(value_type, description, rules=rules),
    )


RETRIEVAL_ENTRIES: tuple[SettingEntry, ...] = (
    _retrieval(
        "hybrid_enabled", "Search by words as well as meaning", "true", "boolean",
        "Document search adds a keyword (BM25) search to the meaning (vector) search and merges the two. "
        "Off: meaning only.",
        "Document search matches the words of a question as well as its meaning; off searches by meaning "
        "only.",
    ),
    _retrieval(
        "query_enhancement_enabled", "Rewrite the question before searching", "false", "boolean",
        "Before document search, a model rewrites, splits and expands the question, at about four extra "
        "model calls a search.",
        "Before searching the documents, a model rewrites and expands the question, at several extra model "
        "calls a search.",
    ),
    _retrieval(
        "contextual_annotations_enabled", "Note where each piece of a document sits", "false", "boolean",
        "When a document is added or reprocessed, a model writes a short note for each piece placing it in "
        "the whole document.",
        "When a document is added or reprocessed, a model writes a short note for each piece saying where "
        "it sits in the document.",
    ),
    _retrieval(
        "contextual_annotation_model", "Model that writes those notes", "claude-haiku-4-5", "string",
        "The model that writes the notes placing each piece of a document.",
        "The model that writes the notes placing each piece of a document.",
    ),
)

__all__ = ["RETRIEVAL_ENTRIES"]
