"""PRD-293 §4.8: embeddings and reranking, on Models' card for the whole install (§4.2: System & Embeddings).

The two retrieval priors have no screen of their own: they sit in Models' Advanced card (D30).

None names an environment twin: ``EMBEDDING_PROVIDER`` and ``EMBEDDING_MODEL`` are read only when the
row is empty, which a seeded row never is, and the reranking switch has none. The reranking key is not
a setting: it is kept in the install's key store.
"""
from __future__ import annotations

from core.settings_register.entry import OPERATOR, SettingEntry, seed_fields

SECTION = "models"
EMBEDDINGS = "embeddings"

_EMBEDDING_MANAGER = "orchestrator/core/llm/embedding_manager.py"
_RAG_SERVICE = "orchestrator/modules/rag/service.py"
_RAG_CONFIG = "orchestrator/modules/rag/config.py"
_RERANK_MANAGER = "orchestrator/core/llm/rerank_manager.py"

_PROVIDER = SettingEntry(
    category=EMBEDDINGS, key="provider", section=SECTION, label="Embeddings: Provider", changed_by=OPERATOR,
    readers=(_EMBEDDING_MANAGER, "orchestrator/core/llm/own_server_embeddings.py"),
    default="openrouter",
    help="Which provider turns documents and questions into vectors for search; disabled turns document "
         "search off.",
    seed=seed_fields(
        "string",
        "Which provider serves embeddings. OpenRouter routes to "
        "Qwen/Cohere/OpenAI; `azure` uses Microsoft Foundry over v1; `own_server` is your own model server, at the "
        "address OWN_MODEL_EMBEDDING_BASE_URL (else OWN_MODEL_BASE_URL) with the "
        "size OWN_MODEL_EMBEDDING_DIMENSION; pick `disabled` to turn off RAG entirely.",
        required=True,
        rules={
            "options": ["openrouter", "openai", "azure", "google", "cohere", "bedrock", "own_server", "huggingface_local",
                        "huggingface_api", "disabled"],
        },
    ),
)

_MODEL = SettingEntry(
    category=EMBEDDINGS, key="model", section=SECTION, label="Embeddings: Model", changed_by=OPERATOR,
    readers=(_EMBEDDING_MANAGER,), default="qwen/qwen3-embedding-8b",
    help="The model that turns documents and questions into vectors.",
    seed=seed_fields(
        "string",
        "Which embedding model converts text to vectors. The default "
        "(Qwen3-8B) is multilingual and supports Matryoshka truncation.",
        required=True,
    ),
)

_DIMENSIONS = SettingEntry(
    category=EMBEDDINGS, key="dimensions", section=SECTION, label="Embeddings: Vector size", changed_by=OPERATOR,
    readers=(_EMBEDDING_MANAGER, "orchestrator/core/llm/clients/base.py", _RAG_CONFIG,
             "orchestrator/modules/search/optimization/context_optimizer.py"),
    default="2048",
    help="The size of each vector; it must match the vector store's index.",
    seed=seed_fields(
        "number",
        "Vector size. Qwen3-8B supports Matryoshka truncation to 2048 "
        "(default) or smaller. Must match the vector store's index dim.",
        rules={"min": 128, "max": 4096},
    ),
)

_CHUNK_SIZE = SettingEntry(
    category=EMBEDDINGS, key="chunk_size", section=SECTION, label="Embeddings: Chunk size", changed_by=OPERATOR,
    readers=(_RAG_SERVICE, _RAG_CONFIG), default="512",
    help="How many characters each piece of a document holds when it is stored for search.",
    seed=seed_fields(
        "number", "Document chunk size (characters) for embedding ingestion.", rules={"min": 64, "max": 4096},
    ),
)

_CACHE_DIR = SettingEntry(
    category=EMBEDDINGS, key="cache_dir", section=SECTION, label="Embeddings: Model cache folder",
    changed_by=OPERATOR, readers=(_EMBEDDING_MANAGER,), default="./model_cache",
    help="The folder where an embedding model run inside the server keeps its downloaded files.",
    seed=seed_fields("string", "Directory for cached embedding model weights."),
)

_RERANK_ENABLED = SettingEntry(
    category=EMBEDDINGS, key="rerank_enabled", section=SECTION, label="Reranking", changed_by=OPERATOR,
    readers=(_RERANK_MANAGER,), default="true",
    help="Document search reorders what it finds with Cohere's reranking model, when the install holds a "
         "Cohere key.",
    seed=seed_fields(
        "boolean",
        "Re-rank vector search hits with Cohere. Uses the install's Cohere key (Settings → Models).",
        rules={"options": ["true", "false"]},
    ),
)

_RERANK_MODEL = SettingEntry(
    category=EMBEDDINGS, key="rerank_model", section=SECTION, label="Reranking model", changed_by=OPERATOR,
    readers=(_RERANK_MANAGER,), default="rerank-v3.5",
    help="The Cohere model that reorders document search hits.",
    seed=seed_fields(
        "string",
        "Cohere rerank model.",
        rules={"options": ["rerank-v3.5", "rerank-english-v3.0", "rerank-multilingual-v3.0"]},
    ),
)

_UPLOAD_PRIOR = SettingEntry(
    category=EMBEDDINGS, key="rag_upload_prior", section=SECTION, label="Lift for the owner's own documents",
    changed_by=OPERATOR, readers=(_RAG_SERVICE,), default="0.05", advanced=True,
    help="How much the owner's own documents are lifted over agents' reports when search scores are nearly "
         "equal; 0 turns it off.",
    seed=seed_fields(
        "number",
        "Retrieval: the lift the owner's own documents get over agents' "
        "reports (0.05 = 5%), so an upload wins a near tie (F088). Only "
        "near-equal scores change order. 0 disables.",
        rules={"min": 0, "max": 0.5},
    ),
)

_RECENCY_PRIOR = SettingEntry(
    category=EMBEDDINGS, key="rag_recency_prior", section=SECTION, label="Lift for the newest document",
    changed_by=OPERATOR, readers=(_RAG_SERVICE,), default="0.02", advanced=True,
    help="How much the newest of the documents found is lifted over the oldest when search scores are nearly "
         "equal; 0 turns it off.",
    seed=seed_fields(
        "number",
        "Retrieval: the lift the newest document among the hits gets "
        "over the oldest (0.02 = 2%, scaled in between), so the newer "
        "copy wins a near tie (F088). 0 disables.",
        rules={"min": 0, "max": 0.5},
    ),
)

EMBEDDING_ENTRIES: tuple[SettingEntry, ...] = (
    _PROVIDER, _MODEL, _DIMENSIONS, _CHUNK_SIZE, _CACHE_DIR, _RERANK_ENABLED, _RERANK_MODEL,
    _UPLOAD_PRIOR, _RECENCY_PRIOR,
)

__all__ = ["EMBEDDING_ENTRIES"]
