"""``platform_reprocess_all_documents`` (PRD-299 wave 4): every document the caller reads rebuilt from its stored
source, as ``POST /api/documents/reprocess-all`` rebuilds them. A person confirms first, for every caller. Handler
and a server key's rule: ``document_reprocess_all_writes``."""

from .action_registry import ActionDefinition, ActionRegistry


def register_document_reprocess_all_actions(registry: ActionRegistry) -> None:
    """Register platform_reprocess_all_documents."""
    registry.register(ActionDefinition(
        name="platform_reprocess_all_documents",
        description=(
            "Rebuild the chunks and embeddings of every document in the knowledge base you can read, from "
            "their stored sources, for example after the embedding model or chunking changed. Documents being "
            "processed now are skipped. Runs in the background; a person confirms first. To rebuild one "
            "document, use platform_reprocess_document."
        ),
        category="documents",
        parameters={"type": "object", "properties": {}, "required": []},
        permission_level="write",
        requires_confirmation=True,
        tags=["documents", "reprocess", "embed", "write", "bulk"],
        examples=["reprocess all documents", "re-embed the whole knowledge base"],
    ))


__all__ = ["register_document_reprocess_all_actions"]
