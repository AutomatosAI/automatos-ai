"""PRD-299 wave 4, part knowledge-b: each new action's handler, wrapped as it must run.

The executor's handler table takes these entries. A Deliverable write runs behind ``held_to_the_rule`` (a server
key's call meets its rule again on the run after a person's yes, and its answer is read as a key reads it); the
template delete, the reprocess of every document and the generate hold their rules inside the handler.
"""
from typing import Callable, Dict

from modules.tools.discovery.deliverable_key_writes import ADD, DELETE, REMOVE, held_to_the_rule
from modules.tools.discovery.document_reprocess_all_writes import reprocess_all_documents
from modules.tools.discovery.handlers_deliverable_writes import (
    add_deliverable_to_knowledge,
    delete_deliverable,
    remove_deliverable_from_knowledge,
)
from modules.tools.discovery.handlers_document_generate import generate_document
from modules.tools.discovery.template_key_deletes import delete_template

HANDLERS: Dict[str, Callable] = {
    DELETE: held_to_the_rule(DELETE)(delete_deliverable),
    ADD: held_to_the_rule(ADD)(add_deliverable_to_knowledge),
    REMOVE: held_to_the_rule(REMOVE)(remove_deliverable_from_knowledge),
    "platform_delete_template": delete_template,
    "platform_reprocess_all_documents": reprocess_all_documents,
    "platform_generate_document": generate_document,
}

__all__ = ["HANDLERS"]
