"""``platform_generate_document`` (PRD-299 wave 4): a document made from a template and filed as a Deliverable, as
``POST /api/documents/generate`` makes one. Handler: ``handlers_document_generate``; what a server key sends and
reads: ``document_generate_key_view``."""

from .action_registry import ActionDefinition, ActionRegistry

TITLE_MAX = 255
TAG_CHARS = 40
TAGS_MAX = 10


def _parameters() -> dict:
    """The action's parameters, built fresh for each registration."""
    return {
        "type": "object",
        "properties": {
            "title": {"type": "string", "minLength": 1, "maxLength": TITLE_MAX,
                      "description": "The document's title, also the Deliverable's."},
            "format": {"type": "string", "enum": ["pdf", "docx", "xlsx", "social_image", "social_video"],
                       "description": "What to make."},
            "data": {"type": "object",
                     "description": "The fields the template takes (platform_get_template_schema lists them). "
                                    "With no template: 'sections' (a list of {title, content}) or 'content'."},
            "template_id": {"type": "string", "format": "uuid",
                            "description": "The template's id from platform_list_templates."},
            "template_name": {"type": "string", "maxLength": TITLE_MAX,
                              "description": "The template's name, instead of template_id."},
            "tags": {"type": "array", "items": {"type": "string", "maxLength": TAG_CHARS},
                     "maxItems": TAGS_MAX, "description": "The Deliverable's own tags."},
        },
        "required": ["title", "format", "data"],
    }


def register_document_generate_actions(registry: ActionRegistry) -> None:
    """Register platform_generate_document."""
    registry.register(ActionDefinition(
        name="platform_generate_document",
        description=(
            "Make a document (pdf, docx, xlsx, or a social image or video) from a template and the data it "
            "expects, and file it as a Deliverable. Name the template by template_id or template_name; get its "
            "fields with platform_get_template_schema first. A social image or video needs its template."
        ),
        category="documents",
        parameters=_parameters(),
        permission_level="write",
        requires_confirmation=False,
        tags=["documents", "templates", "generate", "deliverables"],
        examples=["make the monthly report PDF from the report template", "generate an invoice as a docx"],
    ))


__all__ = ["register_document_generate_actions"]
