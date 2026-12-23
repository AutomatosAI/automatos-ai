"""A skill's record and the skill recommendation, as platform actions (PRD-299 wave 4).

``platform_get_skill`` reads one skill's record (``GET /api/v1/skills/{skill_id}``) and ``platform_recommend_skills``
scores skills for a task (``POST /api/v1/skills/recommend``), each through ``services/skill_records.py`` as the
routes do. Handlers: ``handlers_skill_reads.py``.
"""
from .action_registry import ActionDefinition, ActionRegistry


def register_skill_read_actions(registry: ActionRegistry) -> None:
    """Register the two skill reads."""
    _register_get_skill(registry)
    _register_recommend(registry)


def _register_get_skill(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_get_skill",
        description=(
            "Read one skill's record by its id: name, description, type, category, version, source, tags, whether "
            "it is active, and its files (path, type, size, estimated tokens, load level). It works on any "
            "Marketplace skill and on the workspace's own skills. For the skill's text, use "
            "platform_get_skill_content."
        ),
        category="skills",
        parameters={
            "type": "object",
            "properties": {
                "skill_id": {"type": "integer", "minimum": 1,
                             "description": "The skill's id, a whole number (from platform_list_workspace_skills "
                                            "or platform_browse_marketplace_skills)."},
            },
            "required": ["skill_id"],
        },
        permission_level="read",
        tags=["skills", "details", "files", "record"],
        examples=["show me skill 42", "what files does that skill have?", "is that skill active?"],
    ))


def _register_recommend(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_recommend_skills",
        description=(
            "Recommend skills for a task description: active Marketplace skills and the workspace's own, scored "
            "by how the words of their names, descriptions and tags match the task, best first. Optionally narrow "
            "to a category (task_type). Gives each skill's id, name, a confidence and why it matched."
        ),
        category="skills",
        parameters={
            "type": "object",
            "properties": {
                "task_description": {"type": "string", "minLength": 1, "maxLength": 4000,
                                     "description": "The task, in words."},
                "task_type": {"type": "string", "maxLength": 100,
                              "description": "Only skills of this category."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5,
                          "description": "Skills to give, 1 to 20 (default 5)."},
            },
            "required": ["task_description"],
        },
        permission_level="read",
        tags=["skills", "recommend", "match", "task"],
        examples=["which skills would help with a security review?", "recommend skills for writing release notes",
                  "what skill fits this task?"],
    ))


__all__ = ["register_skill_read_actions"]
