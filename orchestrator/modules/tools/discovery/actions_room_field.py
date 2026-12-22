"""PRD-289 Wave 3 (§5.8, US-302) — a room's summary: ``platform_room_summary``.

An agent in a room asked to summarise it replies with the summary, and keeps it with this action as an entry of
kind ``summary`` in the room's shared field (``handlers_room_field.room_summary``), the room taken from the
turn's mark. Any member agent can, not only Auto.

It is offered only in a room's turn on an install that keeps fields (``available``: F078, never offered where it
can only fail) and refused on any other turn. It is a write, kept to the room's field
(``room_reads.KEPT_IN_THE_ROOMS_FIELD``) and on the hierarchy gate's allow list (it writes only the room's own
field). It is ``promoted`` so a room's turn can reach it whatever the ranker picked. It carries no ``examples``
(``tests/test_prd232_us005_utterance_corpus.py`` requires each in the utterance corpus).

The limit is said in words, since not every provider reads ``maxLength``; the handler enforces it.
"""

from config import config

from .action_registry import ActionDefinition, ActionRegistry
from .handlers_room_field import offered_in_a_room


def register_room_field_actions(registry: ActionRegistry) -> None:
    """Register ``platform_room_summary`` (PRD-289 W3, US-302)."""
    registry.register(ActionDefinition(
        name="platform_room_summary",
        description=(
            "Keep a summary of this room in the room's shared field, so the agents here can find it later. Use it "
            "when someone in the room asks you to summarise the room or the conversation: write the summary as "
            "your reply, then call this with the same summary. It keeps it for this room only."
        ),
        category="field",
        parameters={
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": (
                        "The summary you just wrote in your reply: what was decided, what is open and who is doing "
                        f"what. At most {config.ROOM_FIELD_ENTRY_MAX_CHARS} characters."
                    ),
                },
            },
            "required": ["summary"],
        },
        permission_level="write",
        requires_confirmation=False,
        promoted=True,
        available=offered_in_a_room,
        tags=["room", "summary", "field", "shared-context", "conversation"],
    ))
