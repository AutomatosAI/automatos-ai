"""
Action Capability Filter
========================

Decides, before a Composio action runs, whether it fits what the person asked for.
Uses locally-stored capability metadata (no API calls at runtime).

Design Principles:
- The check is deterministic and fast (local DB lookup)
- Destructive actions are refused unless explicitly requested
- Every check uses pre-classified metadata from sync time
"""

import logging
from typing import List
from sqlalchemy.orm import Session
from sqlalchemy import select

from ..capabilities.taxonomy import (
    get_capabilities_for_intent,
    intent_is_destructive,
)
from ..capabilities.models import ComposioActionMetadata
from ..capabilities.intent_match import intent_allows

logger = logging.getLogger(__name__)


class ActionCapabilityFilter:
    """
    Checks one Composio action against an intent, from the stored capability metadata.

    This class provides:
    - Intent-to-capability extraction
    - The eligibility check made at execution time (local DB, no API calls)
    - Refusal of a destructive action the intent did not ask for
    """

    def __init__(self, db: Session):
        """
        Initialize the filter.

        Args:
            db: SQLAlchemy session
        """
        self.db = db

    def _intent_to_capabilities(self, intent: str) -> List[str]:
        """
        Map user intent to capability tags: the taxonomy's one reading
        (``get_capabilities_for_intent``, which also reads 'email' as the verb, F459).
        """
        return get_capabilities_for_intent(intent)

    def check_action_eligibility(
        self,
        action_id: str,
        intent: str,
        allow_destructive: bool = False
    ) -> tuple[bool, str]:
        """
        Check if a specific action is eligible for an intent.

        This is called at EXECUTION time as a second validation gate
        (per GPT-5.2 recommendation: enforce at both selection AND execution).

        Args:
            action_id: The action to validate
            intent: The original user intent
            allow_destructive: Whether destructive actions are allowed

        Returns:
            (eligible, reason) tuple
        """
        # Get action metadata
        metadata = self.db.execute(
            select(ComposioActionMetadata)
            .where(ComposioActionMetadata.action_id == action_id)
        ).scalar_one_or_none()

        if not metadata:
            return self._unclassified_verdict(action_id, intent, allow_destructive)

        # Extract capabilities from intent
        required_caps = self._intent_to_capabilities(intent)

        # Check capability alignment. F428 (night 15): a read meets any intent, and a draft
        # action is one whatever the sync stored (capabilities/intent_match.py).
        if not intent_allows(action_id, metadata.capabilities, required_caps):
            return False, (
                f"Action capabilities {list(metadata.capabilities or [])} "
                f"don't match intent capabilities {required_caps}"
            )

        # Check destructive action safeguards (shared destructive-intent heuristic)
        if metadata.destructive and not allow_destructive:
            if not intent_is_destructive(intent):
                return False, "Destructive action not allowed for non-destructive intent"

        return True, "Action is eligible"

    def _unclassified_verdict(
        self,
        action_id: str,
        intent: str,
        allow_destructive: bool,
    ) -> tuple[bool, str]:
        """PRD-177 S3 (F018): the metadata table has no row for this action.

        An empty table (sync not yet run) cannot classify: fail CLOSED for a
        destructive intent so an unclassified action is never silently permitted
        to do damage; still allow a clearly non-destructive intent so a cold start
        is not bricked. A row missing from a synced table is an unknown action.
        """
        total = self.db.execute(
            select(ComposioActionMetadata.action_id).limit(1)
        ).first()
        if total:
            return False, f"Unknown action: {action_id}"

        from config import config

        fail_closed = bool(getattr(config, "COMPOSIO_DESTRUCTIVE_FAIL_CLOSED", True))
        if fail_closed and not allow_destructive and intent_is_destructive(intent):
            logger.warning(
                "Action metadata empty and intent reads destructive — "
                "failing CLOSED (requires confirmation): %s", action_id
            )
            return False, (
                "Action metadata not yet synced and the request looks "
                "destructive — confirmation required before running."
            )
        logger.info("Action metadata table empty (sync not run), allowing non-destructive: %s", action_id)
        return True, "Metadata not yet synced (non-destructive, allowing)"

# Factory function
def get_action_capability_filter(db: Session) -> ActionCapabilityFilter:
    """Get an ActionCapabilityFilter instance."""
    return ActionCapabilityFilter(db)
