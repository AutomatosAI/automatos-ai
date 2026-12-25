"""
Composio Action Sync Service
============================

Syncs Composio actions and classifies them for capability-based filtering.

Runs on:
- App enable: When a workspace enables a new Composio app
- Daily refresh: Cron job to detect new/changed actions
- Manual trigger: Admin can force re-sync

Design Principles:
- Classify once at sync time, use forever at runtime
- Preserve manual overrides (never overwrite)
- Hash-based change detection (only re-classify changed actions)
- Batch processing to reduce API calls
"""

import asyncio
import hashlib
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple
from sqlalchemy.orm import Session
from sqlalchemy import select

from ..capabilities.classifier import ActionClassifier
from ..capabilities.models import ComposioActionMetadata

logger = logging.getLogger(__name__)


def check_action_metadata_populated(db: Session) -> tuple[bool, str]:
    """Fail-LOUD assertion for the destructive-gate feeder (PRD-194 S6, P2-13).

    ``composio_action_metadata`` backs the destructive-action gate (F018).
    Its feeder was a silent no-op for months — a hardcoded app list plus an
    ``await`` on a synchronous client method meant the daily 04:00 sync
    never wrote a row, and nothing noticed. This check makes that state
    LOUD: **connected apps with an EMPTY metadata table is a failure**, not
    a quiet degrade to the 8-keyword intent heuristic.

    Returns ``(ok, detail)``. ok when there are no active connections
    (cold start — nothing to classify) or when at least one metadata row
    exists. Callers log ``detail`` at ERROR when not ok; the gate reader's
    fail-closed keyword floor (action_capability_filter) stays in place
    either way.
    """
    from core.models.composio import ComposioConnection

    connected = db.execute(
        select(ComposioConnection.id)
        .where(ComposioConnection.status == "active")
        .limit(1)
    ).first()
    if not connected:
        return True, "no active Composio connections — nothing to classify"

    row = db.execute(select(ComposioActionMetadata.action_id).limit(1)).first()
    if row:
        return True, "composio_action_metadata populated for connected apps"
    return False, (
        "connected Composio apps exist but composio_action_metadata is EMPTY — "
        "the destructive gate (F018) is running blind on the keyword heuristic "
        "and the action sync is a silent no-op (P2-13 §1.4.a)"
    )


@dataclass
class SyncResult:
    """Result of syncing an app's actions."""
    app_id: str
    total_actions: int
    classified: int
    skipped: int
    errors: int
    duration_ms: float


@dataclass
class ComposioAction:
    """Represents a Composio action for classification."""
    id: str
    name: str
    description: Optional[str]
    parameters: Optional[Dict[str, Any]]
    app_id: str


class ComposioActionSyncService:
    """
    Syncs Composio actions and classifies them by patterns.

    This service is responsible for:
    1. Fetching actions from Composio API
    2. Detecting changes via content hashing
    3. Classifying new/changed actions
    4. Storing metadata in local database
    5. Preserving manual overrides
    """

    def __init__(
        self,
        db: Session,
        composio_client=None,
        batch_size: int = 10,
        session_factory: Optional[Callable[[], Session]] = None,
    ):
        """
        Initialize the sync service.

        Args:
            db: SQLAlchemy session
            composio_client: Composio SDK client
            batch_size: Number of actions to save per commit
            session_factory: Opens the session an app's actions are compared and saved
                on, in a worker thread (default: ``SessionLocal``)
        """
        self.db = db
        self.composio_client = composio_client
        self.classifier = ActionClassifier()
        self.batch_size = batch_size
        self._session_factory = session_factory

    async def sync_app(
        self,
        app_id: str,
        force: bool = False
    ) -> SyncResult:
        """
        Sync all actions for a Composio app.

        Args:
            app_id: The Composio app identifier (e.g., "slack", "github")
            force: Force re-classification even if action hasn't changed

        Returns:
            SyncResult with statistics
        """
        start_time = datetime.utcnow()
        try:
            actions = await self._fetch_app_actions(app_id)
            logger.info(f"Fetched {len(actions)} actions for app {app_id}")
            # The comparison reads and writes the database for every action of the app, so
            # it runs in a thread: on the event loop it would hold up every request.
            classified, skipped, errors = await asyncio.to_thread(self._classify_changed, actions, force)
        except Exception:
            logger.exception(f"Failed to sync app {app_id}")
            raise

        duration_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
        logger.info(
            f"Sync complete for {app_id}: {classified} classified, {skipped} skipped, "
            f"{errors} errors in {duration_ms:.0f}ms"
        )
        return SyncResult(
            app_id=app_id,
            total_actions=len(actions),
            classified=classified,
            skipped=skipped,
            errors=errors,
            duration_ms=duration_ms,
        )

    def _new_session(self) -> Session:
        """A session of its own for the worker thread: ``self.db`` belongs to the event loop's side."""
        if self._session_factory is not None:
            return self._session_factory()
        from core.database.database import SessionLocal

        return SessionLocal()

    def _classify_changed(self, actions: List[ComposioAction], force: bool) -> Tuple[int, int, int]:
        """Classify and save the actions that are new or changed: (classified, skipped, errors).
        Blocking: run it in a thread."""
        by_id = {action.id: action for action in actions}  # an action listed twice is saved once
        classified = skipped = errors = 0
        with self._new_session() as db:
            db.expire_on_commit = False  # or each row is read again, one by one, after a batch's commit
            stored = {
                row.action_id: row for row in db.execute(
                    select(ComposioActionMetadata).where(ComposioActionMetadata.action_id.in_(list(by_id)))
                ).scalars()
            }
            for action_id, action in by_id.items():
                existing = stored.get(action_id)
                if not self._should_classify(action, existing, force):
                    skipped += 1
                    continue
                try:
                    self._classify_and_save(db, action, existing)
                except Exception:
                    logger.exception(f"Failed to classify {action_id}")
                    errors += 1
                    continue
                classified += 1
                if classified % self.batch_size == 0:
                    db.commit()
            db.commit()
        return classified, skipped, errors

    async def sync_all_enabled_apps(self) -> List[SyncResult]:
        """
        Sync all apps that any workspace has enabled.

        Returns:
            List of SyncResult for each app
        """
        results = []

        # Get distinct app IDs from enabled tools
        enabled_apps = await self._get_all_enabled_apps()
        logger.info(f"Found {len(enabled_apps)} enabled apps to sync")

        for app_id in enabled_apps:
            try:
                result = await self.sync_app(app_id)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to sync {app_id}: {e}")
                results.append(SyncResult(
                    app_id=app_id,
                    total_actions=0,
                    classified=0,
                    skipped=0,
                    errors=1,
                    duration_ms=0
                ))

        return results

    async def _fetch_app_actions(self, app_id: str) -> List[ComposioAction]:
        """Fetch all actions for an app from Composio."""

        if not self.composio_client:
            logger.warning("No Composio client configured, returning empty list")
            return []

        try:
            # get_app_actions is a synchronous `def` (core/composio/client.py)
            # and every other call site calls it synchronously. Awaiting it
            # directly raised TypeError for EVERY app — swallowed as a failed
            # SyncResult, so the daily sync wrote nothing for months (P2-13
            # §1.4.a). Offload to a thread — the in-tree idiom for sync
            # Composio calls (see core/composio/tool_executor.py) — rather
            # than forking the client into a fake-async method.
            raw_actions = await asyncio.to_thread(
                self.composio_client.get_app_actions, app_id
            )

            actions = []
            for raw in raw_actions:
                action = ComposioAction(
                    id=raw.get("name") or raw.get("id"),
                    name=raw.get("display_name") or raw.get("name"),
                    description=raw.get("description"),
                    parameters=raw.get("parameters"),
                    app_id=app_id
                )
                actions.append(action)

            return actions

        except Exception as e:
            logger.error(f"Failed to fetch actions for {app_id}: {e}")
            raise

    def _should_classify(
        self, action: ComposioAction, existing: Optional[ComposioActionMetadata], force: bool,
    ) -> bool:
        """Whether an action is new or changed. A manual override is kept unless forced."""
        if existing is None or force:
            return True
        return not existing.manually_overridden and existing.composio_hash != self._hash_action(action)

    def _classify_and_save(
        self, db: Session, action: ComposioAction, existing: Optional[ComposioActionMetadata],
    ) -> None:
        """Classify an action and write the result to its row, a new one when it has none."""
        classification = self.classifier.classify(
            action_id=action.id,
            description=action.description,
            parameters=action.parameters
        )
        now = datetime.utcnow()
        values = {
            "action_name_normalized": classification.normalized_name,
            "capabilities": classification.capabilities,
            "intent_keywords": classification.intent_keywords,
            "risk_level": classification.risk_level,
            "destructive": classification.destructive,
            "requires_confirmation": classification.requires_confirmation,
            "required_params": classification.required_params,
            "optional_params": classification.optional_params,
            "description_short": classification.short_description,
            "description_original": action.description,
            "classification_method": classification.method,
            "classification_confidence": classification.confidence,
            "classification_model": classification.model,
            "composio_hash": self._hash_action(action),
            "synced_at": now,
            "classified_at": now,
        }
        if existing is None:
            db.add(ComposioActionMetadata(app_id=action.app_id, action_id=action.id, **values))
            return
        for column, value in values.items():
            setattr(existing, column, value)

    def _hash_action(self, action: ComposioAction) -> str:
        """Generate a hash of action content for change detection."""

        content = f"{action.id}|{action.description}|{action.parameters}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    async def _get_all_enabled_apps(self) -> List[str]:
        """Distinct app names with an ACTIVE Composio connection anywhere.

        P2-13 (PRD-194 S6): replaces a hardcoded 8-app placeholder that made
        the daily sync classify apps nobody had connected — and none of the
        apps they actually had. ``composio_connections.app_name`` (stored
        uppercase, matching how ``get_app_actions`` is called everywhere
        else) is the ground truth the destructive gate needs classified.
        """
        from core.models.composio import ComposioConnection

        rows = self.db.execute(
            select(ComposioConnection.app_name)
            .where(ComposioConnection.status == "active")
            .distinct()
        ).all()
        return sorted({str(r[0]) for r in rows if r and r[0]})
