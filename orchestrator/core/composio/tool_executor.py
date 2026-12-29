"""
Composio Tool Executor (PRD-36)
===============================

Executes Composio actions with proper access validation.

This executor:
- Validates agent has permission for the action
- Resolves entity from workspace
- Executes action via Composio SDK
- Formats response for unified executor
"""

import asyncio
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List, Sequence
from uuid import UUID
import time

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from sqlalchemy import func

from core.composio.client import ComposioClient, get_composio_client
from core.composio.expired_calls import connection_refusal, expiry_checked  # PRD-286 Wave 5
from core.composio.deny_list import composio_action_denial_async, denied_result
from core.composio.post_gate import refused_result
from core.composio.resolved_action import post_action_refusal  # P256-FIX-RVW-3: + the click on a resolved send
from core.composio import upload_spec
from core.composio.file_uploads import remove_temp_files, resolve_file_uploads
from core.composio.room_files import no_workspace_files_in_a_room  # PRD-289 §5.6
from core.database.read_release import release_if_read_only

logger = logging.getLogger(__name__)


class ComposioToolExecutor:
    """
    Executes Composio tools with access validation.
    
    Integrates with the UnifiedToolExecutor to handle all Composio-based
    tool calls. Validates that agents have permission to use specific actions
    before execution.
    
    Usage:
        executor = ComposioToolExecutor(db)
        result = await executor.execute(
            action="github_list_repos",
            params={"per_page": 10},
            agent_id=123,
            workspace_id=workspace_uuid
        )
    """
    
    def __init__(self, db: Session, client: Optional[ComposioClient] = None):
        """
        Initialize tool executor.
        
        Args:
            db: Database session
            client: Optional Composio client (uses singleton if not provided)
        """
        self.db = db
        self._client = client
    
    @property
    def client(self) -> ComposioClient:
        """Get Composio client."""
        if self._client is None:
            self._client = get_composio_client()
        return self._client
    
    def validate_feature_access(
        self,
        agent_id: int,
        action_name: str,
        app_name: Optional[str] = None
    ) -> bool:
        """
        Check if an agent has access to a specific action.
        
        Args:
            agent_id: Agent ID
            action_name: Action to check
            app_name: Optional app name (extracted from action if not provided)
            
        Returns:
            True if agent can use this action
        """
        # Extract app name from action if not provided
        # Actions are typically formatted as: app_action_name (e.g., github_list_repos)
        if not app_name:
            parts = action_name.split("_", 1)
            app_name = parts[0].upper() if parts else None
        
        if not app_name:
            logger.warning(f"Could not determine app for action: {action_name}")
            return False
        
        try:
            from core.models.composio import AgentAppFeature
            
            # Check if there's an explicit disable for this action
            feature = self.db.query(AgentAppFeature).filter(
                AgentAppFeature.agent_id == agent_id,
                AgentAppFeature.app_name == app_name,
                AgentAppFeature.action_name == action_name
            ).first()
            
            if feature:
                return feature.enabled
            
            # Check if there's ANY feature config for this app
            # If no explicit config, allow by default (opt-out model)
            app_features = self.db.query(AgentAppFeature).filter(
                AgentAppFeature.agent_id == agent_id,
                AgentAppFeature.app_name == app_name
            ).count()
            
            # If app has no features configured, allow all (not yet set up)
            if app_features == 0:
                return True
            
            # If app has features but this action isn't in the list, 
            # it means it wasn't enabled
            return False
            
        except Exception as e:
            logger.error(f"Error checking feature access: {e}")
            # Default to allow if we can't check (fail open for now)
            return True
    
    def get_entity_for_workspace(self, workspace_id: UUID) -> Dict[str, Any]:
        """
        Get or create Composio entity for a workspace.
        
        Args:
            workspace_id: Workspace UUID
            
        Returns:
            Entity data with composio_entity_id
        """
        from core.composio.entity_manager import EntityManager
        
        manager = EntityManager(self.db)
        return manager.get_or_create_entity(workspace_id)

    async def _resolve_file_uploads(
        self,
        action: str,
        params: Dict[str, Any],
        workspace_id: UUID,
    ) -> tuple[Dict[str, Any], list[Path]]:
        """Delegate to the module-level resolve_file_uploads(), unless the call
        carries its own upload spec (execute_with_uploads, PRD-251 D8)."""
        if upload_spec.is_publisher_call():
            return params, []
        return await resolve_file_uploads(action, params, workspace_id)

    @staticmethod
    def _refused(denial: str, action: str, start_time: float) -> Dict[str, Any]:
        """The Composio deny list's refusal (PRD-251 D16) in execute()'s result shape."""
        return {
            **denied_result(denial),
            "action": action,
            "execution_time_ms": int((time.time() - start_time) * 1000),
        }

    @staticmethod
    def _post_refused(refusal: str, action: str, start_time: float) -> Dict[str, Any]:
        """The Socials post gate's refusal (PRD-251 D14b) in execute()'s result shape."""
        return {
            **refused_result(refusal),
            "action": action,
            "execution_time_ms": int((time.time() - start_time) * 1000),
        }

    async def execute_with_uploads(
        self,
        action: str,
        params: Dict[str, Any],
        *,
        agent_id: int,
        workspace_id: UUID,
        app_name: str,
        upload_params: Sequence[str] = (),
        way_through: Optional[object] = None,
    ) -> Dict[str, Any]:
        """Run ``action`` for the platform with the call's own upload spec (PRD-251
        D8): the deny list, the post gate, the files, then :meth:`execute`
        (``core/composio/upload_spec.py``, :func:`~core.composio.upload_spec.execute_with_uploads`)."""
        return await upload_spec.execute_with_uploads(
            self, action, params, agent_id=agent_id, workspace_id=workspace_id,
            app_name=app_name, upload_params=upload_params, way_through=way_through,
        )

    @staticmethod
    def _policy_error_result(
        error: str, error_type: str, action_upper: str, start_time: float,
    ) -> Dict[str, Any]:
        return {
            "success": False,
            "error": error,
            "error_type": error_type,
            "data": None,
            "action": action_upper,
            "execution_time_ms": int((time.time() - start_time) * 1000),
        }

    def _lookup_execution_connection(
        self,
        entity: Dict[str, Any],
        app_name: str,
        action_upper: str,
        connection_alias: Optional[str],
        start_time: float,
    ) -> tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        from core.composio.entity_manager import EntityManager

        em = EntityManager(self.db)
        try:
            chosen = em.resolve_execution_connection(
                entity["id"], app_name, alias=connection_alias, action_name=action_upper,
            )
        except SQLAlchemyError as db_err:
            logger.exception("DB error resolving connection policy for %s: %s", app_name, db_err)
            return None, self._policy_error_result(
                f"Could not verify connection scope policy for '{app_name}'; refusing action.",
                "connection_policy_unavailable", action_upper, start_time,
            )
        except AttributeError as stub_err:
            logger.debug("Stub DB could not resolve connected_account_id for %s: %s", app_name, stub_err)
            return None, None
        if chosen is None and connection_alias:
            return None, self._policy_error_result(
                f"No active '{app_name}' connection found for alias '{connection_alias}'.",
                "connection_alias_not_found", action_upper, start_time,
            )
        return chosen, None

    def _resolve_and_authorize_connection(
        self,
        entity: Dict[str, Any],
        workspace_id: UUID,
        app_name: Optional[str],
        action_upper: str,
        *,
        agent_id: int,
        connection_alias: Optional[str],
        alias_from_llm: bool,
        approval_context: Optional[Dict[str, Any]],
        agent_context: Optional[Dict[str, Any]],
        way_through: Optional[object],
        start_time: float,
    ) -> tuple[Optional[str], Optional[Dict[str, Any]]]:
        """Resolve ``connected_account_id`` for ``(entity, app, alias)`` and enforce Track D scope-tier policy."""
        if entity.get("id") is None or not app_name:
            return None, None
        from core.composio.scope_tiers import check_connection_execution_policy

        chosen, lookup_err = self._lookup_execution_connection(
            entity, app_name, action_upper, connection_alias, start_time,
        )
        if lookup_err is not None or chosen is None:
            return None, lookup_err
        refusal = check_connection_execution_policy(
            self.db,
            workspace_id,
            chosen,
            app_name=app_name,
            action_name=action_upper,
            explicit_alias=connection_alias,
            alias_from_llm=alias_from_llm,
            agent_id=agent_id,
            approval_context=approval_context,
            agent_context=agent_context,
            way_through=way_through,
        )
        if refusal is not None:
            return None, {
                **refusal, "data": None, "action": action_upper,
                "execution_time_ms": int((time.time() - start_time) * 1000),
            }
        return (str(chosen.get("connection_id") or "").strip() or None), None

    @no_workspace_files_in_a_room  # PRD-289 §5.6: in a room, no file from the workspace's volume
    async def execute(
        self,
        action: str,
        params: Dict[str, Any],
        agent_id: int,
        workspace_id: UUID,
        app_name: Optional[str] = None,
        skip_validation: bool = False,
        *,
        way_through: Optional[object] = None,
        connection_alias: Optional[str] = None,
        approval_context: Optional[Dict[str, Any]] = None,
        agent_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Execute a Composio action.

        Args:
            action: Action name (e.g., "github_list_repos")
            params: Action parameters
            agent_id: Agent ID for access validation
            workspace_id: Workspace UUID for entity resolution
            skip_validation: Skip access validation (use carefully)
            way_through: The Socials post gate's way through (PRD-251 D14b,
                core/composio/post_gate.py). Only the platform's own publisher
                passes it (Wave 3), for a post a person approved; no agent path
                does. The Wave 0 deny list applies whatever it says.

        Returns:
            Execution result in standard format
        """
        start_time = time.time()

        from core.composio.gate import composio_disabled_reason

        disabled_reason = composio_disabled_reason()
        if disabled_reason is not None:
            return {
                "success": False,
                "error": disabled_reason,
                "action": str(action or "").strip(),
            }

        # Normalize action and derive app name
        action = str(action or "").strip()
        if not action:
            return {
                "success": False,
                "error": "Missing required Composio action name",
                "error_type": "invalid_parameters",
                "data": None,
                "execution_time_ms": int((time.time() - start_time) * 1000),
            }

        action_upper = action.upper()

        # PRD-251 S0.6 (D16): the platform deny list, first — before access
        # validation, file uploads, the LinkedIn workaround or any network call,
        # and whatever the policy plane mode or the capability classifier says.
        denial = await composio_action_denial_async(action_upper)
        if denial:
            return self._refused(denial, action_upper, start_time)
        # PRD-251 S3.5 (D14b): with Socials on, an agent drafts a post and a person
        # approves it; no agent publishes one directly. After the deny list, which
        # always wins.
        refusal = await post_action_refusal(action_upper, workspace_id, way_through=way_through)
        if refusal:
            return self._post_refused(refusal, action_upper, start_time)
        requested_action = action_upper

        # Prefer explicit app_name passed from composio_execute() call;
        # then try ComposioActionCache (handles multi-word apps like COMPOSIO_SEARCH);
        # last resort: split on first underscore.
        app_name = (str(app_name).strip().upper() if app_name else None)
        if not app_name:
            # Look up in cache — this is the reliable source for app_name
            try:
                from core.models.composio_cache import ComposioActionCache
                cached = (
                    self.db.query(ComposioActionCache.app_name)
                    .filter(func.upper(ComposioActionCache.action_name) == action_upper)
                    .first()
                )
                if cached:
                    app_name = cached.app_name.upper()
            except Exception:
                pass  # Fall through to split heuristic
        if not app_name:
            app_name = action_upper.split("_", 1)[0].strip() if "_" in action_upper else None
        if not app_name:
            return {
                "success": False,
                "error": (
                    f"Invalid Composio action '{action}'. "
                    "Provide `app_name` (e.g. 'SLACK') or use a mapped action name formatted like 'APP_ACTION' "
                    "(for example: 'GMAIL_FETCH_EMAILS' or 'SLACK_SEND_MESSAGE')."
                ),
                "error_type": "invalid_parameters",
                "data": None,
                "execution_time_ms": int((time.time() - start_time) * 1000),
            }

        # ------------------------------------------------------------------
        # Hard requirements (per your rules):
        # - The app must be assigned to the agent (agent_app_assignments)
        # - The app must be connected for the workspace (composio_connections)
        # - The action must be mapped in composio_actions_cache (no "discover" calls)
        # When skip_validation=True (admin/system calls like bug reports), skip all checks.
        # ------------------------------------------------------------------
        used_inherited_app = False
        if not skip_validation:
            try:
                from core.models.composio_cache import AgentAppAssignment, ComposioActionCache
                from core.composio.entity_manager import EntityManager

                # Assigned?
                assigned = (
                    self.db.query(AgentAppAssignment)
                    .filter(
                        AgentAppAssignment.agent_id == agent_id,
                        AgentAppAssignment.app_name == app_name,
                        AgentAppAssignment.app_type == "EXTERNAL",
                        AgentAppAssignment.is_active == True,  # noqa: E712
                    )
                    .first()
                )
                if not assigned:
                    # Inheritance fallback: an agent with NO assignment rows at all
                    # inherits workspace-connected apps — the one rule discovery
                    # uses too (core.composio.agent_apps), so an agent that can SEE
                    # an app can EXECUTE it and one that cannot, cannot. F040: an
                    # agent whose apps are all switched off inherits nothing.
                    from core.composio.agent_apps import inherits_workspace_apps, switched_off

                    if switched_off(self.db, agent_id, app_name, workspace_id=workspace_id):
                        return {
                            "success": False,
                            "error": (
                                f"'{app_name}' is switched off for agent {agent_id}. Switch it back on "
                                "in the agent's apps before using it."
                            ),
                            "error_type": "composio_app_switched_off",
                            "data": None,
                            "execution_time_ms": int((time.time() - start_time) * 1000),
                        }
                    if not inherits_workspace_apps(self.db, agent_id, workspace_id=workspace_id):
                        return {
                            "success": False,
                            "error": f"'{app_name}' is not assigned to agent {agent_id}. Assign it to this agent before using it.",
                            "error_type": "composio_not_assigned",
                            "data": None,
                            "execution_time_ms": int((time.time() - start_time) * 1000),
                        }
                    used_inherited_app = True
                    logger.info(
                        "[ComposioToolExecutor] Agent %s has no app assignments — "
                        "inheriting workspace-connected apps for %s",
                        agent_id, app_name,
                    )

                # Connected?
                manager = EntityManager(self.db)
                connected_apps = {a.upper().strip() for a in manager.get_connected_apps(workspace_id)}
                if app_name not in connected_apps:  # PRD-286 W5: an expired sign-in is said as such
                    return {**connection_refusal(self.db, workspace_id, app_name, agent_id), "data": None,
                            "execution_time_ms": int((time.time() - start_time) * 1000)}

                # Mapped action?
                # Normalize incoming action so we can match either action_name or action_slug.
                raw_action = str(action).strip()
                action_lower = raw_action.lower()
                action_lower_snake = action_lower.replace("-", "_")
                action_lower_slug = action_lower.replace("_", "-")

                mapped = (
                    self.db.query(ComposioActionCache)
                    .filter(
                        ComposioActionCache.app_name == app_name,
                        (
                            (func.lower(ComposioActionCache.action_name).in_([action_lower, action_lower_snake]))
                            | (func.lower(ComposioActionCache.action_slug).in_([action_lower, action_lower_slug]))
                        ),
                    )
                    .first()
                )
                if not mapped:
                    # Helpful error: tell the user whether cache is empty and suggest safe alternatives.
                    total_for_app = (
                        self.db.query(func.count(ComposioActionCache.id))
                        .filter(ComposioActionCache.app_name == app_name)
                        .scalar()
                        or 0
                    )

                    # PRD-318 US-101: a near miss of a switched-off action is refused, not sent to the runner-up.
                    from core.composio.action_match import nearest_action
                    from core.composio.workspace_action_switches import disabled_actions_for_app, disabled_refusal

                    match = nearest_action(
                        self.db, app_name, raw_action, disabled_actions_for_app(self.db, workspace_id, app_name),
                    )
                    if match.switched_off:
                        return {
                            **disabled_refusal(app_name, match.switched_off.name),
                            "data": None,
                            "execution_time_ms": int((time.time() - start_time) * 1000),
                        }
                    suggestions = match.suggestions

                    examples_clause = ""
                    if suggestions:
                        examples = ", ".join(s.get("action") for s in suggestions[:8] if s.get("action"))
                        if examples:
                            examples_clause = f" Examples of mapped actions: {examples}"

                    if match.run:
                        auto_selected_action = match.run.name
                        logger.info(
                            f"[composio_exec] Auto-mapped '{raw_action}' → '{auto_selected_action}' "
                            f"(overlap={match.run.overlap}, ratio={match.run.ratio:.2f})"
                        )
                        action_upper = auto_selected_action.upper()
                        # Re-query to get the mapped record for downstream use
                        mapped = (
                            self.db.query(ComposioActionCache)
                            .filter(
                                ComposioActionCache.app_name == app_name,
                                func.lower(ComposioActionCache.action_name) == auto_selected_action.lower(),
                            )
                            .first()
                        )
                        if not mapped:
                            return {
                                "success": False,
                                "error": f"Auto-mapped action '{auto_selected_action}' could not be resolved from cache for {app_name}.",
                                "error_type": "composio_action_not_mapped",
                                "data": None,
                                "execution_time_ms": int((time.time() - start_time) * 1000),
                            }
                    else:
                        return {
                            "success": False,
                            "error": (
                                f"Action '{raw_action}' is not mapped in composio_actions_cache for {app_name}. "
                                + (
                                    "The cache appears empty for this app. Run the cache sync."
                                    if total_for_app == 0
                                    else (
                                        "Use one of the suggested safe actions instead."
                                        if suggestions
                                        else "No safe suggestions found in cache; run the cache sync."
                                    )
                                )
                                + examples_clause
                            ),
                            "error_type": "composio_action_not_mapped",
                            "data": {
                                "app_name": app_name,
                                "requested_action": raw_action,
                                "suggested_actions": suggestions,
                            },
                            "execution_time_ms": int((time.time() - start_time) * 1000),
                        }

                # Normalize to canonical action_name
                original_action = str(mapped.action_name or action_upper).upper()
                action_upper = original_action

                # If action_name is a display name (no app prefix), reconstruct proper API format
                # e.g., "FETCH EMAILS" + app "GMAIL" → "GMAIL_FETCH_EMAILS"
                if app_name and not action_upper.startswith(f"{app_name}_"):
                    reconstructed = f"{app_name}_{action_upper.replace(' ', '_')}"
                    logger.info(f"Reconstructed Composio action: '{original_action}' -> '{reconstructed}'")
                    action_upper = reconstructed
            except Exception as exc:
                return {
                    "success": False,
                    "error": f"Failed to validate Composio prerequisites: {exc}",
                    "error_type": "composio_action_not_allowed",
                    "data": None,
                    "execution_time_ms": int((time.time() - start_time) * 1000),
                }

            # Validate access — check both original and reconstructed action names
            has_access = self.validate_feature_access(agent_id, action_upper, app_name=app_name)
            if not has_access and original_action != action_upper:
                has_access = self.validate_feature_access(agent_id, original_action, app_name=app_name)
            if not has_access:
                return {
                    "success": False,
                    "error": f"Agent {agent_id} does not have access to action: {action_upper}",
                    "error_type": "composio_action_not_allowed",
                    "data": None,
                    "execution_time_ms": int((time.time() - start_time) * 1000)
                }

            # PRD-318 US-101 (D10): workspace-level app action switches. Checked right
            # after agent access (outside validate_feature_access) and fail-closed on
            # read errors. Platform jobs pass skip_validation=True and are unaffected.
            from core.composio.workspace_action_switches import (
                ACTION_DISABLED_ERROR_TYPE,
                disabled_actions_for_app,
                disabled_refusal,
                is_action_disabled,
            )

            try:
                disabled_actions = disabled_actions_for_app(self.db, workspace_id, app_name)
            except Exception:  # noqa: BLE001 — fail closed whenever workspace switches cannot be read
                logger.exception(
                    "[ComposioToolExecutor] Failed to read workspace disabled_actions; refusing action",
                )
                return {
                    "success": False,
                    "error": (
                        f"Could not read workspace action switches for {app_name}; "
                        "refusing action until the switches can be verified."
                    ),
                    "error_type": ACTION_DISABLED_ERROR_TYPE,
                    "data": None,
                    "execution_time_ms": int((time.time() - start_time) * 1000),
                }
            if is_action_disabled(disabled_actions, app_name, requested_action, original_action, action_upper):
                return {
                    **disabled_refusal(app_name, action_upper),
                    "data": None,
                    "execution_time_ms": int((time.time() - start_time) * 1000),
                }

        # PRD-251 S0.6 (D16): validation may have resolved the requested name onto
        # another action (an unprefixed or slug-form match, the auto-map, a
        # display-name rebuild). The list holds the action that runs — checked
        # again before the entity lookup, file uploads, the LinkedIn workaround
        # (which never passes through the checked client) and the SDK. So is the
        # Socials post gate's (S3.5, D14b), after it.
        if action_upper != requested_action:
            denial = await composio_action_denial_async(action_upper)
            if denial:
                return self._refused(denial, action_upper, start_time)
            refusal = await post_action_refusal(action_upper, workspace_id, way_through=way_through)
            if refusal:
                return self._post_refused(refusal, action_upper, start_time)

        # Get entity
        try:
            entity = self.get_entity_for_workspace(workspace_id)
        except Exception as e:
            logger.error(f"Failed to get entity for workspace {workspace_id}: {e}")
            return {
                "success": False,
                "error": f"Failed to resolve workspace entity: {str(e)}",
                "data": None,
                "execution_time_ms": int((time.time() - start_time) * 1000)
            }
        
        composio_entity_id = entity.get("composio_entity_id")
        if not composio_entity_id:
            return {
                "success": False,
                "error": "No Composio entity ID found for workspace",
                "data": None,
                "execution_time_ms": int((time.time() - start_time) * 1000)
            }
        
        alias_from_llm = False
        if isinstance(params, dict):
            params = dict(params)
            raw_alias = params.pop("_connection_alias", None)
            if connection_alias is None and isinstance(raw_alias, str) and raw_alias.strip():
                connection_alias = raw_alias.strip()
                alias_from_llm = True
            # Never trust authorization or delegation context injected via untrusted LLM params;
            # strip any spoofed keys so they neither influence policy nor leak to Composio.
            params.pop("_approval_context", None)
            params.pop("_agent_context", None)
        effective_agent_context = dict(agent_context) if isinstance(agent_context, dict) else {}
        if used_inherited_app:
            effective_agent_context["inherited"] = True
        connected_account_id, tier_refusal = self._resolve_and_authorize_connection(
            entity,
            workspace_id,
            app_name,
            action_upper,
            agent_id=agent_id,
            connection_alias=connection_alias,
            alias_from_llm=alias_from_llm,
            approval_context=approval_context,
            agent_context=effective_agent_context or None,
            way_through=way_through,
            start_time=start_time,
        )
        if tier_refusal is not None:
            return tier_refusal

        # Every check has run: the uploads and the app's answer are waited for holding no connection.
        release_if_read_only(self.db)

        # Resolve workspace file paths to binary uploads for actions that need them
        temp_files: list[Path] = []
        try:
            params, temp_files = await self._resolve_file_uploads(
                action=action_upper, params=params, workspace_id=workspace_id,
            )
        except upload_spec.FileUploadFailed as exc:
            return {
                "success": False,
                "error": str(exc),
                "error_type": upload_spec.ERROR_TYPE_FILE_UPLOAD,
                "data": None,
                "action": action_upper,
                "execution_time_ms": int((time.time() - start_time) * 1000),
            }

        # --- LinkedIn image posts bypass Composio (direct API) ---
        # Composio cannot upload images to LinkedIn (issues #3094, #3113, #3231).
        # Remove when Composio ships a working image post action.
        if action_upper == "LINKEDIN_CREATE_LINKED_IN_POST":
            from core.composio.linkedin_image_workaround import has_image_params, execute_linkedin_image_post
            if has_image_params(params):
                if connection_alias and connection_alias.strip().lower() != "default":
                    remove_temp_files(temp_files)
                    return self._policy_error_result(
                        f"LinkedIn image posts do not yet support non-default connection alias '{connection_alias}'.",
                        "linkedin_image_alias_unsupported", action_upper, start_time,
                    )
                logger.info("[LinkedIn] Intercepting %s with images", action_upper)
                try:
                    result = await execute_linkedin_image_post(
                        params=params,
                        workspace_id=workspace_id,
                        entity_id=composio_entity_id,
                        composio_client=self.client,
                    )
                except Exception as li_exc:
                    logger.error("[LinkedIn] Exception: %s", li_exc, exc_info=True)
                    result = {"success": False, "data": None, "error": str(li_exc)}
                remove_temp_files(temp_files)
                execution_time = int((time.time() - start_time) * 1000)
                return {
                    **result,
                    "execution_time_ms": execution_time,
                    "action": action_upper,
                    "app": app_name,
                }

        # Execute via Composio
        try:
            # PRD-161 S4: the Composio SDK call is blocking; off-load it to a
            # worker thread so one slow tool call can't stall the event loop —
            # and therefore can't stall other in-flight board-task claims/runs.
            exec_kwargs: Dict[str, Any] = {
                "action": action_upper,
                "params": params,
                "entity_id": composio_entity_id,
            }
            if connected_account_id:
                exec_kwargs["connected_account_id"] = connected_account_id
            result = await asyncio.to_thread(
                self.client.execute_action,
                **exec_kwargs,
            )

            execution_time = int((time.time() - start_time) * 1000)

            answer = {"success": result.get("success", False), "data": result.get("data"), "error": result.get("error"),
                      "execution_time_ms": execution_time, "action": action_upper, "entity_id": composio_entity_id}
            return await expiry_checked(answer, workspace_id, app_name, agent_id)  # PRD-286 W5 (US-502)

        except Exception as e:
            error_msg = str(e)
            error_type = None
            missing_dependency = None
            fatal = False

            if "Composio OpenAI SDK not available" in error_msg or "composio-openai" in error_msg:
                error_type = "dependency_missing"
                missing_dependency = "composio-openai"
                fatal = True

            logger.error(f"Composio action execution failed: {error_msg}")
            return {
                "success": False,
                "error": error_msg,
                "error_type": error_type,
                "missing_dependency": missing_dependency,
                "fatal": fatal,
                "data": None,
                "execution_time_ms": int((time.time() - start_time) * 1000)
            }
        finally:
            remove_temp_files(temp_files)

    def get_agent_enabled_actions(
        self,
        agent_id: int,
        app_name: str
    ) -> List[str]:
        """
        Get list of enabled actions for an agent-app combination.
        
        Args:
            agent_id: Agent ID
            app_name: App name
            
        Returns:
            List of enabled action names
        """
        try:
            from core.models.composio import AgentAppFeature
            
            features = self.db.query(AgentAppFeature).filter(
                AgentAppFeature.agent_id == agent_id,
                AgentAppFeature.app_name == app_name,
                AgentAppFeature.enabled == True
            ).all()
            
            return [f.action_name for f in features]
            
        except Exception as e:
            logger.error(f"Error getting enabled actions: {e}")
            return []
    
    def batch_set_agent_actions(
        self,
        agent_id: int,
        app_name: str,
        actions: List[Dict[str, Any]]
    ) -> int:
        """
        Set which of an app's actions are on for an agent, all of them or none.

        Args:
            agent_id: Agent ID
            app_name: App name
            actions: List of {"action_name": str, "enabled": bool}; the last one wins
                for an action named twice

        Returns:
            Number of actions set. A change that can't be saved raises.
        """
        from core.models.composio import AgentAppFeature

        wanted = {action["action_name"]: action["enabled"] for action in actions}
        try:
            stored = self.db.query(AgentAppFeature).filter(
                AgentAppFeature.agent_id == agent_id,
                AgentAppFeature.app_name == app_name,
                AgentAppFeature.action_name.in_(list(wanted)),
            ).all()
            for feature in stored:
                feature.enabled = wanted[feature.action_name]
            known = {feature.action_name for feature in stored}
            self.db.add_all([
                AgentAppFeature(agent_id=agent_id, app_name=app_name, action_name=name, enabled=enabled)
                for name, enabled in wanted.items() if name not in known
            ])
            self.db.commit()
        except SQLAlchemyError:
            logger.exception("Could not save the %s actions of agent %s", app_name, agent_id)
            self.db.rollback()
            raise
        return len(wanted)
