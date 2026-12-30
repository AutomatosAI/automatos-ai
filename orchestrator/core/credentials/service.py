"""
Credential Management Service
=============================

Comprehensive credential management inspired by n8n's architecture.
Handles CRUD operations, encryption, testing, and audit logging.
"""

import asyncio
import logging
import json
from typing import List, Dict, Any, Optional
from datetime import datetime
from sqlalchemy.orm import Session
from sqlalchemy import and_, cast, or_
from sqlalchemy.dialects.postgresql import JSONB

from core.models.credentials import (
    CredentialType,
    Credential,
    CredentialAuditLog,
    CredentialCreate,
    CredentialUpdate,
    CredentialResponse,
    CredentialTestRequest,
    CredentialTestResponse
)
from core.credentials.encryption import get_encryption_service, EncryptionKeyError
from core.credentials.external_sources import (
    ExternalSourceValidationError,
    SOURCE_INTERNAL,
    VALID_SOURCE_KINDS,
    compute_actor_hash,
    schema_field_list,
    secret_field_names,
    validate_external_source_config,
)
from core.credentials.tester import CredentialTester
from core.credentials.usage import force_detach_credential_usages, list_credential_usages
from core.workspaces.audit_capture import changes_to

logger = logging.getLogger(__name__)


def tagged(tag: str) -> Any:
    """The filter for credentials carrying ``tag``. The column is JSON, which Postgres cannot search
    as it is: ``.contains`` on it became a text LIKE, and every list by tag answered 500 (#2120)."""
    return cast(Credential.tags, JSONB).contains([tag])


def _recorded(value: Any) -> Any:
    """``value`` as an audit row's JSON holds it: a date as its ISO text (#2120)."""
    return value.isoformat() if isinstance(value, datetime) else value


class CredentialNotFoundError(Exception):
    """Raised when credential is not found"""
    pass


class CredentialValidationError(Exception):
    """Raised when credential validation fails"""
    pass


class CredentialInUseError(Exception):
    """Raised when deleting a credential still referenced by active workspace resources (409)."""

    def __init__(self, used_by: List[Any]):
        self.used_by = used_by
        super().__init__(f"Credential is still referenced by {len(used_by)} resource(s)")


class CredentialStore:
    """
    Manages credential storage, retrieval, and lifecycle.
    Handles encryption, validation, testing, and audit logging.
    """

    def __init__(self, db: Session):
        """
        Initialize credential store.

        Args:
            db: SQLAlchemy database session
        """
        self.db = db
        self.encryption_service = get_encryption_service()

    # ------------------------------------------------------------------
    # Integration bridges (credential → execution-platform glue)
    # ------------------------------------------------------------------
    def dispatch_integration_bridge(
        self,
        credential_id: int,
        workspace_id,
        credential_type_name: str,
        decrypted_data: Dict[str, Any],
    ):
        """
        Dispatch a credential save to the matching integration bridge (if any).

        Returns a BridgeResult or None when no bridge is registered for the
        credential type. Imported lazily so the credentials module has no hard
        dependency on the bridges (or their Composio imports).
        """
        from core.credentials.integration_bridges import dispatch as _dispatch_bridge
        from core.credentials.integration_bridges.base import BridgeContext

        return _dispatch_bridge(
            BridgeContext(
                workspace_id=workspace_id,
                credential_id=credential_id,
                credential_type_name=credential_type_name,
                decrypted_data=decrypted_data,
            )
        )
    
    # ========================================================================
    # Credential Type Management
    # ========================================================================
    
    def get_credential_type(self, type_id: int) -> Optional[CredentialType]:
        """Get credential type by ID"""
        return self.db.query(CredentialType).filter(CredentialType.id == type_id).first()
    
    def get_credential_type_by_name(self, name: str) -> Optional[CredentialType]:
        """Get credential type by name"""
        return self.db.query(CredentialType).filter(CredentialType.name == name).first()
    
    def list_credential_types(
        self,
        category: Optional[str] = None,
        active_only: bool = True
    ) -> List[CredentialType]:
        """
        List all credential types with optional filtering.
        
        Args:
            category: Filter by category
            active_only: Only return active types
            
        Returns:
            List of credential types
        """
        query = self.db.query(CredentialType)
        
        if category:
            query = query.filter(CredentialType.category == category)
        
        if active_only:
            query = query.filter(CredentialType.is_active == True)
        
        return query.order_by(CredentialType.display_name).all()
    
    # ========================================================================
    # Credential CRUD Operations
    # ========================================================================
    
    def create_credential(
        self,
        credential_data: CredentialCreate,
        user_id: Optional[str] = None,
        ip_address: Optional[str] = None,
        workspace_id=None,
        *,
        commit: bool = True,
    ) -> Credential:
        """
        Create a new credential with encryption.

        Args:
            credential_data: Credential creation data
            user_id: User creating the credential
            ip_address: IP address of requester
            workspace_id: Workspace that owns this credential (BOLA protection)

        Returns:
            Created credential

        Raises:
            CredentialValidationError: If validation fails
            EncryptionKeyError: If encryption fails
        """
        # Validate credential type exists
        cred_type = self.get_credential_type(credential_data.credential_type_id)
        if not cred_type:
            raise CredentialValidationError(f"Credential type {credential_data.credential_type_id} not found")

        source_kind = (getattr(credential_data, "source_kind", None) or SOURCE_INTERNAL).strip()
        if source_kind not in VALID_SOURCE_KINDS:
            raise CredentialValidationError(f"Unsupported source_kind: {source_kind!r}")

        encrypted_data: Optional[str] = None
        external_config: Optional[Dict[str, Any]] = None
        if source_kind == SOURCE_INTERNAL:
            if getattr(credential_data, "external_source_config", None):
                raise CredentialValidationError(
                    "external_source_config must not be set when source_kind is 'internal_encrypted'"
                )
            if not isinstance(credential_data.credential_data, dict):
                raise CredentialValidationError("credential_data is required for internal_encrypted credentials")
            payload_data = dict(credential_data.credential_data)
            if cred_type.name == "oauth2_app_connection":
                from core.credentials.drivers.oauth2_pkce import OAUTH_DRIVER_MANAGED_FIELDS
                for protected_key in OAUTH_DRIVER_MANAGED_FIELDS:
                    payload_data.pop(protected_key, None)
            elif cred_type.name == "google_firebase_hosting":
                from core.credentials.drivers.oauth2_pkce import FIREBASE_OAUTH_PROTECTED_FIELDS
                for protected_key in FIREBASE_OAUTH_PROTECTED_FIELDS:
                    payload_data.pop(protected_key, None)
            elif cred_type.name == "aws_amplify_hosting":
                from services.deploy_targets.aws_amplify_errors import prune_aws_amplify_credential_data
                prune_aws_amplify_credential_data(payload_data)
            self._validate_credential_data(payload_data, cred_type.schema_definition)
            try:
                encrypted_data = self.encryption_service.encrypt_dict(payload_data)
            except Exception as e:  # noqa: BLE001
                logger.error(f"Failed to encrypt credential data: {e}")
                raise EncryptionKeyError(f"Encryption failed: {e}") from e
        else:
            if cred_type.name == "oauth2_app_connection":
                raise ExternalSourceValidationError(
                    "oauth2_app_connection requires source_kind='internal_encrypted' to persist refreshed tokens"
                )
            if credential_data.credential_data:
                raise ExternalSourceValidationError(
                    "credential_data must be omitted for external secret sources (zero secrets in Postgres)"
                )
            external_config = validate_external_source_config(
                source_kind,
                getattr(credential_data, "external_source_config", None),
                cred_type.schema_definition,
                workspace_id=workspace_id,
            )

        # Check for duplicate name in same environment + workspace
        dup_filters = [
            Credential.name == credential_data.name,
            Credential.environment == credential_data.environment,
            Credential.is_active == True,  # Only block duplicates for active creds
        ]
        if workspace_id:
            dup_filters.append(Credential.workspace_id == workspace_id)
        existing = self.db.query(Credential).filter(and_(*dup_filters)).first()
        
        if existing:
            raise CredentialValidationError(
                f"Credential '{credential_data.name}' already exists in {credential_data.environment} environment"
            )
        
        # Create credential record — workspace_id enforces tenant isolation
        credential = Credential(
            name=credential_data.name,
            credential_type_id=credential_data.credential_type_id,
            workspace_id=workspace_id,
            source_kind=source_kind,
            external_source_config=external_config,
            encrypted_data=encrypted_data,
            environment=credential_data.environment,
            description=credential_data.description,
            tags=credential_data.tags or [],
            expires_at=credential_data.expires_at,
            is_active=True,
            test_status='not_tested',
            created_by=str(user_id) if user_id is not None else None,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow()
        )
        
        self.db.add(credential)
        self.db.flush()
        
        # Create audit log
        self._create_audit_log(
            credential=credential,
            action='created',
            user_id=str(user_id) if user_id is not None else None,
            ip_address=ip_address,
            success=True,
            metadata={
                "credential_type": cred_type.name,
                "environment": credential_data.environment,
                "source_kind": source_kind,
            },
        )
        
        if commit:
            self.db.commit()
            self.db.refresh(credential)
        else:
            self.db.flush()
        
        logger.info(f"Created credential '{credential.name}' of type '{cred_type.name}' (source={source_kind})")
        return credential
    
    def get_credential(self, credential_id: int) -> Optional[Credential]:
        """Get credential by ID (without decrypting)"""
        return self.db.query(Credential).filter(Credential.id == credential_id).first()
    
    def get_credential_by_name(
        self,
        name: str,
        environment: str = "production",
        *,
        workspace_id=None,
        include_global: bool = False,
    ) -> Optional[Credential]:
        """Get credential by name (environment-agnostic for MVP single environment).

        PRD-195 S7 (P2-14): tenant-facing callers MUST pass ``workspace_id`` —
        the lookup then only sees that workspace's rows (plus, when
        ``include_global`` is set for admin/service callers, platform-seeded
        ``workspace_id IS NULL`` rows, with the workspace-scoped row preferred
        on a name collision). ``workspace_id=None`` is the in-process platform
        lane (core/llm/manager BYOK resolution) — it has no tenant by design
        and keeps the unscoped lookup; never expose it through an HTTP path.
        """
        query = self.db.query(Credential).filter(
            and_(
                Credential.name == name,
                Credential.is_active == True
            )
        )
        if workspace_id is not None:
            if include_global:
                query = query.filter(
                    or_(
                        Credential.workspace_id == workspace_id,
                        Credential.workspace_id.is_(None),
                    )
                ).order_by(Credential.workspace_id.is_(None))  # own workspace first
            else:
                query = query.filter(Credential.workspace_id == workspace_id)
        return query.first()
    
    def list_credentials(
        self,
        credential_type_id: Optional[int] = None,
        environment: Optional[str] = None,
        active_only: bool = True,
        tags: Optional[List[str]] = None
    ) -> List[Credential]:
        """
        List credentials with optional filtering.
        
        Args:
            credential_type_id: Filter by credential type
            environment: Filter by environment
            active_only: Only return active credentials
            tags: Filter by tags (match any)
            
        Returns:
            List of credentials (encrypted data NOT decrypted)
        """
        query = self.db.query(Credential)
        
        if credential_type_id:
            query = query.filter(Credential.credential_type_id == credential_type_id)
        
        if environment:
            query = query.filter(Credential.environment == environment)
        
        if active_only:
            query = query.filter(Credential.is_active == True)
        
        if tags:
            # Match any tag
            tag_filters = [tagged(tag) for tag in tags]
            query = query.filter(or_(*tag_filters))
        
        return query.order_by(Credential.name).all()
    
    def _apply_update_fields(
        self,
        credential: Credential,
        cred_type: CredentialType,
        update_data: CredentialUpdate,
    ) -> Dict[str, Any]:
        changes: Dict[str, Any] = {}
        source_kind = getattr(credential, "source_kind", None) or SOURCE_INTERNAL
        if update_data.credential_data is not None or getattr(update_data, "clear_secrets", None):
            if source_kind != SOURCE_INTERNAL:
                raise ExternalSourceValidationError(
                    "Cannot store credential_data on an external secret source; update external_source_config instead"
                )
            self._apply_credential_data_update(
                credential,
                cred_type,
                update_data.credential_data or {},
                clear_secrets=getattr(update_data, "clear_secrets", None),
            )
            changes["credential_data"] = "updated"

        if getattr(update_data, "external_source_config", None) is not None:
            if source_kind == SOURCE_INTERNAL:
                raise ExternalSourceValidationError(
                    "external_source_config is only supported on external secret sources"
                )
            credential.external_source_config = validate_external_source_config(
                source_kind,
                update_data.external_source_config,
                cred_type.schema_definition,
                workspace_id=credential.workspace_id,
            )
            credential.test_status = "not_tested"
            changes["external_source_config"] = "updated"

        for attr in ("name", "description", "tags", "is_active", "expires_at"):
            new_val = getattr(update_data, attr, None)
            if new_val is not None:
                changes[attr] = {"old": _recorded(getattr(credential, attr)), "new": _recorded(new_val)}
                setattr(credential, attr, new_val)
        return changes

    def update_credential(
        self,
        credential_id: int,
        update_data: CredentialUpdate,
        user_id: Optional[str] = None,
        ip_address: Optional[str] = None,
    ) -> Credential:
        """Update an existing credential (server-side partial merge for secrets)."""
        credential = self.get_credential(credential_id)
        if not credential:
            raise CredentialNotFoundError(f"Credential {credential_id} not found")

        cred_type = self.get_credential_type(credential.credential_type_id)
        changes = self._apply_update_fields(credential, cred_type, update_data)
        credential.updated_at = datetime.utcnow()

        self._create_audit_log(
            credential=credential,
            action="updated",
            user_id=user_id,
            ip_address=ip_address,
            success=True,
            metadata={"changes": changes},
        )
        self.db.commit()
        self.db.refresh(credential)

        from core.credentials.resolver import get_credential_resolver
        get_credential_resolver().clear_cache(
            credential_name=credential.name,
            workspace_id=credential.workspace_id,
            credential_id=credential.id,
        )
        logger.info(f"Updated credential '{credential.name}' (ID: {credential_id})")
        return credential

    def _apply_credential_data_update(
        self,
        credential: Credential,
        cred_type: CredentialType,
        incoming_data: Dict[str, Any],
        *,
        clear_secrets: Optional[List[str]] = None,
    ) -> None:
        """PRD-309 D3: server-side partial merge preserving untouched secret fields."""
        existing_data: Dict[str, Any] = {}
        if credential.encrypted_data:
            existing_data = self.encryption_service.decrypt_dict(credential.encrypted_data)
        secrets = secret_field_names(cred_type.schema_definition)
        merged_data = dict(existing_data)
        for key, value in incoming_data.items():
            if key in secrets and (value is None or value == ""):
                continue
            merged_data[key] = value
        schema_fields = schema_field_list(cred_type.schema_definition)
        for secret_key in (clear_secrets or []):
            if schema_fields and secret_key not in secrets:
                raise CredentialValidationError(
                    f"clear_secrets entry '{secret_key}' is not a secret field of this credential type"
                )
            merged_data.pop(secret_key, None)
        if cred_type.name == "oauth2_app_connection":
            from core.credentials.drivers.oauth2_pkce import OAUTH_DRIVER_MANAGED_FIELDS
            for protected_key in OAUTH_DRIVER_MANAGED_FIELDS:
                merged_data.pop(protected_key, None)
                if protected_key in existing_data:
                    merged_data[protected_key] = existing_data[protected_key]
        elif cred_type.name == "google_firebase_hosting":
            from core.credentials.drivers.oauth2_pkce import FIREBASE_OAUTH_PROTECTED_FIELDS
            for protected_key in FIREBASE_OAUTH_PROTECTED_FIELDS:
                merged_data.pop(protected_key, None)
                if protected_key in existing_data:
                    merged_data[protected_key] = existing_data[protected_key]
            # Saving a new Service Account JSON explicitly switches the slot back to service_account mode.
            if incoming_data.get("service_account_json"):
                for stale_key in ("access_token", "refresh_token", "expires_at", "owner_user_id"):
                    merged_data.pop(stale_key, None)
                merged_data["auth_mode"] = "service_account"
        elif cred_type.name == "aws_amplify_hosting":
            from services.deploy_targets.aws_amplify_errors import prune_aws_amplify_credential_data
            prune_aws_amplify_credential_data(merged_data, incoming_data)
        self._validate_credential_data(merged_data, cred_type.schema_definition)
        credential.encrypted_data = self.encryption_service.encrypt_dict(merged_data)
        credential.test_status = 'not_tested'  # Reset test status
    
    def delete_credential(
        self,
        credential_id: int,
        user_id: Optional[str] = None,
        ip_address: Optional[str] = None,
        *,
        force: bool = False,
    ) -> bool:
        """Securely delete a credential, guarding active ``used_by`` references unless ``force=True``."""
        credential = self.get_credential(credential_id)
        if not credential:
            raise CredentialNotFoundError(f"Credential {credential_id} not found")

        usages = list_credential_usages(self.db, credential_id, credential.workspace_id)
        from core.credentials.usage import is_blocking_usage

        blocking = [u for u in usages if is_blocking_usage(u)]
        if blocking and not force:
            raise CredentialInUseError(blocking)
        if blocking and force:
            force_detach_credential_usages(self.db, credential_id, credential.workspace_id)

        cred_name = credential.name
        ws_id = credential.workspace_id
        source_kind = getattr(credential, "source_kind", None) or SOURCE_INTERNAL
        
        # Create audit log before deletion (retained with ON DELETE SET NULL per PRD-309 D8)
        self._create_audit_log(
            credential=credential,
            action='deleted',
            user_id=str(user_id) if user_id is not None else None,
            ip_address=ip_address,
            success=True,
            metadata={"credential_name": cred_name, "source_kind": source_kind, "forced": force},
        )
        self.db.flush()

        from sqlalchemy import text

        with changes_to(self.db, "credentials", id=credential_id):
            # Secure deletion: overwrite encrypted_data ONLY for internal_encrypted rows
            # (external vault rows keep encrypted_data NULL per ck_credentials_source_kind_storage).
            if source_kind == SOURCE_INTERNAL:
                credential.encrypted_data = self.encryption_service.encrypt('DELETED')
                self.db.flush()

            self.db.execute(
                text("DELETE FROM credentials WHERE id = :cred_id"),
                {"cred_id": credential_id}
            )
        self.db.commit()

        from core.credentials.resolver import get_credential_resolver
        get_credential_resolver().clear_cache(
            credential_name=cred_name,
            workspace_id=ws_id,
            credential_id=credential_id,
        )
        
        logger.info(f"Deleted credential '{cred_name}' (ID: {credential_id})")
        return True
    
    # ========================================================================
    # Credential Data Access (Decryption)
    # ========================================================================
    
    def get_decrypted_credential(
        self,
        credential_id: int,
        user_id: Optional[str] = None,
        ip_address: Optional[str] = None,
        service_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Get decrypted credential data.
        
        SECURITY: This method returns plaintext credentials!
        Only use for legitimate service operations. All access is audited.
        
        Args:
            credential_id: ID of credential
            user_id: User/service requesting access
            ip_address: IP address of requester
            service_name: Name of service requesting access
            
        Returns:
            Dict of decrypted credential values
            
        Raises:
            CredentialNotFoundError: If credential not found
            EncryptionKeyError: If decryption fails
        """
        credential = self.get_credential(credential_id)
        if not credential:
            raise CredentialNotFoundError(f"Credential {credential_id} not found")
        
        # Check if active
        if not credential.is_active:
            self._create_audit_log(
                credential=credential,
                action='access_denied',
                user_id=user_id,
                ip_address=ip_address,
                success=False,
                metadata={"reason": "credential_inactive", "service": service_name}
            )
            self.db.commit()
            raise CredentialValidationError(f"Credential '{credential.name}' is inactive")
        
        # Check expiration
        if credential.expires_at and credential.expires_at < datetime.utcnow():
            self._create_audit_log(
                credential=credential,
                action='access_denied',
                user_id=user_id,
                ip_address=ip_address,
                success=False,
                metadata={"reason": "credential_expired", "service": service_name}
            )
            self.db.commit()
            raise CredentialValidationError(f"Credential '{credential.name}' has expired")
        
        # Decrypt or resolve from external secret source (PRD-309)
        source_kind = getattr(credential, "source_kind", None) or SOURCE_INTERNAL
        try:
            if source_kind == SOURCE_INTERNAL:
                decrypted_data = self.encryption_service.decrypt_dict(credential.encrypted_data)
            else:
                from core.credentials.resolver import get_credential_resolver
                decrypted_data = get_credential_resolver().resolve_credential_by_id_sync(
                    self.db,
                    credential.workspace_id,
                    credential.id,
                    user_id=str(user_id) if user_id is not None else None,
                    service_name=service_name,
                )
        except Exception as e:
            # Don't log error - expected during bootstrap or with wrong key
            self._create_audit_log(
                credential=credential,
                action='access_failed',
                user_id=str(user_id) if user_id is not None else None,
                ip_address=ip_address,
                success=False,
                error_message=str(e),
                metadata={"service": service_name, "source_kind": source_kind}
            )
            self.db.commit()
            raise EncryptionKeyError(f"Failed to resolve credential: {e}") from e
        
        # Create audit log for successful access
        self._create_audit_log(
            credential=credential,
            action='accessed',
            user_id=user_id,
            ip_address=ip_address,
            success=True,
            metadata={"service": service_name, "fields_accessed": list(decrypted_data.keys())}
        )
        
        self.db.commit()
        
        logger.info(f"Credential '{credential.name}' accessed by {service_name or user_id or 'unknown'}")
        return decrypted_data
    
    def get_decrypted_credential_by_name(
        self,
        name: str,
        environment: str = "production",
        user_id: Optional[str] = None,
        service_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Get decrypted credential by name and environment.
        
        Args:
            name: Credential name
            environment: Environment
            user_id: User requesting access
            service_name: Service requesting access
            
        Returns:
            Decrypted credential data
            
        Raises:
            CredentialNotFoundError: If not found
        """
        credential = self.get_credential_by_name(name, environment)
        if not credential:
            raise CredentialNotFoundError(
                f"Credential '{name}' not found in {environment} environment"
            )
        
        return self.get_decrypted_credential(
            credential.id,
            user_id=user_id,
            service_name=service_name
        )
    
    # ========================================================================
    # Credential Testing
    # ========================================================================
    
    async def _resolve_for_test(
        self,
        credential: Credential,
        source_kind: str,
        user_id: Optional[str],
    ) -> Dict[str, Any]:
        if source_kind == SOURCE_INTERNAL:
            return self.encryption_service.decrypt_dict(credential.encrypted_data)
        from core.credentials.resolver import get_credential_resolver
        return await get_credential_resolver().resolve_credential_by_id_async(
            self.db,
            credential.workspace_id,
            credential.id,
            user_id=str(user_id) if user_id is not None else None,
            service_name="credential_test",
            use_cache=False,
        )

    def _untested_type_response(
        self,
        credential: Credential,
        cred_type: CredentialType,
        source_kind: str,
    ) -> CredentialTestResponse:
        from core.credentials.tester import (
            NO_TEST_MESSAGE,
            OAUTH_AUTHORIZED_MESSAGE,
            TELEMETRY_TEST_MESSAGE,
            VAULT_ONLY_MESSAGE,
            effective_test_state,
            is_telemetry_credential_type,
        )

        eff_status, eff_msg = effective_test_state(credential, cred_type.name)
        if eff_status == "expired":
            return CredentialTestResponse(
                success=False,
                status="expired",
                message=eff_msg or "Credential has expired; reconnect or replace it.",
                details={"source_kind": source_kind, "sign_in_tested": False},
                tested_at=datetime.utcnow(),
            )
        if cred_type.name == "oauth2_app_connection" and eff_status == "passed":
            return CredentialTestResponse(
                success=True,
                status="passed",
                message=eff_msg or OAUTH_AUTHORIZED_MESSAGE,
                details={"source_kind": source_kind, "oauth_authorized": True, "sign_in_tested": False},
                tested_at=datetime.utcnow(),
            )
        is_telemetry = is_telemetry_credential_type(cred_type.name)
        extra = {"test_at_href": "/tools#telemetry-datasources"} if is_telemetry else {}
        if source_kind != SOURCE_INTERNAL:
            return CredentialTestResponse(
                success=True,
                status="not_tested",
                message=VAULT_ONLY_MESSAGE,
                details={"source_kind": source_kind, "vault_read": True, "sign_in_tested": False, **extra},
                tested_at=datetime.utcnow(),
            )
        msg = TELEMETRY_TEST_MESSAGE if is_telemetry else NO_TEST_MESSAGE
        return CredentialTestResponse(
            success=False,
            status="not_tested",
            message=msg,
            details={"source_kind": source_kind, "sign_in_tested": False, **extra},
            tested_at=datetime.utcnow(),
        )

    async def _run_credential_type_test(
        self,
        credential: Credential,
        cred_type: CredentialType,
        source_kind: str,
        decrypted_data: Dict[str, Any],
    ) -> CredentialTestResponse:
        from core.credentials.tester import has_real_test

        if cred_type.name == "github_app" and credential.test_status == "expired":
            from core.credentials.github_app_recheck import recheck_github_app

            return await recheck_github_app(decrypted_data, source_kind=source_kind)
        cred_type_name = cred_type.name
        if not has_real_test(cred_type_name):
            return self._untested_type_response(credential, cred_type, source_kind)
        cred_workspace_id = credential.workspace_id
        if hasattr(self.db, "rollback"):
            await asyncio.to_thread(self.db.rollback)
        if cred_type_name == "google_firebase_hosting" and source_kind == SOURCE_INTERNAL:
            from services.deploy_targets.firebase_auth import infer_firebase_auth_mode, resolve_firebase_access_token
            from services.deploy_targets.firebase_errors import FirebaseHostingError

            if infer_firebase_auth_mode(decrypted_data) == "oauth2_pkce":
                try:
                    fresh_tok, _, _ = await resolve_firebase_access_token(
                        decrypted_data,
                        db=self.db,
                        credential=credential,
                        workspace_id=cred_workspace_id,
                    )
                    decrypted_data = {**decrypted_data, "access_token": fresh_tok, "auth_mode": "oauth2_pkce"}
                except FirebaseHostingError as exc:
                    return CredentialTestResponse(
                        success=False,
                        status="expired" if exc.code == "OAUTH_TOKEN_EXPIRED" else "failed",
                        message=exc.user_message,
                        details={"code": exc.code, "source_kind": source_kind},
                        tested_at=datetime.utcnow(),
                    )
        if cred_type_name == "aws_amplify_hosting" and cred_workspace_id is not None:
            decrypted_data = {**decrypted_data, "_workspace_id": str(cred_workspace_id)}
        return await self._perform_credential_test(cred_type, decrypted_data)

    async def test_credential(
        self,
        credential_id: int,
        user_id: Optional[str] = None,
    ) -> CredentialTestResponse:
        """Test a credential (internal encrypted or external secret source)."""
        from core.credentials.tester import RESOLVE_FAILED_PREFIX

        credential = self.get_credential(credential_id)
        if not credential:
            raise CredentialNotFoundError(f"Credential {credential_id} not found")

        cred_type = self.get_credential_type(credential.credential_type_id)
        source_kind = getattr(credential, "source_kind", None) or SOURCE_INTERNAL
        try:
            decrypted_data = await self._resolve_for_test(credential, source_kind, user_id)
        except Exception as e:  # noqa: BLE001
            credential.last_tested = datetime.utcnow()
            credential.test_status = "failed"
            credential.test_message = f"{RESOLVE_FAILED_PREFIX} {e}"
            self._create_audit_log(
                credential=credential,
                action="tested",
                user_id=str(user_id) if user_id is not None else None,
                success=False,
                error_message=str(e),
                metadata={"source_kind": source_kind},
            )
            self.db.commit()
            return CredentialTestResponse(
                success=False,
                status="failed",
                message=f"{RESOLVE_FAILED_PREFIX} {e}",
                tested_at=datetime.utcnow(),
            )

        test_result = await self._run_credential_type_test(credential, cred_type, source_kind, decrypted_data)
        stored_status = test_result.status or ("passed" if test_result.success else "failed")
        credential.last_tested = datetime.utcnow()
        credential.test_status = stored_status
        credential.test_message = test_result.message
        self._create_audit_log(
            credential=credential,
            action="tested",
            user_id=user_id,
            success=stored_status not in ("failed", "expired"),
            error_message=test_result.message if stored_status in ("failed", "expired") else None,
            metadata={"test_result": test_result.details, "test_status": stored_status},
        )
        self.db.commit()
        return test_result

    async def _perform_credential_test(
        self,
        cred_type: CredentialType,
        decrypted_data: Dict[str, Any]
    ) -> CredentialTestResponse:
        """
        Perform actual credential test using n8n-style validation.

        Args:
            cred_type: Credential type definition
            decrypted_data: Decrypted credential values

        Returns:
            Test result
        """
        try:
            async with CredentialTester() as tester:
                result = await tester.test_credential(cred_type.name, decrypted_data)
                status = result.get("status") or ("passed" if result["success"] else "failed")

                return CredentialTestResponse(
                    success=result['success'],
                    status=status,
                    message=result['message'],
                    details=result.get('details', {}),
                    tested_at=datetime.utcnow()
                )
        except Exception as e:
            logger.error(f"Credential test failed: {e}")
            return CredentialTestResponse(
                success=False,
                status="failed",
                message=f"Test failed with error: {str(e)}",
                details={'error': str(e)},
                tested_at=datetime.utcnow()
            )
    
    async def _test_oauth2(
        self,
        test_config: Dict[str, Any],
        data: Dict[str, Any]
    ) -> CredentialTestResponse:
        """Test OAuth2 token"""
        # Basic OAuth2 token validation (check if token exists)
        if data.get('access_token'):
            return CredentialTestResponse(
                success=True,
                message="OAuth2 token present (full validation not implemented in MVP)",
                tested_at=datetime.utcnow()
            )
        else:
            return CredentialTestResponse(
                success=False,
                message="OAuth2 access token missing",
                tested_at=datetime.utcnow()
            )
    
    # ========================================================================
    # Helper Methods
    # ========================================================================
    
    def _validate_credential_data(
        self,
        data: Dict[str, Any],
        schema: List[Dict[str, Any]]
    ) -> None:
        """
        Validate credential data against schema.
        
        Args:
            data: Credential data to validate
            schema: Schema definition (can be JSON string or list)
            
        Raises:
            CredentialValidationError: If validation fails
        """
        # Handle schema as string (from database JSON column)
        import json
        
        if isinstance(schema, str):
            schema = json.loads(schema)
        
        # Convert JSON Schema format to list format if needed
        if isinstance(schema, dict) and 'properties' in schema:
            # This is a JSON Schema object, convert to list format
            properties = schema['properties']
            required_fields = schema.get('required', [])
            schema_list = []
            for key, prop in properties.items():
                field_def = {
                    'name': key,
                    'displayName': prop.get('title', key),
                    'type': prop.get('type', 'string'),
                    'required': key in required_fields,
                    'description': prop.get('description', ''),
                    'default': prop.get('default')
                }
                schema_list.append(field_def)
            schema = schema_list
        
        # Check required fields
        for field in schema:
            field_name = field.get('name')
            is_required = field.get('required', False)
            
            if is_required and field_name not in data:
                raise CredentialValidationError(f"Required field '{field_name}' is missing")
            
            # Type validation (basic)
            if field_name in data:
                value = data[field_name]
                field_type = field.get('type')
                
                if field_type == 'number' and not isinstance(value, (int, float)):
                    raise CredentialValidationError(f"Field '{field_name}' must be a number")
                
                if field_type == 'boolean' and not isinstance(value, bool):
                    raise CredentialValidationError(f"Field '{field_name}' must be a boolean")

                if field_name == 'ssl_mode' and value is not None and value != '':
                    from .destinations import normalize_postgres_ssl
                    try:
                        normalize_postgres_ssl({'ssl_mode': value}, strict=True)
                    except ValueError as err:
                        raise CredentialValidationError(str(err)) from err
    
    def _create_audit_log(
        self,
        credential: Credential,
        action: str,
        user_id: Optional[str] = None,
        ip_address: Optional[str] = None,
        success: Optional[bool] = True,
        error_message: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> CredentialAuditLog:
        """Create audit log entry (recording workspace_id + pseudonymous actor_hash)."""
        uid_str = str(user_id) if user_id is not None else None
        audit_log = CredentialAuditLog(
            credential_id=credential.id,
            workspace_id=getattr(credential, "workspace_id", None),
            action=action,
            user_id=uid_str,
            actor_hash=compute_actor_hash(uid_str),
            ip_address=ip_address,
            success=success,
            error_message=error_message,
            audit_metadata=metadata or {},
            created_at=datetime.utcnow()
        )
        
        self.db.add(audit_log)
        return audit_log
    
    def get_audit_logs(
        self,
        credential_id: Optional[int] = None,
        action: Optional[str] = None,
        user_id: Optional[str] = None,
        workspace_id: Optional[Any] = None,
        limit: int = 100
    ) -> List[CredentialAuditLog]:
        """Get workspace-scoped credential audit logs with filtering."""
        query = self.db.query(CredentialAuditLog)
        if workspace_id is not None:
            query = query.filter(CredentialAuditLog.workspace_id == workspace_id)
        if credential_id:
            from sqlalchemy import cast, Integer
            query = query.filter(cast(CredentialAuditLog.credential_id, Integer) == credential_id)
        if action:
            query = query.filter(CredentialAuditLog.action == action)
        if user_id:
            query = query.filter(CredentialAuditLog.user_id == str(user_id))
        return query.order_by(CredentialAuditLog.created_at.desc()).limit(limit).all()
    
    # ========================================================================
    # Bulk Operations
    # ========================================================================
    
    def export_credentials(
        self,
        environment: Optional[str] = None,
        include_encrypted: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Export credentials for backup/migration.
        
        Args:
            environment: Filter by environment
            include_encrypted: Include encrypted data (for backup)
            
        Returns:
            List of credential data
        """
        credentials = self.list_credentials(environment=environment, active_only=False)
        
        export_data = []
        for cred in credentials:
            cred_type = self.get_credential_type(cred.credential_type_id)
            
            export_item = {
                "name": cred.name,
                "credential_type": cred_type.name,
                "environment": cred.environment,
                "description": cred.description,
                "tags": cred.tags,
                "is_active": cred.is_active,
                "created_at": cred.created_at.isoformat(),
            }
            
            if include_encrypted:
                export_item["encrypted_data"] = cred.encrypted_data
            
            export_data.append(export_item)
        
        return export_data

