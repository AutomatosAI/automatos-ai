"""
Credential Resolver Service
===========================

Replaces os.getenv() calls with secure credential resolution from database.
Provides caching, fallback to environment variables, and audit logging.
"""

import logging
from typing import Optional, Dict, Any
from datetime import datetime, timedelta
from functools import lru_cache

from config import config
from core.credentials.encryption import get_encryption_service, EncryptionKeyError

logger = logging.getLogger(__name__)


class CredentialNotFoundError(Exception):
    """Raised when credential cannot be resolved"""
    pass


class CredentialResolver:
    """
    Resolves credentials at runtime, replacing os.getenv() calls.
    
    Features:
    - Database credential resolution
    - In-memory caching (5 minute TTL)
    - Fallback to environment variables (transition period)
    - Audit logging of credential access
    - Support for synchronous and asynchronous operations
    
    Usage:
        # OLD
        api_key = os.getenv("OPENAI_API_KEY")
        
        # NEW
        api_key = credential_resolver.get("development_openai", fallback_env="OPENAI_API_KEY")
    """
    
    def __init__(self):
        """Initialize credential resolver"""
        self.encryption_service = get_encryption_service()
        self._cache: Dict[str, tuple] = {}  # {cache_key: (value, expiry_time)}
        self._id_cache: Dict[tuple, tuple] = {}  # {(ws_id, cred_id, updated_iso): (dict, expiry)}
        self._cache_ttl = timedelta(minutes=5)  # Cache for 5 minutes
        logger.info("Credential resolver initialized")
    
    def get(
        self,
        credential_name: str,
        environment: str = None,
        fallback_env: Optional[str] = None,
        fallback_value: Optional[str] = None,
        service_name: Optional[str] = None,
        silent: bool = False
    ) -> str:
        """
        Resolve a credential value (synchronous version).
        
        Args:
            credential_name: Name of credential in database
            environment: Environment (defaults to ENVIRONMENT env var or 'development')
            fallback_env: Environment variable name to fall back to
            fallback_value: Default value if credential not found
            service_name: Name of service requesting credential (for audit)
            
        Returns:
            Credential value (decrypted)
            
        Raises:
            CredentialNotFoundError: If credential not found and no fallback
        """
        # Determine environment
        if environment is None:
            environment = config.ENVIRONMENT or 'development'
        
        # Check cache first
        cache_key = f"{credential_name}:{environment}"
        cached_value = self._get_from_cache(cache_key)
        if cached_value is not None:
            logger.debug(f"Credential '{credential_name}' resolved from cache")
            return cached_value
        
        # Try to resolve from database
        # CRITICAL: Only try database AFTER import phase completes
        try:
            # Actually try importing instead of checking sys.modules
            # This handles both bootstrap phase AND module availability correctly
            from core.database.database import SessionLocal
            from core.credentials.service import CredentialStore
            
            db = SessionLocal()
            try:
                store = CredentialStore(db)
                decrypted_data = store.get_decrypted_credential_by_name(
                    name=credential_name,
                    environment=environment,
                    service_name=service_name or "credential_resolver"
                )
                
                # For credentials with single field, return that field
                # For multi-field credentials, return JSON
                if len(decrypted_data) == 1:
                    value = list(decrypted_data.values())[0]
                else:
                    import json
                    value = json.dumps(decrypted_data)
                
                # Cache the value
                self._add_to_cache(cache_key, value)
                
                logger.info(f"Credential '{credential_name}' resolved from database")
                return value
            
            finally:
                db.close()
        
        except ImportError as e:
            logger.debug(f"Database import failed during credential lookup: {e}")
        except Exception as e:
            logger.debug(f"Database credential lookup skipped: {e}")
        
        # Fallback to environment variable
        if fallback_env:
            env_value = getattr(config, fallback_env, None)
            if env_value:
                log_func = logger.debug if silent else logger.warning
                log_func(
                    f"Credential '{credential_name}' not found in database, "
                    f"using config.{fallback_env} as fallback"
                )
                return env_value
        
        # Use fallback value
        if fallback_value is not None:
            log_func = logger.debug if silent else logger.warning
            log_func(f"Using fallback value for credential '{credential_name}'")
            return fallback_value
        
        # No credential found and no fallback
        raise CredentialNotFoundError(
            f"Credential '{credential_name}' not found in {environment} environment "
            f"and no fallback provided"
        )
    
    def get_dict(
        self,
        credential_name: str,
        environment: str = None,
        fallback_env_prefix: Optional[str] = None,
        service_name: Optional[str] = None,
        silent: bool = False
    ) -> Dict[str, Any]:
        """
        Resolve a credential and return as dictionary (for multi-field credentials).
        
        Args:
            credential_name: Name of credential
            environment: Environment
            fallback_env_prefix: Prefix for environment variables (e.g., 'POSTGRES_')
            service_name: Service name for audit
            
        Returns:
            Dictionary of credential values
        """
        if environment is None:
            environment = config.ENVIRONMENT or 'production'
        
        cache_key = f"dict:{credential_name}:{environment}"
        cached_value = self._get_from_cache(cache_key)
        if cached_value is not None:
            import json
            return json.loads(cached_value)
        
        try:
            # Actually try importing instead of checking sys.modules
            from core.database.database import SessionLocal
            from core.credentials.service import CredentialStore
            
            db = SessionLocal()
            try:
                store = CredentialStore(db)
                decrypted_data = store.get_decrypted_credential_by_name(
                    name=credential_name,
                    environment=environment,
                    service_name=service_name or "credential_resolver"
                )
                
                # Cache as JSON string
                import json
                self._add_to_cache(cache_key, json.dumps(decrypted_data))
                
                logger.info(f"Credential dict '{credential_name}' resolved from database")
                return decrypted_data
            
            finally:
                db.close()
        
        except ImportError as e:
            logger.debug(f"Database import failed during credential lookup: {e}")
        except CredentialNotFoundError as e:
            log_func = logger.debug if silent else logger.warning
            log_func(f"Credential '{credential_name}' not found in database: {e}")
        except Exception as e:
            log_func = logger.debug if silent else logger.warning
            log_func(f"Could not load credential '{credential_name}' from database: {e}")
        
        # Fallback to environment variables if prefix provided
        if fallback_env_prefix:
            logger.debug(f"Using environment variables with prefix '{fallback_env_prefix}'")
            # Return empty dict - caller should handle fallback
            return {}
        
        raise CredentialNotFoundError(f"Credential '{credential_name}' not found - check logs for database error")
    
    def get_credential_field(
        self,
        credential_name: str,
        field_name: str,
        environment: str = None,
        fallback_env: Optional[str] = None,
        service_name: Optional[str] = None
    ) -> str:
        """
        Get a specific field from a credential.
        
        Args:
            credential_name: Name of credential
            field_name: Specific field to retrieve
            environment: Environment
            fallback_env: Fallback environment variable
            service_name: Service name for audit
            
        Returns:
            Field value
        """
        try:
            cred_data = self.get_dict(credential_name, environment, service_name=service_name)
            if field_name in cred_data:
                return cred_data[field_name]
            else:
                raise CredentialNotFoundError(
                    f"Field '{field_name}' not found in credential '{credential_name}'"
                )
        except CredentialNotFoundError:
            if fallback_env:
                env_value = getattr(config, fallback_env, None)
                if env_value:
                    logger.warning(f"Using config.{fallback_env} as fallback")
                    return env_value
            raise
    
    # ========================================================================
    # Cache Management
    # ========================================================================
    
    def _get_from_cache(self, key: str) -> Optional[str]:
        """Get value from cache if not expired"""
        if key in self._cache:
            value, expiry = self._cache[key]
            if datetime.utcnow() < expiry:
                return value
            else:
                # Expired - remove from cache
                del self._cache[key]
        return None
    
    def _add_to_cache(self, key: str, value: str) -> None:
        """Add value to cache with TTL"""
        expiry = datetime.utcnow() + self._cache_ttl
        self._cache[key] = (value, expiry)
    
    def _external_ttl(self) -> timedelta:
        return timedelta(seconds=max(1, int(getattr(config, "CREDENTIAL_EXTERNAL_CACHE_TTL_SECONDS", 60))))

    def _id_cache_key(self, workspace_id: Any, credential_id: int, updated_at: Optional[datetime]) -> tuple:
        stamp = updated_at.isoformat() if isinstance(updated_at, datetime) else ""
        return (str(workspace_id or ""), int(credential_id), stamp)

    def _get_id_cached(self, key: tuple) -> Optional[Dict[str, Any]]:
        entry = self._id_cache.get(key)
        if not entry:
            return None
        value, expiry = entry
        if datetime.utcnow() < expiry:
            return dict(value)
        del self._id_cache[key]
        return None

    def _put_id_cached(self, key: tuple, value: Dict[str, Any], ttl: timedelta) -> None:
        self._id_cache[key] = (dict(value), datetime.utcnow() + ttl)

    def _record_external_audit(
        self,
        db: Any,
        credential: Any,
        *,
        user_id: Optional[str],
        service_name: Optional[str],
        success: bool,
        error_message: Optional[str] = None,
    ) -> None:
        from core.credentials.external_sources import compute_actor_hash
        from core.models.credentials import CredentialAuditLog

        entry = CredentialAuditLog(
            credential_id=credential.id,
            workspace_id=getattr(credential, "workspace_id", None),
            action="resolve_external",
            user_id=user_id,
            actor_hash=compute_actor_hash(user_id),
            success=success,
            error_message=(error_message or "")[:500] or None,
            audit_metadata={
                "source_kind": getattr(credential, "source_kind", "internal_encrypted"),
                "service": service_name or "credential_resolver",
            },
            created_at=datetime.utcnow(),
        )
        # Persist on a dedicated short session so read-only callers never lose audit rows
        # and audit failures never poison the caller's transaction.
        try:
            from core.database.database import SessionLocal
            audit_db = SessionLocal()
            try:
                audit_db.add(entry)
                audit_db.commit()
                return
            except Exception:  # noqa: BLE001
                audit_db.rollback()
            finally:
                audit_db.close()
        except Exception:  # noqa: BLE001 — fall back to caller savepoint in unit/SQLite tests
            pass
        try:
            if hasattr(db, "begin_nested"):
                with db.begin_nested():
                    db.add(entry)
                    db.flush()
            else:
                db.add(entry)
                db.flush()
        except Exception:  # noqa: BLE001 — never leak secrets on audit log failure
            logger.warning("Failed to record resolve_external audit entry for credential %s", credential.id)

    def resolve_credential_by_id_sync(
        self,
        db: Any,
        workspace_id: Any,
        credential_id: int,
        *,
        user_id: Optional[str] = None,
        service_name: Optional[str] = None,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Resolve a workspace-scoped credential by ID (internal encrypted or external vault, sync)."""
        from core.credentials.external_sources import SOURCE_INTERNAL
        from core.credentials.providers import resolve_external_sync
        from core.models.credentials import Credential, CredentialType

        query = db.query(Credential).filter(Credential.id == credential_id)
        if workspace_id is not None:
            query = query.filter(Credential.workspace_id == workspace_id)
        cred = query.first()
        if not cred:
            raise CredentialNotFoundError(f"Credential {credential_id} not found")
        if not cred.is_active:
            raise CredentialNotFoundError(f"Credential '{cred.name}' is inactive")
        if cred.expires_at and cred.expires_at < datetime.utcnow():
            raise CredentialNotFoundError(f"Credential '{cred.name}' has expired")

        source_kind = getattr(cred, "source_kind", None) or SOURCE_INTERNAL
        cache_key = self._id_cache_key(cred.workspace_id, cred.id, cred.updated_at)
        if use_cache and source_kind != SOURCE_INTERNAL:
            cached = self._get_id_cached(cache_key)
            if cached is not None:
                return cached

        if source_kind == SOURCE_INTERNAL:
            return self.encryption_service.decrypt_dict(cred.encrypted_data)

        cred_type = db.query(CredentialType).filter(CredentialType.id == cred.credential_type_id).first()
        schema_def = cred_type.schema_definition if cred_type else []
        try:
            resolved = resolve_external_sync(
                source_kind=source_kind,
                external_source_config=cred.external_source_config or {},
                schema_definition=schema_def,
                workspace_id=cred.workspace_id,
            )
        except Exception as exc:
            self._record_external_audit(
                db, cred, user_id=user_id, service_name=service_name, success=False, error_message=str(exc)
            )
            raise
        self._record_external_audit(db, cred, user_id=user_id, service_name=service_name, success=True)
        if use_cache:
            self._put_id_cached(cache_key, resolved, self._external_ttl())
        return resolved

    async def resolve_credential_by_id_async(
        self,
        db: Any,
        workspace_id: Any,
        credential_id: int,
        *,
        user_id: Optional[str] = None,
        service_name: Optional[str] = None,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Resolve a workspace-scoped credential by ID (internal encrypted or external vault, async)."""
        from core.credentials.external_sources import SOURCE_INTERNAL
        from core.credentials.providers import resolve_external_async
        from core.models.credentials import Credential, CredentialType

        query = db.query(Credential).filter(Credential.id == credential_id)
        if workspace_id is not None:
            query = query.filter(Credential.workspace_id == workspace_id)
        cred = query.first()
        if not cred:
            raise CredentialNotFoundError(f"Credential {credential_id} not found")
        if not cred.is_active:
            raise CredentialNotFoundError(f"Credential '{cred.name}' is inactive")
        if cred.expires_at and cred.expires_at < datetime.utcnow():
            raise CredentialNotFoundError(f"Credential '{cred.name}' has expired")

        source_kind = getattr(cred, "source_kind", None) or SOURCE_INTERNAL
        cache_key = self._id_cache_key(cred.workspace_id, cred.id, cred.updated_at)
        if use_cache and source_kind != SOURCE_INTERNAL:
            cached = self._get_id_cached(cache_key)
            if cached is not None:
                return cached

        if source_kind == SOURCE_INTERNAL:
            return self.encryption_service.decrypt_dict(cred.encrypted_data)

        cred_type = db.query(CredentialType).filter(CredentialType.id == cred.credential_type_id).first()
        schema_def = cred_type.schema_definition if cred_type else []
        try:
            resolved = await resolve_external_async(
                source_kind=source_kind,
                external_source_config=cred.external_source_config or {},
                schema_definition=schema_def,
                workspace_id=cred.workspace_id,
            )
        except Exception as exc:
            self._record_external_audit(
                db, cred, user_id=user_id, service_name=service_name, success=False, error_message=str(exc)
            )
            raise
        self._record_external_audit(db, cred, user_id=user_id, service_name=service_name, success=True)
        if use_cache:
            self._put_id_cached(cache_key, resolved, self._external_ttl())
        return resolved

    def clear_cache(
        self,
        credential_name: Optional[str] = None,
        *,
        workspace_id: Optional[Any] = None,
        credential_id: Optional[int] = None,
    ) -> None:
        """Clear credential cache, scoped to ``workspace_id`` when provided (PRD-309)."""
        ws_str = str(workspace_id) if workspace_id is not None else None
        if ws_str is not None:
            for key in [
                k for k in self._id_cache
                if k[0] == ws_str and (credential_id is None or k[1] == int(credential_id))
            ]:
                del self._id_cache[key]
            # A name's entry does not say whose it is, so a change in one workspace drops them all.
            self._cache.clear()
            logger.info("Cleared credential cache for workspace %s", ws_str)
            return

        if credential_id is not None:
            for key in [k for k in self._id_cache if k[1] == int(credential_id)]:
                del self._id_cache[key]
        elif credential_name:
            for key in [k for k in self._cache if k.startswith(credential_name)]:
                del self._cache[key]
        else:
            self._cache.clear()
            self._id_cache.clear()
            logger.info("Cleared all credential cache")
    
    # ========================================================================
    # Convenience Methods for Common Credentials
    # ========================================================================
    
    def get_openai_key(
        self,
        credential_name: str = "development_openai",
        environment: str = None,
        required: bool = False
    ) -> Optional[str]:
        """
        Get OpenAI API key.
        
        Args:
            required: If True, raises error if key not found. If False, returns None.
        
        BOOTSTRAP STRATEGY:
        - LLM keys are OPTIONAL at startup
        - Only required when actually making LLM calls
        - Allows platform to start and user to configure credentials via UI
        """
        try:
            return self.get_credential_field(
                credential_name=credential_name,
                field_name="api_key",
                environment=environment,
                fallback_env="OPENAI_API_KEY",
                service_name="llm_provider"
            )
        except (CredentialNotFoundError, Exception) as e:
            if required:
                raise ValueError(f"OpenAI API key required but not found. Please configure '{credential_name}' credential.") from e
            logger.info("OpenAI API key not configured (will fail if LLM features are used)")
            return None
    
    def get_anthropic_key(
        self,
        credential_name: str = "development_anthropic",
        environment: str = None,
        required: bool = False
    ) -> Optional[str]:
        """
        Get Anthropic API key.
        
        Args:
            required: If True, raises error if key not found. If False, returns None.
        
        BOOTSTRAP STRATEGY: Same as OpenAI - optional at startup
        """
        try:
            return self.get_credential_field(
                credential_name=credential_name,
                field_name="api_key",
                environment=environment,
                fallback_env="ANTHROPIC_API_KEY",
                service_name="llm_provider"
            )
        except (CredentialNotFoundError, Exception) as e:
            if required:
                raise ValueError(f"Anthropic API key required but not found. Please configure '{credential_name}' credential.") from e
            logger.info("Anthropic API key not configured (will fail if LLM features are used)")
            return None
    
    def get_postgres_connection_params(
        self,
        credential_name: str = "development_db",
        environment: str = None
    ) -> Dict[str, Any]:
        """
        Get PostgreSQL connection parameters.
        
        BOOTSTRAP STRATEGY:
        - ALWAYS tries .env file first (for initial setup)
        - Then checks database credentials (after user sets them up)
        - This solves chicken-and-egg: DB needs credentials to store credentials!
        
        Workflow:
        1. Start platform with .env file
        2. User configures credentials in UI
        3. User can optionally delete .env file (credentials in DB take precedence)
        """
        try:
            # Try database credentials first (after bootstrap)
            return self.get_dict(
                credential_name=credential_name,
                environment=environment,
                fallback_env_prefix="POSTGRES_",
                service_name="database"
            )
        except CredentialNotFoundError:
            # ALWAYS fallback to environment variables for infrastructure
            # This is NOT a warning - it's the expected bootstrap flow
            logger.info(f"Using .env file for PostgreSQL (credential '{credential_name}' not in database yet)")
            
            # Get from .env - NO HARDCODED DEFAULTS
            # If .env missing → FAIL (don't guess!)
            host = config.POSTGRES_HOST
            port = config.POSTGRES_PORT
            database = config.POSTGRES_DB
            user = config.POSTGRES_USER
            password = config.POSTGRES_PASSWORD
            
            # Validate ALL required fields present
            missing = []
            if not host: missing.append("POSTGRES_HOST")
            if not port: missing.append("POSTGRES_PORT")
            if not database: missing.append("POSTGRES_DB")
            if not user: missing.append("POSTGRES_USER")
            if not password: missing.append("POSTGRES_PASSWORD")
            
            if missing:
                raise CredentialNotFoundError(
                    f"PostgreSQL credentials not found in database AND missing from .env file: {', '.join(missing)}. "
                    f"Add to .env file or configure '{credential_name}' credential in UI."
                )
            
            return {
                "host": host,
                "port": int(port),
                "database": database,
                "user": user,
                "password": password
            }
    
    def get_redis_connection_params(
        self,
        credential_name: str = "development_redis",
        environment: str = None
    ) -> Dict[str, Any]:
        """
        Get Redis connection parameters.
        
        BOOTSTRAP STRATEGY: Same as Postgres - .env first, then database credentials
        """
        try:
            # Try database credentials first (after bootstrap)
            return self.get_dict(
                credential_name=credential_name,
                environment=environment,
                fallback_env_prefix="REDIS_",
                service_name="redis"
            )
        except CredentialNotFoundError:
            # ALWAYS fallback to environment variables for infrastructure
            logger.info(f"Using .env file for Redis (credential '{credential_name}' not in database yet)")
            
            # Get from .env - NO HARDCODED DEFAULTS
            # If .env missing → FAIL (don't guess!)
            host = config.REDIS_HOST
            port = config.REDIS_PORT
            password = config.REDIS_PASSWORD
            db = config.REDIS_DB or "0"  # DB 0 is reasonable default
            
            # Validate required fields present
            missing = []
            if not host: missing.append("REDIS_HOST")
            if not port: missing.append("REDIS_PORT")
            # Password is optional for local dev
            
            if missing:
                raise CredentialNotFoundError(
                    f"Redis credentials not found in database AND missing from .env file: {', '.join(missing)}. "
                    f"Add to .env file or configure '{credential_name}' credential in UI."
                )
            
            return {
                "host": host,
                "port": int(port),
                "password": password if password else None,
                "database": int(db)
            }
    
    def get_github_token(
        self,
        credential_name: str = "github_main",
        environment: str = None
    ) -> str:
        """Get GitHub access token"""
        return self.get_credential_field(
            credential_name=credential_name,
            field_name="access_token",
            environment=environment,
            fallback_env="GITHUB_TOKEN",
            service_name="github_integration"
        )


# ============================================================================
# Singleton Instance
# ============================================================================

_credential_resolver: Optional[CredentialResolver] = None


def get_credential_resolver() -> CredentialResolver:
    """
    Get or create singleton credential resolver instance.
    
    Returns:
        CredentialResolver: Resolver instance
    """
    global _credential_resolver
    if _credential_resolver is None:
        _credential_resolver = CredentialResolver()
    return _credential_resolver


# ============================================================================
# Convenience Functions (for easy migration)
# ============================================================================

def resolve_credential(
    credential_name: str,
    fallback_env: Optional[str] = None,
    fallback_value: Optional[str] = None
) -> str:
    """
    Convenience function to resolve a credential.
    Makes migration from os.getenv() easier.
    
    Args:
        credential_name: Credential name
        fallback_env: Environment variable to fall back to
        fallback_value: Default value if not found
        
    Returns:
        Resolved credential value
    """
    resolver = get_credential_resolver()
    return resolver.get(
        credential_name=credential_name,
        fallback_env=fallback_env,
        fallback_value=fallback_value
    )


def resolve_openai_key(required: bool = False) -> Optional[str]:
    """
    Quick helper to get OpenAI API key.
    
    Args:
        required: If True, raises error if not found. If False, returns None.
    """
    return get_credential_resolver().get_openai_key(required=required)


def resolve_anthropic_key(required: bool = False) -> Optional[str]:
    """
    Quick helper to get Anthropic API key.
    
    Args:
        required: If True, raises error if not found. If False, returns None.
    """
    return get_credential_resolver().get_anthropic_key(required=required)


def resolve_postgres_params() -> Dict[str, Any]:
    """Quick helper to get PostgreSQL connection parameters"""
    return get_credential_resolver().get_postgres_connection_params()


def resolve_redis_params() -> Dict[str, Any]:
    """Quick helper to get Redis connection parameters"""
    return get_credential_resolver().get_redis_connection_params()


def resolve_github_token() -> str:
    """Quick helper to get GitHub token"""
    return get_credential_resolver().get_github_token()


def resolve_credential_row_sync(
    db: Any,
    credential: Any,
    *,
    user_id: Optional[str] = None,
    service_name: Optional[str] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Resolve an already-loaded ``Credential`` ORM row (internal encrypted OR external vault)."""
    from core.credentials.external_sources import SOURCE_INTERNAL

    source_kind = getattr(credential, "source_kind", None) or SOURCE_INTERNAL
    if source_kind == SOURCE_INTERNAL:
        from core.credentials.encryption import get_encryption_service as _get_enc
        return _get_enc().decrypt_dict(credential.encrypted_data)
    return get_credential_resolver().resolve_credential_by_id_sync(
        db,
        getattr(credential, "workspace_id", None),
        int(credential.id),
        user_id=user_id,
        service_name=service_name,
        use_cache=use_cache,
    )

