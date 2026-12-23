"""
Credential Management Database Models
=====================================

SQLAlchemy models for credential types, stored credentials, and audit logs.
Inspired by n8n's credential architecture.
"""

from sqlalchemy import Boolean, CheckConstraint, Column, DateTime, ForeignKey, Index, Integer, JSON, String, Text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from pydantic import BaseModel, Field, field_validator, ConfigDict
from typing import List, Dict, Any, Optional, Union
from datetime import datetime
from enum import Enum

from .core import Base


# ============================================================================
# SQLAlchemy Database Models
# ============================================================================

class CredentialType(Base):
    """
    Credential type definitions (like n8n's credential types).
    Defines the schema for a type of credential (e.g., PostgreSQL, OpenAI, SSH).
    """
    __tablename__ = 'credential_types'
    __table_args__ = {'extend_existing': True}
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), unique=True, nullable=False, index=True)  # 'postgres_credentials', 'openai_api'
    display_name = Column(String(255), nullable=False)  # 'PostgreSQL', 'OpenAI API'
    category = Column(String(100), index=True)  # 'database', 'ai', 'infrastructure', 'api'
    icon = Column(String(50))  # Icon name for UI
    logo = Column(String(255))  # Logo file path, e.g. "/logos/OpenAI.png"
    description = Column(Text)
    
    # Schema definition (JSON array of field definitions)
    # Each field: {displayName, name, type, required, default, description, typeOptions}
    schema_definition = Column(JSON, nullable=False)
    
    # Test endpoint configuration (JSON object)
    # {method: 'api_call', url: '...', headers: {...}}
    test_endpoint = Column(JSON)
    
    documentation_url = Column(String(500))
    is_system = Column(Boolean, default=False)  # System-defined vs user-created
    is_active = Column(Boolean, default=True, index=True)
    
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())
    
    # Relationships
    credentials = relationship("Credential", back_populates="credential_type", cascade="all, delete-orphan")


class Credential(Base):
    """
    Stored credentials (encrypted).
    Each credential is an instance of a credential type with encrypted values.
    """
    __tablename__ = 'credentials'
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False)  # User-friendly name: "Production PostgreSQL"
    workspace_id = Column(UUID(as_uuid=True), ForeignKey('workspaces.id', ondelete='CASCADE'), nullable=False)
    credential_type_id = Column(Integer, ForeignKey('credential_types.id', ondelete='CASCADE'), nullable=False)
    
    # PRD-309: 'internal_encrypted' | 'aws_secrets_manager' | 'azure_key_vault'
    source_kind = Column(String(32), nullable=False, default='internal_encrypted', server_default='internal_encrypted')
    # Non-secret vault reference metadata when source_kind != 'internal_encrypted'
    external_source_config = Column(JSONB().with_variant(JSON(), 'sqlite'), nullable=True)

    # Encrypted JSON blob of credential field values (NULL for external secret sources)
    # e.g., {"host": "localhost", "user": "postgres", "password": "secret"}
    encrypted_data = Column(Text, nullable=True)
    
    environment = Column(String(50), default='production', index=True)  # dev, staging, production
    description = Column(Text)
    tags = Column(JSON, default=list)  # For organization and filtering
    
    is_active = Column(Boolean, default=True, index=True)
    expires_at = Column(DateTime)  # Optional expiration
    
    # Testing status
    last_tested = Column(DateTime)
    test_status = Column(String(50))  # 'passed', 'failed', 'pending', 'not_tested'
    test_message = Column(Text)  # Test result message
    
    created_by = Column(String(255))
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())
    
    # Relationships
    credential_type = relationship("CredentialType", back_populates="credentials")
    # PRD-309 D8: audit logs are retained on credential deletion (DB FK ondelete='SET NULL')
    audit_logs = relationship("CredentialAuditLog", back_populates="credential", lazy='noload', passive_deletes=True)
    # Note: tool_assignments relationship removed - AgentToolAssignment.credential_id is optional and may not always reference credentials
    
    # Unique constraint: one credential name per environment
    __table_args__ = (
        CheckConstraint(
            "(source_kind = 'internal_encrypted' AND encrypted_data IS NOT NULL) "
            "OR (source_kind <> 'internal_encrypted' AND encrypted_data IS NULL AND external_source_config IS NOT NULL)",
            name='ck_credentials_source_kind_storage',
        ),
        {'extend_existing': True},
    )


class CredentialAuditLog(Base):
    """
    Audit log for credential operations.
    Tracks all access, modifications, and testing of credentials.
    Retained (PII-scrubbed) across GDPR workspace erasure (PRD-309 D8).
    """
    __tablename__ = 'credential_audit_logs'
    
    id = Column(Integer, primary_key=True, index=True)
    credential_id = Column(Integer, ForeignKey('credentials.id', ondelete='SET NULL'), nullable=True, index=True)
    workspace_id = Column(UUID(as_uuid=True), nullable=True, index=True)
    
    action = Column(String(50), nullable=False, index=True)  # created, updated, deleted, accessed, tested, resolve_external
    user_id = Column(String(255))
    actor_hash = Column(String(64), nullable=True)
    ip_address = Column(String(45))  # IPv4 or IPv6
    
    success = Column(Boolean)
    error_message = Column(Text)
    audit_metadata = Column('metadata', JSON)  # Additional context (renamed column to avoid SQLAlchemy reserved word)
    
    created_at = Column(DateTime, default=func.now(), index=True)
    
    # Relationships
    credential = relationship("Credential", back_populates="audit_logs")
    
    __table_args__ = (
        Index('ix_credential_audit_logs_workspace_created', 'workspace_id', 'created_at'),
        {'extend_existing': True},
    )


# ============================================================================
# Pydantic Models for API
# ============================================================================

class CredentialFieldType(str, Enum):
    """Field types for credential schemas (matching n8n)"""
    STRING = "string"
    PASSWORD = "password"  # Masked in UI
    NUMBER = "number"
    BOOLEAN = "boolean"
    OPTIONS = "options"  # Dropdown
    HIDDEN = "hidden"  # Not shown in UI (auto-populated)


class CredentialFieldDefinition(BaseModel):
    """Definition of a single field in a credential schema"""
    displayName: str = Field(..., description="Label shown in UI")
    name: str = Field(..., description="Internal field name")
    type: CredentialFieldType = Field(..., description="Field type")
    required: bool = Field(default=False, description="Is field required")
    default: Optional[Any] = Field(None, description="Default value")
    description: Optional[str] = Field(None, description="Help text for field")
    placeholder: Optional[str] = Field(None, description="Placeholder text")
    
    # Type-specific options
    typeOptions: Optional[Dict[str, Any]] = Field(None, description="Type-specific options")
    # For 'options' type: typeOptions = {options: [{name: 'Option 1', value: 'opt1'}, ...]}
    # For 'password' type: typeOptions = {password: true}
    
    # Conditional display
    displayOptions: Optional[Dict[str, Any]] = Field(None, description="When to show this field")
    
    model_config = ConfigDict(use_enum_values=True)


class CredentialTestEndpoint(BaseModel):
    """Configuration for testing a credential"""
    method: str = Field(..., description="Test method: 'api_call', 'connect', 'custom'")
    url: Optional[str] = Field(None, description="API endpoint for testing")
    headers: Optional[Dict[str, str]] = Field(None, description="Headers to send")
    description: Optional[str] = Field(None, description="What the test validates")


class CredentialTypeCreate(BaseModel):
    """Create a new credential type"""
    name: str = Field(..., min_length=1, max_length=255, description="Unique identifier")
    display_name: str = Field(..., description="Display name in UI")
    category: Optional[str] = Field(None, description="Category for organization")
    icon: Optional[str] = Field(None, description="Icon name")
    description: Optional[str] = Field(None, description="Description of credential type")
    schema_definition: List[CredentialFieldDefinition] = Field(..., description="Field definitions")
    test_endpoint: Optional[CredentialTestEndpoint] = Field(None, description="How to test credential")
    documentation_url: Optional[str] = Field(None, description="Link to documentation")
    is_system: bool = Field(default=False, description="System-defined type")


class CredentialTypeResponse(BaseModel):
    """Credential type response"""
    id: int
    name: str
    display_name: str
    category: Optional[str]
    icon: Optional[str]
    logo: Optional[str]  # Logo file path
    description: Optional[str]
    schema_definition: Any = Field(..., description="Field definitions")
    test_endpoint: Optional[Dict[str, Any]]
    documentation_url: Optional[str]
    is_system: bool
    is_active: bool
    created_at: datetime
    updated_at: datetime
    # PRD-318 US-303 (D3): server-computed use group for the Add list (all 425 remain active/editable).
    use_group: Optional[str] = None
    use_group_label: Optional[str] = None
    offer_in_add: bool = False
    
    @field_validator('schema_definition', mode='before')
    @classmethod
    def convert_schema_definition(cls, v):
        """Convert JSON to list if needed"""
        if isinstance(v, str):
            import json
            v = json.loads(v)
        
        if isinstance(v, dict):
            # If it's a JSON Schema object with 'properties', extract the properties as a list
            if 'properties' in v:
                properties = v['properties']
                required_fields = v.get('required', [])
                result = []
                for k, prop in properties.items():
                    field_def = {
                        'name': k,
                        'displayName': prop.get('title', k),
                        'type': prop.get('type', 'string'),
                        'required': k in required_fields,
                        'description': prop.get('description', '')
                    }
                    # Add any additional properties
                    for key, value in prop.items():
                        if key not in ['title', 'type', 'description']:
                            field_def[key] = value
                    result.append(field_def)
                return result
            else:
                return [v]  # Convert single dict to list
        elif isinstance(v, list):
            return v  # Already a list
        
        return v
    
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)


class CredentialCreate(BaseModel):
    """Create a new credential (internal encrypted or external cloud secret source)."""
    name: str = Field(..., min_length=1, max_length=255, description="User-friendly name")
    credential_type_id: int = Field(..., description="ID of credential type")
    source_kind: str = Field(
        default="internal_encrypted",
        description="internal_encrypted | aws_secrets_manager | azure_key_vault",
    )
    credential_data: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Credential field values (required for internal_encrypted; forbidden for external sources)",
    )
    external_source_config: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Non-secret vault reference metadata (required for external sources)",
    )
    environment: str = Field(default="production", description="Target environment")
    description: Optional[str] = Field(None, description="Description")
    tags: Optional[List[str]] = Field(default=[], description="Tags for organization")
    expires_at: Optional[datetime] = Field(None, description="Expiration date")


class CredentialUpdate(BaseModel):
    """Update an existing credential (server-side partial merge for internal_encrypted)."""
    name: Optional[str] = Field(None, description="New name")
    credential_data: Optional[Dict[str, Any]] = Field(None, description="Partial credential values to merge")
    clear_secrets: Optional[List[str]] = Field(None, description="Secret field names to clear on internal_encrypted")
    external_source_config: Optional[Dict[str, Any]] = Field(None, description="Updated non-secret vault reference config")
    description: Optional[str] = Field(None, description="Updated description")
    tags: Optional[List[str]] = Field(None, description="Updated tags")
    is_active: Optional[bool] = Field(None, description="Active status")
    expires_at: Optional[datetime] = Field(None, description="Expiration date")


class CredentialUse(BaseModel):
    """A workspace resource currently referencing a credential (PRD-309)."""
    kind: str
    id: str
    name: str
    href: Optional[str] = None


class CredentialResponse(BaseModel):
    """Credential response (never returns decrypted secret values — PRD-309 D3)."""
    id: int
    name: str
    credential_type_id: int
    credential_type_name: str
    credential_type_display_name: str
    source_kind: str = Field(default="internal_encrypted")
    external_source_config: Optional[Dict[str, Any]] = Field(default=None)
    environment: str
    description: Optional[str]
    tags: List[str]
    is_active: bool
    expires_at: Optional[datetime]
    last_tested: Optional[datetime]
    test_status: Optional[str]
    test_message: Optional[str]
    created_by: Optional[str]
    created_at: datetime
    updated_at: datetime
    
    # Metadata about credential (zero plaintext secret readback)
    has_credentials: bool = Field(default=True, description="Indicates credential data or vault reference exists")
    field_names: List[str] = Field(default=[], description="List of field names")
    plain_fields: Dict[str, Any] = Field(default_factory=dict, description="Non-secret field values only")
    secrets_set: List[str] = Field(default_factory=list, description="Names of secret fields currently populated")
    used_by: List[CredentialUse] = Field(default_factory=list, description="Resources referencing this credential")
    credential_data: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Deprecated: always None on PRD-309 responses; secrets are never returned over HTTP",
    )

    # Integration-bridge result (populated when saving a credential type that
    # has a backend bridge — e.g. Shopify → Composio). Frontend uses this to
    # show a "Connected" badge or open the OAuth popup.
    connection_status: Optional[str] = Field(default=None, description="connected|pending_oauth|unsupported|bridge_error")
    connection_id: Optional[str] = Field(default=None)
    auth_config_id: Optional[str] = Field(default=None)
    auth_scheme: Optional[str] = Field(default=None)
    oauth_redirect_url: Optional[str] = Field(default=None, description="If status=pending_oauth, open in popup")
    connection_error: Optional[str] = Field(default=None)

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)


class CredentialTestRequest(BaseModel):
    """Request to test a credential"""
    credential_id: int = Field(..., description="Credential to test")


class CredentialTestResponse(BaseModel):
    """Result of credential test"""
    success: bool
    status: Optional[str] = Field(default=None, description="passed | failed | not_tested | expired")
    message: str
    details: Optional[Dict[str, Any]] = None
    tested_at: datetime


class CredentialAuditLogResponse(BaseModel):
    """Audit log entry"""
    id: int
    credential_id: Optional[str] = None
    workspace_id: Optional[str] = None
    tool_id: Optional[str] = None
    action: str
    user_id: Optional[str] = None
    actor_hash: Optional[str] = None
    ip_address: Optional[str] = None
    success: Optional[bool] = None
    error_message: Optional[str] = None
    details: Optional[Dict[str, Any]] = Field(default=None, alias='metadata')
    created_at: datetime
    
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)


class CredentialResolveRequest(BaseModel):
    """Internal request to resolve credential (for service use)"""
    credential_id: Optional[int] = Field(None, description="Credential ID")
    credential_name: Optional[str] = Field(None, description="Credential name")
    environment: str = Field(default="production", description="Environment")
    service_name: str = Field(..., description="Requesting service name")


class CredentialResolveResponse(BaseModel):
    """Decrypted credential data (internal use only)"""
    credential_id: int
    credential_name: str
    credential_type: str
    data: Dict[str, Any]  # Decrypted credential values
    environment: str
    resolved_at: datetime

