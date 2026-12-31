"""PRD-322 Wave 1 (US-101) — Single stdlib-only source of truth for connection & credential specs.

Unifies:
* ``core.credentials.type_uses`` (Settings -> Credentials Add use groups and PRD-318 pruning)
* ``modules.tools.execution.setup_card`` (server-pinned A2UI ``setup_connection@1`` manifests)
* ``core.connections.registry`` (domain categories, provider kinds, capabilities)

STDLIB ONLY: chat seams (``consumers.chatbot.turn_parts``) and ``setup_card.py`` import this
directly without pulling SQLAlchemy, Postgres, or HTTP client libraries.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Mapping, Optional, Tuple

USE_GROUPS: Tuple[Tuple[str, str], ...] = (
    ("connectors", "Custom connectors"),
    ("source_control", "Source control"),
    ("sandboxes", "Coding sandboxes"),
    ("deploy_targets", "Deploy targets"),
    ("issue_tracking", "Issue tracking"),
    ("databases", "Databases"),
    ("telemetry", "Telemetry datasources"),
    ("ssh", "SSH"),
    ("shops_and_social", "Shops and social"),
    ("models", "AI models (install keys)"),
    ("mcp", "For an MCP server"),
)
USE_GROUP_LABELS: Dict[str, str] = dict(USE_GROUPS)


@dataclass(frozen=True)
class SetupFieldSpec:
    """One field rendered by the guided setup card."""

    name: str
    label: str
    kind: str  # "secret" | "secret_multiline" | "text" | "url"
    required: bool = True
    placeholder: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "kind": self.kind,
            "required": self.required,
            "placeholder": self.placeholder,
        }


@dataclass(frozen=True)
class SetupManifest:
    """Server-pinned guided setup instructions and form specification for one CredentialType."""

    credential_type: str
    display_name: str
    category: str
    deep_link_url: str
    deep_link_label: str
    setup_steps: Tuple[str, ...]
    required_scopes: Tuple[str, ...]
    fields: Tuple[SetupFieldSpec, ...]
    supports_vault_ref: bool = True

    def as_dict(self) -> Dict[str, Any]:
        return {
            "credential_type": self.credential_type,
            "display_name": self.display_name,
            "category": self.category,
            "deep_link_url": self.deep_link_url,
            "deep_link_label": self.deep_link_label,
            "setup_steps": list(self.setup_steps),
            "required_scopes": list(self.required_scopes),
            "fields": [f.as_dict() for f in self.fields],
            "supports_vault_ref": self.supports_vault_ref,
        }


@dataclass(frozen=True)
class ConnectionTypeSpec:
    """Declarative metadata uniting credential use group, guided setup, and connection registry."""

    type_name: str
    domain_category: str
    provider_kind: str  # "automatos_native" | "composio" | "mcp" | "openapi"
    capabilities: Tuple[str, ...]
    use_group: Optional[str]  # None when explicitly unoffered in Settings -> Credentials Add
    offer_in_add: bool = True
    edition_gate: Tuple[str, ...] = ("local", "saas", "enterprise")
    setup_manifest: Optional[SetupManifest] = None
    setup_aliases: Tuple[str, ...] = ()
    supports_vault_ref: bool = True


_DOCKER_SANDBOXES_MANIFEST = SetupManifest(
    credential_type="docker_sandboxes",
    display_name="Docker Sandboxes",
    category="sandbox",
    deep_link_url="https://app.docker.com/settings/personal-access-tokens",
    deep_link_label="Open Docker Personal Access Tokens",
    setup_steps=(
        "Open Docker Personal Access Tokens and click Generate new token.",
        "Give it a descriptive name (e.g. Automatos PDLC) with Read & Write sandbox permissions.",
        "Copy the generated token (dckr_pat_...) and paste it into the secure field below.",
    ),
    required_scopes=("sandbox:run", "repo:read"),
    fields=(
        SetupFieldSpec("token", "Docker Personal Access Token", "secret", True, "dckr_pat_..."),
        SetupFieldSpec("org", "Docker Namespace / Org (optional)", "text", False, "my-org"),
        SetupFieldSpec("mode", "Execution mode (cloud or local)", "text", False, "cloud"),
    ),
)

_CLOUDFLARE_SANDBOX_MANIFEST = SetupManifest(
    credential_type="cloudflare_sandbox",
    display_name="Cloudflare Sandbox Worker",
    category="sandbox",
    deep_link_url="https://dash.cloudflare.com/profile/api-tokens",
    deep_link_label="Open Cloudflare API Tokens",
    setup_steps=(
        "Open Cloudflare API Tokens and create a token scoped to your Sandbox Worker.",
        "Copy your Worker endpoint URL (https://<worker>.workers.dev) and Account ID.",
        "Paste the API token and endpoint details into the encrypted form below.",
    ),
    required_scopes=("Workers Scripts:Edit", "Account Settings:Read"),
    fields=(
        SetupFieldSpec("api_token", "Cloudflare API Token", "secret", True, "Paste token"),
        SetupFieldSpec("worker_url", "Sandbox Worker URL", "url", True, "https://sandbox.example.workers.dev"),
        SetupFieldSpec("account_id", "Cloudflare Account ID", "text", True, "32-char account id"),
    ),
)

_GITHUB_APP_MANIFEST = SetupManifest(
    credential_type="github_app",
    display_name="GitHub App",
    category="source_control",
    deep_link_url="https://github.com/settings/apps",
    deep_link_label="Open GitHub App Settings",
    setup_steps=(
        "Open GitHub App Settings, select your app, and note the App ID and Installation ID.",
        "Generate a private key (.pem) if you have not already downloaded one.",
        "Paste the IDs and private key below — Automatos encrypts the key in your workspace vault.",
    ),
    required_scopes=("Contents:Read & Write", "Pull requests:Read & Write", "Checks:Read & Write"),
    fields=(
        SetupFieldSpec("app_id", "GitHub App ID", "text", True, "123456"),
        SetupFieldSpec("installation_id", "Installation ID", "text", True, "78901234"),
        SetupFieldSpec("private_key_pem", "Private Key (PEM)", "secret_multiline", True, "-----BEGIN RSA PRIVATE KEY-----"),
    ),
)

_JIRA_API_TOKEN_MANIFEST = SetupManifest(
    credential_type="jira_api_token",
    display_name="Jira API Token",
    category="issue_tracking",
    deep_link_url="https://id.atlassian.com/manage-profile/security/api-tokens",
    deep_link_label="Open Atlassian API Tokens",
    setup_steps=(
        "Open Atlassian API Tokens and click Create API token.",
        "Label it for Automatos and copy the token once shown.",
        "Enter your Jira site URL, account email, and token below.",
    ),
    required_scopes=("read:jira-work", "write:jira-work"),
    fields=(
        SetupFieldSpec("site_url", "Jira Site URL", "url", True, "https://your-org.atlassian.net"),
        SetupFieldSpec("email", "Atlassian Account Email", "text", True, "you@company.com"),
        SetupFieldSpec("api_token", "Jira API Token", "secret", True, "ATATT3x..."),
    ),
)

_GOOGLE_FIREBASE_HOSTING_MANIFEST = SetupManifest(
    credential_type="google_firebase_hosting",
    display_name="Google Firebase Hosting",
    category="deploy_target",
    deep_link_url="https://console.firebase.google.com/",
    deep_link_label="Open Firebase Console",
    setup_steps=(
        "Open Firebase Console and create or select a project on the $0 Spark plan (click Continue once to accept Firebase Terms of Service).",
        "In Google Cloud IAM -> Service Accounts, create a service account with the Firebase Hosting Admin (roles/firebasehosting.admin) role and download a JSON key.",
        "Enter your Firebase Project ID, Hosting Site ID (defaults to Project ID), and paste the Service Account JSON below — or use Google OAuth sign-in if enabled.",
    ),
    required_scopes=("roles/firebasehosting.admin",),
    fields=(
        SetupFieldSpec("project_id", "Firebase Project ID", "text", True, "my-project-12345"),
        SetupFieldSpec("site_id", "Hosting Site ID (defaults to Project ID)", "text", False, "my-project-12345"),
        SetupFieldSpec(
            "service_account_json",
            "Service Account JSON",
            "secret_multiline",
            True,
            '{"type": "service_account", "project_id": "...", ...}',
        ),
    ),
    supports_vault_ref=True,
)

_AWS_AMPLIFY_HOSTING_MANIFEST = SetupManifest(
    credential_type="aws_amplify_hosting",
    display_name="AWS Amplify Hosting",
    category="deploy_target",
    deep_link_url="https://console.aws.amazon.com/amplify/home",
    deep_link_label="Open AWS Amplify Console",
    setup_steps=(
        "Launch the Automatos AWS CloudFormation stack in an SCP-allowed region (for example eu-north-1) to create an Amplify app, preview/main branches, and a least-privilege IAM Role with zero S3 permissions.",
        "Copy the DeployRoleArn and AmplifyAppId outputs from CloudFormation (or enter your existing Amplify App ID and scoped IAM Access Keys for local installs).",
        "Enter your AWS region, App ID, and role or IAM keys below — Automatos pins these coordinates to your workspace credential.",
    ),
    required_scopes=(
        "amplify:GetApp",
        "amplify:GetBranch",
        "amplify:CreateDeployment",
        "amplify:StartDeployment",
        "amplify:GetJob",
    ),
    fields=(
        SetupFieldSpec("region", "AWS Region", "text", True, "eu-north-1"),
        SetupFieldSpec("app_id", "Amplify App ID", "text", True, "d1234567890abc"),
        SetupFieldSpec("auth_mode", "Auth Mode (assume_role or iam_keys)", "text", False, "assume_role"),
        SetupFieldSpec(
            "role_arn",
            "Cross-Account IAM Role ARN",
            "text",
            False,
            "arn:aws:iam::123456789012:role/AutomatosAmplifyDeploy",
        ),
        SetupFieldSpec("access_key_id", "IAM Access Key ID (local fallback)", "text", False, "AKIA..."),
        SetupFieldSpec("secret_access_key", "IAM Secret Access Key (local fallback)", "secret", False, "Paste secret key"),
        SetupFieldSpec("preview_branch", "Preview Branch Name", "text", False, "preview"),
        SetupFieldSpec("live_branch", "Live Branch Name", "text", False, "main"),
        SetupFieldSpec("custom_domain", "Custom Domain (optional)", "text", False, "www.example.com"),
    ),
    supports_vault_ref=True,
)

CONNECTION_TYPE_SPECS: Tuple[ConnectionTypeSpec, ...] = (
    # Custom connectors (Partner Pack v2 supported types)
    ConnectionTypeSpec("generic_api", "custom_api", "openapi", ("actions",), "connectors"),
    ConnectionTypeSpec("http_basic_auth", "custom_api", "openapi", ("actions",), "connectors"),
    ConnectionTypeSpec(
        "github_app",
        "git_and_code",
        "automatos_native",
        ("actions", "data_source"),
        "connectors",
        setup_manifest=_GITHUB_APP_MANIFEST,
        setup_aliases=("github",),
    ),
    # Native source control (PRD-323 Wave 3: GitLab MR parity)
    ConnectionTypeSpec(
        "gitlab_api",
        "git_and_code",
        "automatos_native",
        ("actions", "data_source"),
        "source_control",
    ),
    # Coding sandboxes (Track C BYO drivers)
    ConnectionTypeSpec(
        "docker_sandboxes",
        "cloud_and_sandboxes",
        "automatos_native",
        ("sandbox",),
        "sandboxes",
        setup_manifest=_DOCKER_SANDBOXES_MANIFEST,
        setup_aliases=("docker", "docker_sandbox", "docker_remote", "sbx"),
    ),
    ConnectionTypeSpec(
        "cloudflare_sandbox",
        "cloud_and_sandboxes",
        "automatos_native",
        ("sandbox",),
        "sandboxes",
        setup_manifest=_CLOUDFLARE_SANDBOX_MANIFEST,
        setup_aliases=("cloudflare", "cf_sandbox"),
    ),
    # Deploy targets (PRD-322 Wave 2, PRD-327 Wave 2)
    ConnectionTypeSpec(
        "google_firebase_hosting",
        "cloud_and_sandboxes",
        "automatos_native",
        ("deploy_target",),
        "deploy_targets",
        setup_manifest=_GOOGLE_FIREBASE_HOSTING_MANIFEST,
        setup_aliases=("firebase", "firebase_hosting", "google_firebase"),
        supports_vault_ref=True,
    ),
    ConnectionTypeSpec(
        "aws_amplify_hosting",
        "cloud_and_sandboxes",
        "automatos_native",
        ("deploy_target",),
        "deploy_targets",
        setup_manifest=_AWS_AMPLIFY_HOSTING_MANIFEST,
        setup_aliases=("amplify", "aws_amplify", "amplify_hosting"),
        supports_vault_ref=True,
    ),
    # Issue tracking (guided setup)
    ConnectionTypeSpec(
        "jira_api_token",
        "work_and_ticketing",
        "automatos_native",
        ("actions",),
        "issue_tracking",
        setup_manifest=_JIRA_API_TOKEN_MANIFEST,
        setup_aliases=("jira",),
    ),
    # Databases
    ConnectionTypeSpec("postgres_credentials", "databases", "automatos_native", ("data_source",), "databases"),
    ConnectionTypeSpec("postgres", "databases", "automatos_native", ("data_source",), "databases"),
    ConnectionTypeSpec("mysql_credentials", "databases", "automatos_native", ("data_source",), "databases"),
    ConnectionTypeSpec("mySql", "databases", "automatos_native", ("data_source",), "databases"),
    # Telemetry datasources
    ConnectionTypeSpec("telemetry_bearer_token", "observability", "automatos_native", ("data_source",), "telemetry"),
    ConnectionTypeSpec("telemetry_basic_auth", "observability", "automatos_native", ("data_source",), "telemetry"),
    ConnectionTypeSpec("telemetry_custom_header", "observability", "automatos_native", ("data_source",), "telemetry"),
    # SSH
    ConnectionTypeSpec("ssh_credentials", "cloud_and_sandboxes", "automatos_native", ("actions",), "ssh"),
    ConnectionTypeSpec("sshPassword", "cloud_and_sandboxes", "automatos_native", ("actions",), "ssh"),
    ConnectionTypeSpec("sftp", "cloud_and_sandboxes", "automatos_native", ("actions",), "ssh"),
    # Shops and social
    ConnectionTypeSpec("shopifyAccessTokenApi", "commerce_and_finance", "automatos_native", ("actions", "data_source"), "shops_and_social"),
    ConnectionTypeSpec("shopifyOAuth2Api", "commerce_and_finance", "automatos_native", ("actions", "data_source"), "shops_and_social"),
    ConnectionTypeSpec("linkedInCommunityManagementOAuth2Api", "commerce_and_finance", "automatos_native", ("actions",), "shops_and_social"),
    # Install-level AI model keys (offered only in install_workspace_id)
    ConnectionTypeSpec("openai_api", "ai_models", "automatos_native", ("model",), "models"),
    ConnectionTypeSpec("anthropic_api", "ai_models", "automatos_native", ("model",), "models"),
    ConnectionTypeSpec("huggingface_api", "ai_models", "automatos_native", ("model",), "models"),
    ConnectionTypeSpec("aws_bedrock_api", "ai_models", "automatos_native", ("model",), "models"),
    ConnectionTypeSpec("xai_api", "ai_models", "automatos_native", ("model",), "models"),
    # Explicitly excluded from Settings -> Credentials Add (PRD-318 §7, US-303.4)
    ConnectionTypeSpec("oauth2_app_connection", "custom_api", "openapi", ("actions",), None, offer_in_add=False),
    ConnectionTypeSpec("mtls_client_cert", "custom_api", "openapi", ("actions",), None, offer_in_add=False),
    ConnectionTypeSpec("aws_iam_workload_identity", "cloud_and_sandboxes", "automatos_native", ("actions",), None, offer_in_add=False),
    ConnectionTypeSpec("slack_api", "email_and_messaging", "automatos_native", ("channel", "notifications"), None, offer_in_add=False),
)


def spec_by_type_name() -> Mapping[str, ConnectionTypeSpec]:
    """Map canonical credential type name -> ConnectionTypeSpec."""
    return {spec.type_name: spec for spec in CONNECTION_TYPE_SPECS}


def types_in_group(group_key: str) -> FrozenSet[str]:
    """Return all offered credential type names belonging to ``group_key``."""
    return frozenset(
        spec.type_name
        for spec in CONNECTION_TYPE_SPECS
        if spec.offer_in_add and spec.use_group == group_key
    )


def explicit_type_to_group() -> Dict[str, str]:
    """Return canonical type_name -> use_group for every offered explicit spec."""
    return {
        spec.type_name: spec.use_group
        for spec in CONNECTION_TYPE_SPECS
        if spec.offer_in_add and spec.use_group is not None
    }


def unoffered_explicit_types() -> FrozenSet[str]:
    """Return explicit types intentionally excluded from Settings -> Credentials Add."""
    return frozenset(spec.type_name for spec in CONNECTION_TYPE_SPECS if not spec.offer_in_add)


def setup_manifests_map() -> Dict[str, SetupManifest]:
    """Return canonical credential_type -> SetupManifest for guided setup cards."""
    return {
        spec.type_name: spec.setup_manifest
        for spec in CONNECTION_TYPE_SPECS
        if spec.setup_manifest is not None
    }


def setup_aliases_map() -> Dict[str, str]:
    """Return normalized alias -> canonical credential_type for guided setup cards."""
    aliases: Dict[str, str] = {}
    for spec in CONNECTION_TYPE_SPECS:
        if spec.setup_manifest is None:
            continue
        for alias in spec.setup_aliases:
            aliases[alias] = spec.type_name
    return aliases


__all__ = [
    "CONNECTION_TYPE_SPECS",
    "ConnectionTypeSpec",
    "SetupFieldSpec",
    "SetupManifest",
    "USE_GROUPS",
    "USE_GROUP_LABELS",
    "explicit_type_to_group",
    "setup_aliases_map",
    "setup_manifests_map",
    "spec_by_type_name",
    "types_in_group",
    "unoffered_explicit_types",
]
