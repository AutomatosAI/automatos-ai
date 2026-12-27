"""Track B (IDEA-068): Server-pinned guided setup manifests & ``setup_connection@1`` turn part.

No secret ever passes through chat, tool arguments, or ``Message.parts``. Every external deep-link
URL, setup checklist, required scope list, and form field list is rebuilt exclusively from the
server-pinned ``SETUP_MANIFESTS`` registry (never from model or user tool arguments) so prompt
injection cannot inject phishing URLs or arbitrary form destinations.

Stdlib only: chat seams (``consumers.chatbot.turn_parts``) import this directly.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Mapping, Optional, Tuple
from urllib.parse import urlparse

from modules.tools.execution.key_card import LABEL_MAX, REASON_MAX, looks_like_a_key, one_line

SHOW_SETUP_CARD = "platform_show_setup_card"
SETUP_CONNECTION_PART = "setup_connection@1"
SETUP_CARD_NAME = "the setup card"
SLOT_NAME_MAX = 64
_SLOT_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")

SETUP_SECRET_IN_CHAT = (
    "I can't take credentials or tokens in the chat. Use the guided setup card below to paste them "
    "directly into your encrypted workspace vault — call this again with only credential_type (and "
    "optional slot_name)."
)

_URL_IN_TEXT_RE = re.compile(r"(?:https?://|://|\bwww\.)", re.I)

ALLOWED_DEEP_LINK_HOSTS: FrozenSet[str] = frozenset({
    "app.docker.com",
    "dash.cloudflare.com",
    "github.com",
    "id.atlassian.com",
})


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


SETUP_MANIFESTS: Mapping[str, SetupManifest] = {
    "docker_sandboxes": SetupManifest(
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
    ),
    "cloudflare_sandbox": SetupManifest(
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
    ),
    "github_app": SetupManifest(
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
    ),
    "jira_api_token": SetupManifest(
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
    ),
}

_ALIASES: Mapping[str, str] = {
    "docker": "docker_sandboxes",
    "docker_sandbox": "docker_sandboxes",
    "docker_remote": "docker_sandboxes",
    "sbx": "docker_sandboxes",
    "cloudflare": "cloudflare_sandbox",
    "cf_sandbox": "cloudflare_sandbox",
    "github": "github_app",
    "jira": "jira_api_token",
}


def normalize_credential_type(raw: Any) -> Optional[str]:
    """Normalize a requested credential type slug to one of the server-pinned manifest keys."""
    if not isinstance(raw, str):
        return None
    slug = raw.strip().lower().replace("-", "_").replace(" ", "_")
    canonical = _ALIASES.get(slug, slug)
    return canonical if canonical in SETUP_MANIFESTS else None


ALLOWED_DEEP_LINK_URLS: FrozenSet[str] = frozenset(m.deep_link_url for m in SETUP_MANIFESTS.values())


def is_allowed_deep_link(url: Any) -> bool:
    """True only for exact server-pinned HTTPS setup URLs with no userinfo, port, query, or fragment."""
    if not isinstance(url, str) or not url.strip():
        return False
    cleaned = url.strip()
    if cleaned not in ALLOWED_DEEP_LINK_URLS:
        return False
    parsed = urlparse(cleaned)
    return (
        parsed.scheme == "https"
        and parsed.hostname in ALLOWED_DEEP_LINK_HOSTS
        and "@" not in parsed.netloc
        and parsed.port is None
        and not parsed.query
        and not parsed.fragment
    )


def sanitize_reason(raw: Any) -> Optional[str]:
    """Return a clean one-line reason with no secret shapes and no embedded URLs."""
    text = one_line(raw, REASON_MAX)
    if text is None or looks_like_a_key(text) or _URL_IN_TEXT_RE.search(text):
        return None
    return text


def sanitize_slot_name(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > SLOT_NAME_MAX or not _SLOT_RE.fullmatch(cleaned):
        return None
    return None if looks_like_a_key(cleaned) else cleaned


def setup_card_part(card: Any) -> Optional[Dict[str, Any]]:
    """Build a verified ``setup_connection@1`` turn part solely from the server-pinned manifest.

    Any URL, field list, or scope list carried in ``card`` is discarded and rebuilt from
    ``SETUP_MANIFESTS`` to prevent prompt-injected phishing links or secret exfiltration.
    """
    if not isinstance(card, Mapping):
        return None
    canonical = normalize_credential_type(card.get("credential_type"))
    if canonical is None:
        return None
    manifest = SETUP_MANIFESTS[canonical]
    if not is_allowed_deep_link(manifest.deep_link_url):
        return None
    raw_reason = one_line(card.get("reason"), REASON_MAX)
    if raw_reason is not None and looks_like_a_key(raw_reason):
        return None
    reason = sanitize_reason(raw_reason)
    slot_name = sanitize_slot_name(card.get("slot_name"))
    display = one_line(manifest.display_name, LABEL_MAX) or canonical
    return {
        "type": SETUP_CONNECTION_PART,
        **manifest.as_dict(),
        "display_name": display,
        "slot_name": slot_name,
        "reason": reason,
    }


__all__ = [
    "ALLOWED_DEEP_LINK_HOSTS",
    "ALLOWED_DEEP_LINK_URLS",
    "SETUP_CARD_NAME",
    "SETUP_CONNECTION_PART",
    "SETUP_MANIFESTS",
    "SETUP_SECRET_IN_CHAT",
    "SHOW_SETUP_CARD",
    "SLOT_NAME_MAX",
    "SetupFieldSpec",
    "SetupManifest",
    "is_allowed_deep_link",
    "normalize_credential_type",
    "sanitize_reason",
    "sanitize_slot_name",
    "setup_card_part",
]
