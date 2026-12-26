"""Zero-dependency secret scrubber for structured and console logs.

Removes bearer/basic tokens, Automatos API/session/device/git-proxy keys,
provider and VCS tokens, standalone JWTs, Cookie/Set-Cookie values, Telegram bot
tokens, URI credentials, PEM private keys, and inline/JSON secret key-value
pairs before messages, tracebacks, or extra log context leave the process.

Imports only Python stdlib so logging setup can load it before app config.
"""
from __future__ import annotations

import re

REDACTED = "[REDACTED]"

_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # PEM private keys (complete or truncated; always terminates at END or end-of-string in one pass)
    re.compile(r"-----BEGIN [A-Z0-9 ]{0,32}PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]{0,32}PRIVATE KEY-----|$)"),
    # Automatos keys & tokens (server keys, public keys, mobile device, session, git proxy, webhook)
    re.compile(r"\b(?:ak_srv|ak_pub|amd|ams|gtok|amw)_[A-Za-z0-9._-]{8,}\b"),
    # Provider & VCS tokens
    re.compile(r"\b(?:sk|pk)_(?:live|test)_[A-Za-z0-9]{12,}\b"),
    re.compile(r"\bsk-(?:ant-|proj-|or-v1-)?[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    # Standalone JWTs (header.payload.signature; boundary prevents restarts inside base64url runs)
    re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])"),
)

_GROUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Authorization headers (plain text, HTTP headers, JSON/dict reprs)
    re.compile(r"(?i)((?:proxy-)?authorization['\"]?\s{0,8}[:=]\s{0,8}['\"]?(?:bearer|basic|token)\s{1,8})[^\s\"',;}]+"),
    re.compile(r"(?i)(\bbearer\s{1,8})[A-Za-z0-9._~+/=-]{12,}"),
    # Cookie / Set-Cookie headers
    re.compile(r"(?i)((?:set-)?cookie['\"]?\s{0,8}[:=]\s{0,8}['\"]?)[^\r\n\"',}]+"),
    # x-api-key / x-automatos-* headers (plain or JSON/dict)
    re.compile(r"(?i)((?:x-api-key|x-automatos-[a-z-]{1,40})['\"]?\s{0,8}[:=]\s{0,8}['\"]?)[^\s\"',;}]+"),
    # Telegram bot URL tokens (/bot<id>:<token>/)
    re.compile(r"(?i)(/bot\d{1,20}:)[^/\s\"']+"),
    # Credentials embedded in URLs (anchored + bounded to avoid quadratic backtracking; preserves '@')
    re.compile(r"(?i)((?<![a-z0-9+.-])[a-z][a-z0-9+.-]{0,24}://[^/\s:@]{0,128}:)[^/\s@]{1,2048}(?=@)"),
    # Prefix-aware secret assignments across JSON, dict reprs, env dumps, and query strings.
    # Quoted values (including spaces, leading '&', and escaped quotes) are handled separately
    # from unquoted query/env values so secret text is redacted in full.
    re.compile(
        r'(?i)((?<![A-Za-z0-9_.-])(?:[A-Za-z0-9_.-]{0,64}[_.-])?'
        r'(?:password|passwd|client_secret|api[_-]?key|access[_-]?token|refresh[_-]?token|'
        r'auth[_-]?token|id[_-]?token|session[_-]?token|private[_-]?key|encryption[_-]?key|'
        r'signing[_-]?key|webhook[_-]?secret|runner[_-]?token|internal[_-]?token|secret|token)'
        r'["\']?\s{0,8}[:=]\s{0,8}")'
        r'(?:[^"\\\r\n]|\\.){1,4096}(?=")'
    ),
    re.compile(
        r"(?i)((?<![A-Za-z0-9_.-])(?:[A-Za-z0-9_.-]{0,64}[_.-])?"
        r"(?:password|passwd|client_secret|api[_-]?key|access[_-]?token|refresh[_-]?token|"
        r"auth[_-]?token|id[_-]?token|session[_-]?token|private[_-]?key|encryption[_-]?key|"
        r"signing[_-]?key|webhook[_-]?secret|runner[_-]?token|internal[_-]?token|secret|token)"
        r"[\"']?\s{0,8}[:=]\s{0,8}')"
        r"(?:[^'\\\r\n]|\\.){1,4096}(?=')"
    ),
    re.compile(
        r'(?i)((?<![A-Za-z0-9_.-])(?:[A-Za-z0-9_.-]{0,64}[_.-])?'
        r'(?:password|passwd|client_secret|api[_-]?key|access[_-]?token|refresh[_-]?token|'
        r'auth[_-]?token|id[_-]?token|session[_-]?token|private[_-]?key|encryption[_-]?key|'
        r'signing[_-]?key|webhook[_-]?secret|runner[_-]?token|internal[_-]?token|secret|token)'
        r'["\']?\s{0,8}[:=]\s{0,8})(?!["\'])'
        r'[^\s"\'&;,)}]+'
    ),
)

# Non-secret operational and LLM telemetry keys whose values should never be blanked by key name.
_SAFE_CONTEXT_KEYS = frozenset({
    "module", "function", "lineno", "logger", "method",
    "request_id", "correlation_id", "workspace_id", "user_id",
    "agent_id", "workflow_id", "run_id", "tenant_id", "task_id", "trace_id", "job_id",
    "fingerprint", "stack_hash",
    "tokens_in", "tokens_out", "prompt_tokens", "completion_tokens",
    "total_tokens", "max_tokens", "token_count",
})

_SENSITIVE_KEY_TOKENS = (
    "secret", "password", "passwd", "token", "api_key", "private_key",
    "encryption_key", "signing_key", "authorization", "cookie",
)


def redact_log_secrets(text: str) -> str:
    """Return ``text`` with known secret shapes replaced by ``[REDACTED]``."""
    if not text:
        return text
    cleaned = text
    for pattern in _VALUE_PATTERNS:
        cleaned = pattern.sub(REDACTED, cleaned)
    for pattern in _GROUP_PATTERNS:
        cleaned = pattern.sub(r"\1" + REDACTED, cleaned)
    return cleaned


def redact_context_value(key: str, value: str) -> str:
    """Scrub a structured log context value unless ``key`` is safe metadata."""
    if key in _SAFE_CONTEXT_KEYS:
        return value
    normalized = key.lower().replace("-", "_")
    if any(tok in normalized for tok in _SENSITIVE_KEY_TOKENS):
        return REDACTED
    return redact_log_secrets(value)
