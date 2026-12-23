"""PRD-287 §4.5 (US-304): Settings → Models shows the endpoint or address saved with a key.

``ApiKeyOut`` carries ``base_url`` for the people who manage keys (``with_words``) and ``None`` for
everyone else, so a member never reads an install's or a workspace's private endpoint.
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import api.user_api_keys as uak

ADDRESS = "https://example-resource.openai.azure.com"


def _row(base_url):
    return SimpleNamespace(id=1, provider="azure", display_name=None, encrypted_key="sk-test-0000000000",
                           is_active=True, last_used_at=None, usage_count=0, created_at=datetime(2026, 1, 1),
                           base_url=base_url)


def _out(row, with_words):
    return uak._row_to_out(row, SimpleNamespace(decrypt=lambda stored: stored), with_words=with_words)


def test_a_key_manager_reads_the_endpoint_saved_with_the_key():
    assert _out(_row(ADDRESS), with_words=True).base_url == ADDRESS


def test_anyone_else_reads_no_endpoint():
    assert _out(_row(ADDRESS), with_words=False).base_url is None


def test_a_key_saved_without_an_endpoint_reads_none():
    assert _out(_row(None), with_words=True).base_url is None
