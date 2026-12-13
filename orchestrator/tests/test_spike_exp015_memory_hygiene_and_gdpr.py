"""EXP-015 spike tests: pre-memory secret/PII scrubbing, write-path provenance gating, and GDPR -1 sentinel detection."""
from __future__ import annotations

from modules.memory.storage_hygiene import can_promote_to_shared_memory, scrub_before_memory_write
from services.gdpr_service import _failed_steps


def test_scrub_before_memory_write_strips_secrets_signed_urls_and_pii():
    raw = (
        "Use Authorization: Bearer fake-token-1234567890 with "
        "https://alice:secretpass@s3.example.com/file?X-Amz-Signature=deadbeef&api_key=mykey123 "
        "and contact alice@bank.example (SSN 123-45-6789, IBAN GB29NWBK60161331926819)."
    )
    res = scrub_before_memory_write(raw)
    assert "fake-token-1234567890" not in res.text
    assert "secretpass" not in res.text
    assert "deadbeef" not in res.text
    assert "mykey123" not in res.text
    assert "alice@bank.example" not in res.text
    assert "123-45-6789" not in res.text
    assert "GB29NWBK60161331926819" not in res.text
    assert set(res.redacted_kinds) >= {"bearer_token", "url_userinfo", "url_secret_param", "email", "ssn", "iban"}


def test_write_path_provenance_gate_fails_closed_on_missing_or_untrusted_sources():
    assert can_promote_to_shared_memory(None) == (False, "missing_provenance")
    assert can_promote_to_shared_memory({}) == (False, "missing_provenance")
    assert can_promote_to_shared_memory({"source_type": "web_fetch"})[0] is False
    assert can_promote_to_shared_memory({"source_type": "mcp_tool_output"})[0] is False
    assert can_promote_to_shared_memory({"source_type": "direct_user", "tainted": True})[0] is False
    assert can_promote_to_shared_memory({"source_type": "direct_user"}) == (True, "trusted_source:direct_user")
    assert can_promote_to_shared_memory({"source_type": "web_fetch", "human_verified": True}) == (True, "human_verified")


def test_gdpr_failed_steps_flags_minus_one_table_sentinel():
    failed = _failed_steps(
        {"field_memory": 1, "durable_memory": 2},
        {"workspace_row_deleted": True, "rows_deleted": {"chats": 5, "messages": -1}, "s3_errors": []},
    )
    assert "sql_tables" in failed
