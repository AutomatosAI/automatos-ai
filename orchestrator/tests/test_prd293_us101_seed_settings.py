"""PRD-293 US-101: the seed holds only install-wide settings something reads.

The seed runs on a fake session (a fresh install: no stored row, so it adds each one) with no install
model lock. In every category the story touched it holds exactly the kept keys below, and none of the
50 removed ones. Both lists are written out here on purpose: a removed setting added back to the seed,
or a new key in one of these categories, fails this test until the list is changed with it.

``orchestrator_llm`` and ``system_llm`` still hold ``top_p``, ``frequency_penalty`` and
``presence_penalty``: their removal waits on the owner.

PURE: no database.
"""
from __future__ import annotations

import pytest

import core.seeds.seed_system_settings as seed_module
from config import config

REMOVED = [
    ("general", "environment"),
    ("general", "log_level"),
    ("general", "deploy_host"),
    ("general", "deploy_port"),
    ("general", "deploy_user"),
    ("general", "deploy_key_path"),
    ("general", "deploy_enabled"),
    ("general", "nextauth_secret"),
    ("general", "nextauth_url"),
    ("general", "next_public_api_url"),
    ("orchestrator_llm", "timeout_seconds"),
    ("orchestrator_llm", "max_retries"),
    ("system_llm", "timeout_seconds"),
    ("system_llm", "max_retries"),
    ("embeddings", "max_seq_length"),
    ("embeddings", "chunk_overlap"),
    ("embeddings", "vector_store_type"),
    ("system_logging", "log_file_path"),
    ("system_logging", "log_max_size"),
    ("system_logging", "log_backup_count"),
    ("system_logging", "log_rotation_interval"),
    ("system_logging", "log_retention_days"),
    ("system_logging", "log_compress"),
    ("system_logging", "log_buffer_size"),
    ("system_logging", "log_flush_interval"),
    ("system_logging", "log_async"),
    ("system_logging", "log_queue_size"),
    ("api_rate_limiting", "enabled"),
    ("api_rate_limiting", "burst_limit"),
    ("api_rate_limiting", "recovery_time"),
    ("api_rate_limiting", "skip_successful_requests"),
    ("api_rate_limiting", "skip_failed_requests"),
    ("api_rate_limiting", "storage_backend"),
    ("api_rate_limiting", "cleanup_interval"),
    ("api_rate_limiting", "max_keys"),
    ("api_rate_limiting", "key_expiry"),
    ("backend_api_keys", "api_key"),
    ("backend_api_keys", "api_port"),
    ("backend_api_keys", "api_url"),
    ("backend_api_keys", "api_key_length"),
    ("backend_api_keys", "api_key_expiry"),
    ("backend_api_keys", "max_api_keys_per_user"),
    ("backend_api_keys", "api_key_prefix"),
    ("backend_api_keys", "api_timeout"),
    ("backend_api_keys", "api_retry_attempts"),
    ("backend_api_keys", "api_rate_limit_per_key"),
    ("backend_api_keys", "api_monitoring_enabled"),
    ("llm_cost_audit", "enabled"),
    ("llm_cost_audit", "log_every_call"),
    ("coordinator", "task_max_tool_iterations"),
]

KEPT = {
    "general": ["coordinator_consistency_check_enabled", "memory_store_max_chars"],
    "orchestrator_llm": [
        "provider", "model", "temperature", "max_tokens", "top_p", "frequency_penalty", "presence_penalty",
        "credential_name_openai", "credential_name_anthropic", "credential_name_google",
        "credential_name_azure", "credential_name_huggingface",
    ],
    "system_llm": ["provider", "model", "temperature", "max_tokens", "top_p", "frequency_penalty", "presence_penalty"],
    "embeddings": [
        "provider", "model", "dimensions", "chunk_size", "cache_dir", "rerank_enabled", "rerank_model",
        "rag_upload_prior", "rag_recency_prior",
    ],
    "system_logging": ["log_level", "log_format"],
    "api_rate_limiting": ["requests_per_minute", "server_key_requests_per_minute"],  # US-202 names (US-306)
    "backend_api_keys": ["cohere_api_key"],
    "llm_cost_audit": ["mission_budget_alert_usd", "spend_ceiling_usd"],  # US-110: the daily spend limit
    "coordinator": [],
}


class _Query:
    def filter(self, *_clauses):
        return self

    def first(self):
        return None

    def all(self):
        return []


class _Session:
    """A fresh install: no stored row, so the seed adds each one."""

    def __init__(self):
        self.added = []

    def query(self, _model):
        return _Query()

    def add(self, obj):
        self.added.append(obj)

    def commit(self):
        pass

    def rollback(self):
        pass


@pytest.fixture
def seeded(monkeypatch) -> list:
    """(category, key) of every row a fresh, unlocked seed adds, in order."""
    monkeypatch.setattr(seed_module, "active_seed_policy", lambda: None)
    db = _Session()
    seed_module.seed_system_settings(db)
    return [(row.category, row.key) for row in db.added]


def test_the_two_lists_are_the_stories_fifty_removed_and_never_overlap():
    assert len(REMOVED) == len(set(REMOVED)) == 50
    assert set(REMOVED).isdisjoint({(category, key) for category, keys in KEPT.items() for key in keys})
    assert {category for category, _key in REMOVED} == set(KEPT)


def test_the_seed_holds_none_of_the_removed_settings(seeded):
    assert sorted(set(seeded) & set(REMOVED)) == []


@pytest.mark.parametrize("category", sorted(KEPT))
def test_each_touched_category_holds_exactly_its_kept_settings(seeded, category):
    assert sorted(key for cat, key in seeded if cat == category) == sorted(KEPT[category])


def test_the_mission_task_budget_property_is_gone_from_config():
    assert not hasattr(type(config), "COORDINATOR_TASK_MAX_TOOL_ITERATIONS")
