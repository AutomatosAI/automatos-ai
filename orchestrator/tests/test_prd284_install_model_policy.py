"""PRD-284 US-101: install-wide enterprise model lock & start-up validation tests.

Pure unit tests — no DB, no AWS network calls. Covers:
- all-or-none lock rules;
- refusal in non-enterprise editions;
- mandatory AWS_USE_WORKLOAD_IDENTITY=true and static AWS credential refusal;
- raw AWS_REGION check (ignoring config.py's us-east-1 default);
- canonical BEDROCK_PROFILE_PREFIXES single source of truth & region-geography validation;
- refusal of Bedrock embedding IDs inside ENTERPRISE_ALLOWED_MODELS;
- explicit ENTERPRISE_DEFAULT_MODEL requirement when >1 chat model is listed;
- embedding model + EMBEDDING_PROVIDER / dimension env agreement;
- config.LLM_PROVIDER / config.LLM_MODEL fallback to active install policy.
"""
from __future__ import annotations

import pytest

from core import editions
from core.edition_start_up import EditionNotReady, check_start_up
from core.llm.clients import bedrock_client, bedrock_embedding
from core.llm.model_policy_install import (
    BEDROCK_EMBEDDING_MODEL_DIMENSIONS,
    BEDROCK_PROFILE_PREFIXES,
    REEMBED_RUNBOOK_PATH,
    check_install_chat_model,
    check_install_embedding_model,
    current_install_policy,
    policy_from_values,
    validate_install_model_settings,
)

ENTERPRISE = editions.capabilities_for(editions.EDITION_ENTERPRISE)
LOCAL = editions.capabilities_for(editions.EDITION_LOCAL)
SAAS = editions.capabilities_for(editions.EDITION_SAAS)


def _valid_env(**overrides):
    base = {
        "ENTERPRISE_LLM_PROVIDER": "bedrock",
        "ENTERPRISE_ALLOWED_MODELS": "amazon.nova-lite-v1:0",
        "ENTERPRISE_DEFAULT_MODEL": "",
        "ENTERPRISE_SYSTEM_MODEL": "",
        "ENTERPRISE_EMBEDDING_MODEL": "amazon.titan-embed-text-v2:0",
        "AWS_USE_WORKLOAD_IDENTITY": True,
        "AWS_REGION": "eu-north-1",
        "AWS_ACCESS_KEY_ID": "",
        "AWS_SECRET_ACCESS_KEY": "",
        "AWS_BEARER_TOKEN_BEDROCK": "",
        "EMBEDDING_PROVIDER": "bedrock",
        "EMBEDDING_MODEL": "amazon.titan-embed-text-v2:0",
        "VECTOR_STORE_DIMENSIONS": "1024",
        "S3_VECTORS_DIMENSION": "1024",
        "FIELD_EMBEDDING_DIM": "1024",
    }
    base.update(overrides)
    return base


class TestCanonicalConstants:
    def test_bedrock_client_reuses_canonical_profile_prefixes(self):
        assert bedrock_client._PROFILE_PREFIXES is BEDROCK_PROFILE_PREFIXES
        assert BEDROCK_PROFILE_PREFIXES == ("us.", "eu.", "apac.", "au.", "jp.", "global.")

    def test_embedding_dimensions_pinned_to_bedrock_embedding_models(self):
        assert set(BEDROCK_EMBEDDING_MODEL_DIMENSIONS) == set(bedrock_embedding.BEDROCK_EMBEDDING_MODELS)
        for model_id, dim in BEDROCK_EMBEDDING_MODEL_DIMENSIONS.items():
            assert dim == bedrock_embedding.BEDROCK_EMBEDDING_MODELS[model_id].dimension


class TestStartUpValidation:
    @pytest.mark.parametrize("caps", [LOCAL, SAAS, ENTERPRISE])
    def test_unlocked_is_noop_in_all_editions(self, caps):
        validate_install_model_settings(caps, {})

    @pytest.mark.parametrize("caps", [LOCAL, SAAS])
    @pytest.mark.parametrize("setting,val", [
        ("ENTERPRISE_LLM_PROVIDER", "bedrock"),
        ("ENTERPRISE_ALLOWED_MODELS", "amazon.nova-lite-v1:0"),
        ("ENTERPRISE_DEFAULT_MODEL", "amazon.nova-lite-v1:0"),
        ("ENTERPRISE_SYSTEM_MODEL", "amazon.nova-lite-v1:0"),
        ("ENTERPRISE_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0"),
    ])
    def test_refused_in_non_enterprise_editions(self, caps, setting, val):
        with pytest.raises(EditionNotReady, match=setting):
            validate_install_model_settings(caps, {setting: val})

    @pytest.mark.parametrize("setting,val", [
        ("ENTERPRISE_ALLOWED_MODELS", "amazon.nova-lite-v1:0"),
        ("ENTERPRISE_DEFAULT_MODEL", "amazon.nova-lite-v1:0"),
        ("ENTERPRISE_SYSTEM_MODEL", "amazon.nova-lite-v1:0"),
        ("ENTERPRISE_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0"),
    ])
    def test_other_settings_without_provider_refused(self, setting, val):
        with pytest.raises(EditionNotReady, match="ENTERPRISE_LLM_PROVIDER"):
            validate_install_model_settings(ENTERPRISE, {setting: val})

    def test_provider_without_allowed_models_refused(self):
        with pytest.raises(EditionNotReady, match="ENTERPRISE_ALLOWED_MODELS"):
            validate_install_model_settings(ENTERPRISE, _valid_env(ENTERPRISE_ALLOWED_MODELS=""))

    def test_provider_without_embedding_model_refused(self):
        with pytest.raises(EditionNotReady, match="ENTERPRISE_EMBEDDING_MODEL"):
            validate_install_model_settings(ENTERPRISE, _valid_env(ENTERPRISE_EMBEDDING_MODEL=""))

    def test_unsupported_provider_refused(self):
        with pytest.raises(EditionNotReady, match="ENTERPRISE_LLM_PROVIDER"):
            validate_install_model_settings(ENTERPRISE, _valid_env(ENTERPRISE_LLM_PROVIDER="openai"))

    def test_valid_single_model_lock_passes(self):
        validate_install_model_settings(ENTERPRISE, _valid_env())

    def test_workload_identity_required(self):
        with pytest.raises(EditionNotReady, match="AWS_USE_WORKLOAD_IDENTITY"):
            validate_install_model_settings(ENTERPRISE, _valid_env(AWS_USE_WORKLOAD_IDENTITY=False))

    @pytest.mark.parametrize("secret_key", [
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_BEARER_TOKEN_BEDROCK",
    ])
    def test_static_aws_credentials_refused_without_echoing_value(self, secret_key):
        sentinel = "not-echoed-placeholder"
        with pytest.raises(EditionNotReady) as exc_info:
            validate_install_model_settings(ENTERPRISE, _valid_env(**{secret_key: sentinel}))
        assert secret_key in str(exc_info.value)
        assert sentinel not in str(exc_info.value)

    def test_raw_aws_region_required(self):
        with pytest.raises(EditionNotReady, match="AWS_REGION"):
            validate_install_model_settings(ENTERPRISE, _valid_env(AWS_REGION=""))

    @pytest.mark.parametrize("model_id,region,ok", [
        ("eu.anthropic.claude-haiku-4-5-20251001-v1:0", "eu-north-1", True),
        ("eu.anthropic.claude-haiku-4-5-20251001-v1:0", "us-east-1", False),
        ("us.anthropic.claude-sonnet-4-6", "us-west-2", True),
        ("us.anthropic.claude-sonnet-4-6", "eu-west-1", False),
        ("apac.anthropic.claude-sonnet-4-5-20250929-v1:0", "ap-south-1", True),
        ("apac.anthropic.claude-sonnet-4-5-20250929-v1:0", "eu-central-1", False),
        ("au.anthropic.claude-sonnet-4-5-20250929-v1:0", "ap-southeast-2", True),
        ("au.anthropic.claude-sonnet-4-5-20250929-v1:0", "ap-northeast-1", False),
        ("jp.anthropic.claude-sonnet-4-5-20250929-v1:0", "ap-northeast-1", True),
        ("jp.anthropic.claude-sonnet-4-5-20250929-v1:0", "ap-southeast-2", False),
        ("global.anthropic.claude-haiku-4-5-20251001-v1:0", "eu-north-1", True),
        ("global.anthropic.claude-haiku-4-5-20251001-v1:0", "us-east-1", True),
        ("global.amazon.ergo-1.0", "eu-north-1", True),
        ("eu.amazon.nova-2-lite-v1:0", "eu-north-1", True),
        ("eu.amazon.nova-2-lite-v1:0", "us-east-1", False),
        ("EU.anthropic.claude-haiku-4-5-20251001-v1:0", "eu-north-1", True),
        ("EU.anthropic.claude-haiku-4-5-20251001-v1:0", "us-east-1", False),
        ("amazon.nova-lite-v1:0", "eu-north-1", True),
    ])
    def test_geographic_prefix_validation(self, model_id, region, ok):
        env = _valid_env(ENTERPRISE_ALLOWED_MODELS=model_id, AWS_REGION=region)
        if ok:
            validate_install_model_settings(ENTERPRISE, env)
        else:
            with pytest.raises(EditionNotReady, match="AWS_REGION"):
                validate_install_model_settings(ENTERPRISE, env)

    def test_ergo_global_and_nova_2_lite_eu_accepted_together_in_eu_north_1(self):
        env = _valid_env(
            AWS_REGION="eu-north-1",
            ENTERPRISE_ALLOWED_MODELS="global.amazon.ergo-1.0,eu.amazon.nova-2-lite-v1:0",
            ENTERPRISE_DEFAULT_MODEL="global.amazon.ergo-1.0",
            ENTERPRISE_SYSTEM_MODEL="eu.amazon.nova-2-lite-v1:0",
        )
        validate_install_model_settings(ENTERPRISE, env)
        pol = policy_from_values(
            "bedrock",
            env["ENTERPRISE_ALLOWED_MODELS"],
            env["ENTERPRISE_DEFAULT_MODEL"],
            env["ENTERPRISE_SYSTEM_MODEL"],
            env["ENTERPRISE_EMBEDDING_MODEL"],
        )
        assert check_install_chat_model("bedrock", "global.amazon.ergo-1.0", policy=pol)[0] is True
        assert check_install_chat_model("aws_bedrock", "eu.amazon.nova-2-lite-v1:0", policy=pol)[0] is True

    @pytest.mark.parametrize("emb_id", [
        "amazon.titan-embed-text-v2:0",
        "cohere.embed-english-v3",
    ])
    def test_embedding_id_refused_in_allowed_chat_models(self, emb_id):
        env = _valid_env(
            ENTERPRISE_ALLOWED_MODELS=f"amazon.nova-lite-v1:0,{emb_id}",
            ENTERPRISE_DEFAULT_MODEL="amazon.nova-lite-v1:0",
        )
        with pytest.raises(EditionNotReady, match="ENTERPRISE_EMBEDDING_MODEL"):
            validate_install_model_settings(ENTERPRISE, env)

    def test_multiple_models_require_explicit_default(self):
        env = _valid_env(
            ENTERPRISE_ALLOWED_MODELS="amazon.nova-lite-v1:0,amazon.nova-pro-v1:0",
            ENTERPRISE_DEFAULT_MODEL="",
        )
        with pytest.raises(EditionNotReady, match="ENTERPRISE_DEFAULT_MODEL"):
            validate_install_model_settings(ENTERPRISE, env)

    def test_default_and_system_must_be_in_allowed_list(self):
        with pytest.raises(EditionNotReady, match="ENTERPRISE_DEFAULT_MODEL"):
            validate_install_model_settings(
                ENTERPRISE,
                _valid_env(ENTERPRISE_DEFAULT_MODEL="amazon.nova-pro-v1:0"),
            )
        with pytest.raises(EditionNotReady, match="ENTERPRISE_SYSTEM_MODEL"):
            validate_install_model_settings(
                ENTERPRISE,
                _valid_env(ENTERPRISE_SYSTEM_MODEL="amazon.nova-pro-v1:0"),
            )

    def test_unsupported_embedding_model_refused(self):
        with pytest.raises(EditionNotReady, match="ENTERPRISE_EMBEDDING_MODEL"):
            validate_install_model_settings(
                ENTERPRISE,
                _valid_env(ENTERPRISE_EMBEDDING_MODEL="openai/text-embedding-3-small"),
            )

    def test_embedding_provider_disagreement_refused(self):
        with pytest.raises(EditionNotReady, match="EMBEDDING_PROVIDER"):
            validate_install_model_settings(
                ENTERPRISE,
                _valid_env(EMBEDDING_PROVIDER="openrouter"),
            )

    @pytest.mark.parametrize("dim_var", [
        "VECTOR_STORE_DIMENSIONS",
        "S3_VECTORS_DIMENSION",
        "FIELD_EMBEDDING_DIM",
    ])
    def test_dimension_mismatch_refused_with_runbook_pointer(self, dim_var):
        with pytest.raises(EditionNotReady) as exc_info:
            validate_install_model_settings(ENTERPRISE, _valid_env(**{dim_var: "2048"}))
        msg = str(exc_info.value)
        assert dim_var in msg
        assert "1024" in msg
        assert REEMBED_RUNBOOK_PATH in msg

    @pytest.mark.parametrize("dim_var", [
        "VECTOR_STORE_DIMENSIONS",
        "S3_VECTORS_DIMENSION",
        "FIELD_EMBEDDING_DIM",
    ])
    def test_unset_dimension_env_var_inherits_2048_and_fails_closed(self, dim_var):
        env = _valid_env()
        env[dim_var] = ""
        with pytest.raises(EditionNotReady) as exc_info:
            validate_install_model_settings(ENTERPRISE, env)
        msg = str(exc_info.value)
        assert dim_var in msg
        assert "2048" in msg
        assert REEMBED_RUNBOOK_PATH in msg


class TestPolicyHelpersAndConfigIntegration:
    def test_policy_defaults_single_model_and_system_model(self):
        pol = policy_from_values("bedrock", "amazon.nova-lite-v1:0", "", "", "amazon.titan-embed-text-v2:0")
        assert pol is not None
        assert pol.provider == "bedrock"
        assert pol.allowed_models == ("amazon.nova-lite-v1:0",)
        assert pol.default_model == "amazon.nova-lite-v1:0"
        assert pol.system_model == "amazon.nova-lite-v1:0"
        assert pol.embedding_model == "amazon.titan-embed-text-v2:0"

    def test_chat_and_embedding_checks_handle_aws_bedrock_alias(self):
        pol = policy_from_values(
            "bedrock",
            "amazon.nova-lite-v1:0, eu.anthropic.claude-haiku-4-5-20251001-v1:0",
            "amazon.nova-lite-v1:0",
            "",
            "amazon.titan-embed-text-v2:0",
        )
        assert check_install_chat_model("aws_bedrock", "amazon.nova-lite-v1:0", policy=pol)[0] is True
        assert check_install_chat_model("bedrock", "eu.anthropic.claude-haiku-4-5-20251001-v1:0", policy=pol)[0] is True
        assert check_install_chat_model("anthropic", "claude-haiku-5-5", policy=pol)[0] is False
        assert check_install_chat_model("bedrock", "amazon.nova-pro-v1:0", policy=pol)[0] is False
        assert check_install_embedding_model("bedrock", "amazon.titan-embed-text-v2:0", policy=pol)[0] is True
        assert check_install_embedding_model("openrouter", "qwen/qwen3-embedding-8b", policy=pol)[0] is False

    def test_config_llm_provider_and_model_fallback_to_active_policy(self, monkeypatch):
        from config import config

        monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "bedrock")
        monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", "amazon.nova-lite-v1:0")
        monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", "amazon.nova-lite-v1:0")
        monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", "")
        monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0")
        monkeypatch.setattr(
            "core.llm.manager.get_system_setting",
            lambda _cat, _key, default=None: default,
        )
        assert current_install_policy() is not None
        assert config.LLM_PROVIDER == "bedrock"
        assert config.LLM_MODEL == "amazon.nova-lite-v1:0"

    def test_check_start_up_wires_install_model_validation(self):
        with pytest.raises(EditionNotReady, match="enterprise"):
            check_start_up(LOCAL, {"ENTERPRISE_LLM_PROVIDER": "bedrock"})

    def test_validate_auth_edition_refuses_missing_raw_aws_region(self, monkeypatch):
        from config import Config

        cfg = Config()
        cfg.AUTH_EDITION = "enterprise"
        cfg.OIDC_ISSUER = "https://idp.example.com"
        cfg.OIDC_CLIENT_ID = "client-id"
        cfg.OIDC_CLIENT_SECRET = "client-secret"
        cfg._FRONTEND_URL_FROM_ENV = "https://app.example.com"
        cfg.CLIENT_IP_HEADER = "X-Real-IP"
        cfg.DEFAULT_WORKSPACE_ID = "00000000-0000-0000-0000-000000000001"
        cfg.DATABASE_SSLMODE = "verify-full"
        cfg.ENTERPRISE_LLM_PROVIDER = "bedrock"
        cfg.ENTERPRISE_ALLOWED_MODELS = "amazon.nova-lite-v1:0"
        cfg.ENTERPRISE_DEFAULT_MODEL = "amazon.nova-lite-v1:0"
        cfg.ENTERPRISE_SYSTEM_MODEL = "amazon.nova-lite-v1:0"
        cfg.ENTERPRISE_EMBEDDING_MODEL = "amazon.titan-embed-text-v2:0"
        cfg.AWS_USE_WORKLOAD_IDENTITY = True
        cfg.AWS_ACCESS_KEY_ID = ""
        cfg.AWS_SECRET_ACCESS_KEY = ""
        monkeypatch.delenv("AWS_REGION", raising=False)
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)

        with pytest.raises(EditionNotReady, match="AWS_REGION"):
            cfg.validate_auth_edition()

    def test_validate_auth_edition_refuses_unset_dimension_defaults_when_locked(self, monkeypatch):
        from config import Config

        cfg = Config()
        cfg.AUTH_EDITION = "enterprise"
        cfg.OIDC_ISSUER = "https://idp.example.com"
        cfg.OIDC_CLIENT_ID = "client-id"
        cfg.OIDC_CLIENT_SECRET = "client-secret"
        cfg._FRONTEND_URL_FROM_ENV = "https://app.example.com"
        cfg.CLIENT_IP_HEADER = "X-Real-IP"
        cfg.DEFAULT_WORKSPACE_ID = "00000000-0000-0000-0000-000000000001"
        cfg.DATABASE_SSLMODE = "verify-full"
        cfg.ENTERPRISE_LLM_PROVIDER = "bedrock"
        cfg.ENTERPRISE_ALLOWED_MODELS = "amazon.nova-lite-v1:0"
        cfg.ENTERPRISE_DEFAULT_MODEL = "amazon.nova-lite-v1:0"
        cfg.ENTERPRISE_SYSTEM_MODEL = "amazon.nova-lite-v1:0"
        cfg.ENTERPRISE_EMBEDDING_MODEL = "amazon.titan-embed-text-v2:0"
        cfg.AWS_USE_WORKLOAD_IDENTITY = True
        cfg.AWS_ACCESS_KEY_ID = ""
        cfg.AWS_SECRET_ACCESS_KEY = ""
        cfg.VECTOR_STORE_DIMENSIONS = 2048
        cfg.S3_VECTORS_DIMENSION = 2048
        cfg.FIELD_EMBEDDING_DIM = 2048
        monkeypatch.setenv("AWS_REGION", "eu-north-1")
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        monkeypatch.delenv("VECTOR_STORE_DIMENSIONS", raising=False)
        monkeypatch.delenv("S3_VECTORS_DIMENSION", raising=False)
        monkeypatch.delenv("FIELD_EMBEDDING_DIM", raising=False)

        with pytest.raises(EditionNotReady, match="VECTOR_STORE_DIMENSIONS"):
            cfg.validate_auth_edition()
