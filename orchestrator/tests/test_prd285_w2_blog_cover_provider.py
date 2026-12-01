"""PRD-285 US-202 (§5.11): the blog cover image reads its provider from a setting.

The cover image named ``openrouter`` in code beside its model setting. It now reads
``content_creation.blog_cover_provider``, then ``BLOG_COVER_PROVIDER``, then ``openrouter``, so no
caller names a provider in code. It makes an image, which a plain chat server does not do, so your
own model server is refused with a plain sentence, before the guard or any client. PRD-284's lock
check around the call stays and reads the setting.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest

import core.llm
from config import config
from core import generation_guard
from core.llm import manager as llm_manager
from core.llm.caller_routes import NO_IMAGES_ON_OWN_SERVER, cover_image_refusal
from modules.tools.discovery.handlers_blog import ImageNotMade, _image_from_model

IMAGE_MODEL = "google/gemini-3-pro-image-preview"   # DEFAULT_IMAGE_GEN_MODEL on main before this change
NOVA = "amazon.nova-lite-v1:0"


@pytest.fixture
def settings(monkeypatch):
    """``set_rows(rows)``: the system settings rows; no lock, no env override, the guard allows,
    and every manager asked for is recorded (``asked``) and answers with no image."""
    asked = []

    class _Manager:
        async def generate_response(self, messages):
            return SimpleNamespace(content="no image here")

    async def _allowed(request, *, workspace_id):
        return generation_guard.ALLOWED

    monkeypatch.delenv("BLOG_COVER_PROVIDER", raising=False)
    monkeypatch.delenv("BLOG_COVER_MODEL", raising=False)
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(generation_guard, "check", _allowed)
    monkeypatch.setattr(core.llm, "create_llm_manager", lambda **kw: asked.append(kw) or _Manager())

    def set_rows(rows):
        monkeypatch.setattr(llm_manager, "get_system_setting", lambda c, k, d=None: rows.get((c, k), d))
        return asked

    return set_rows


def _make_image():
    with pytest.raises(ImageNotMade) as failed:
        asyncio.run(_image_from_model(uuid4(), "a lighthouse at dusk", "test"))
    return str(failed.value)


def test_the_provider_defaults_to_openrouter(settings):
    asked = settings({})
    assert config.BLOG_COVER_PROVIDER == "openrouter"

    _make_image()

    assert (asked[0]["service_name"], asked[0]["provider"], asked[0]["model"]) == (
        "blog_cover_gen", "openrouter", IMAGE_MODEL)


def test_the_setting_names_the_provider(settings):
    asked = settings({("content_creation", "blog_cover_provider"): "NVIDIA",
                      ("content_creation", "blog_cover_model"): "some/image-model"})
    assert config.BLOG_COVER_PROVIDER == "nvidia"

    _make_image()

    assert (asked[0]["provider"], asked[0]["model"]) == ("nvidia", "some/image-model")


def test_the_environment_names_the_provider_when_no_setting_does(settings, monkeypatch):
    settings({})
    monkeypatch.setenv("BLOG_COVER_PROVIDER", "google")
    assert config.BLOG_COVER_PROVIDER == "google"


@pytest.mark.parametrize("named", ["own_server", "Own_Server"])
def test_your_own_model_server_is_refused_with_a_sentence(settings, monkeypatch, named):
    asked = settings({("content_creation", "blog_cover_provider"): named})
    monkeypatch.setattr(generation_guard, "check", lambda *a, **k: pytest.fail("the guard was asked"))

    said = _make_image()

    assert said == NO_IMAGES_ON_OWN_SERVER
    assert "your own model server" in said and "BLOG_COVER_PROVIDER" in said
    assert asked == []                                  # no manager, no client


def test_only_your_own_model_server_is_refused():
    assert cover_image_refusal("own_server") == NO_IMAGES_ON_OWN_SERVER
    assert cover_image_refusal("openrouter") is None and cover_image_refusal("google") is None


def test_the_install_lock_check_reads_the_setting(settings, monkeypatch):
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "bedrock")
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", NOVA)
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", NOVA)
    monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", NOVA)
    monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0")

    asked = settings({})                                 # the default, openrouter: refused under the lock
    assert "install model policy" in _make_image() and asked == []

    asked = settings({("content_creation", "blog_cover_provider"): "bedrock",
                      ("content_creation", "blog_cover_model"): NOVA})
    _make_image()                                        # allowed: the call is made (and answers no image)
    assert (asked[0]["provider"], asked[0]["model"]) == ("bedrock", NOVA)
