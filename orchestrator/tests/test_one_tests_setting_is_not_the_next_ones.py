"""A setting that one test patches on the ``config`` object is the class's again for the next test (see conftest)."""
from __future__ import annotations

from config import config


def test_one_patches_the_object(monkeypatch):
    monkeypatch.setattr(config, "PLATFORM_KEY_WORKSPACE_ID", "of-this-test")
    assert config.PLATFORM_KEY_WORKSPACE_ID == "of-this-test"


def test_the_next_patches_the_class_and_is_heard(monkeypatch):
    assert "PLATFORM_KEY_WORKSPACE_ID" not in vars(config)
    monkeypatch.setattr(type(config), "PLATFORM_KEY_WORKSPACE_ID", "of-the-class")
    assert config.PLATFORM_KEY_WORKSPACE_ID == "of-the-class"
