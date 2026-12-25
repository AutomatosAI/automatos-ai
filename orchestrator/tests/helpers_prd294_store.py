"""The stored prompts' store, replaced: ``load(slug)`` answers ``(text, version)``, or None for no live version.

Both of the registry's reads go through ``_load_live_versions``: one slug (``live_prompt``) and several at once
(``prompts_read_off_loop``).
"""
from __future__ import annotations

from core.services import prompt_registry as registry_module


def replace_store_read(monkeypatch, load) -> None:
    def _load_many(slugs):
        answers = {slug: load(slug) for slug in slugs}
        return {slug: answer for slug, answer in answers.items() if answer is not None}

    monkeypatch.setattr(registry_module, "_load_live_versions", _load_many)
