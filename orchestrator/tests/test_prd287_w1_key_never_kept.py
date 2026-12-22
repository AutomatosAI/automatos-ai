"""PRD-287 R4: a key never reaches a message the key check returns or keeps.

A provider's refusal can repeat the key, in full or in part. The message the Save and Test answers carry
(``ApiKeyValidation.message``) and the one kept in ``check_message`` both go through one cut
(``core.llm.key_cut.cut_key``), made on the provider's full text before anything shortens it:

* a key repeated in full is cut;
* a key that straddles where the text is shortened is cut, not left as a prefix the cut then misses;
* a run of 8 or more of the key's first or last characters is cut;
* a whole copy of the key in another letter case is cut;
* a message with no key is left as it was, shortened to the length kept;
* however long the provider's text, only the first ``keep + len(key)`` characters are searched, and what
  comes back is never longer than ``keep``;
* for one refusal, the Save answer and the stored message are both free of the key.
"""
from __future__ import annotations

import asyncio
from datetime import datetime
from types import SimpleNamespace

import pytest

import api.user_api_keys as uak
from core.llm import key_check, key_state
from core.llm.key_cut import KEY_CUT, MIN_KEY_RUN, cut_key

RAW_KEY = "sk-example-abcdefghijklmnopqrstuvwxyz0123"
KEEP = 200  # what the Save answer keeps of a provider's words (``key_check.INVALID_KEY_CHARS``)


class _SdkError(Exception):
    def __init__(self, status: int, said: str):
        super().__init__(said)
        self.status_code = status


def _holds_key(text: str) -> bool:
    """Does ``text`` hold any run of ``MIN_KEY_RUN`` characters of the key?"""
    return any(RAW_KEY[i:i + MIN_KEY_RUN] in text for i in range(len(RAW_KEY) - MIN_KEY_RUN + 1))


def _refused_with(monkeypatch, said: str) -> key_check.ApiKeyValidation:
    def _check(*_args):
        raise _SdkError(401, said)

    monkeypatch.setattr(key_check, "live_check_for", lambda _provider: _check)
    return asyncio.run(key_check.validate_provider_key("openai", RAW_KEY))


# ── the cut ─────────────────────────────────────────────────────────────────


def test_a_key_repeated_in_full_is_cut_from_both_messages(monkeypatch):
    validation = _refused_with(monkeypatch, f"Incorrect API key provided: {RAW_KEY}. Check it.")
    stored = key_state.said(validation.message, RAW_KEY)
    for message in (validation.message, stored):
        assert not _holds_key(message) and KEY_CUT in message and message.endswith(". Check it.")


def test_a_key_straddling_where_the_text_is_shortened_is_cut_first(monkeypatch):
    lead = "x" * (key_check.INVALID_KEY_CHARS - 10)  # the key starts 10 characters before the cut
    validation = _refused_with(monkeypatch, f"{lead}{RAW_KEY} and more words after it")
    stored = key_state.said(validation.message, RAW_KEY)
    assert not _holds_key(validation.message) and not _holds_key(stored)


@pytest.mark.parametrize("part", [RAW_KEY[:12], RAW_KEY[-12:]], ids=["a 12-character prefix", "a 12-character suffix"])
def test_a_run_of_the_keys_first_or_last_characters_is_cut(part):
    text = f"The key ending {part} was refused."
    assert cut_key(text, RAW_KEY, KEEP) == f"The key ending {KEY_CUT} was refused."


def test_a_message_with_no_key_is_left_as_it_was():
    text = "Error code: 401 - invalid_api_key. Check the key in Settings."
    assert cut_key(text, RAW_KEY, KEEP) == text
    assert cut_key("", RAW_KEY, KEEP) == "" and cut_key(text, None, KEEP) == text


def test_a_key_repeated_twice_and_in_part_is_cut_everywhere():
    text = f"{RAW_KEY} / {RAW_KEY[:20]} / {RAW_KEY[-9:]}"
    assert cut_key(text, RAW_KEY, KEEP) == f"{KEY_CUT} / {KEY_CUT} / {KEY_CUT}"


def test_a_copy_of_the_key_in_another_letter_case_is_cut():
    for copy in (RAW_KEY.upper(), RAW_KEY.title()):
        assert cut_key(f"The key {copy} was refused.", RAW_KEY, KEEP) == f"The key {KEY_CUT} was refused."


def test_a_key_straddling_the_length_kept_is_cut_whole_and_the_answer_stays_that_short():
    lead = "x" * (KEEP - 5)  # the key starts 5 characters before the cut and runs past it
    said = cut_key(f"{lead}{RAW_KEY} and more words after it", RAW_KEY, KEEP)
    assert said == f"{lead}{KEY_CUT}" and not _holds_key(said)
    suffix_lead = "y" * (KEEP - 3)  # only the key's last 12 characters, starting 3 before the cut
    assert cut_key(f"{suffix_lead}{RAW_KEY[-12:]} tail", RAW_KEY, KEEP) == f"{suffix_lead}{KEY_CUT}"[:KEEP]


def test_a_long_text_is_searched_only_inside_the_window_kept(monkeypatch):
    from core.llm import key_cut

    searched = []
    for name in ("_copies", "_prefix_runs", "_suffix_runs"):
        real = getattr(key_cut, name)
        monkeypatch.setattr(key_cut, name, lambda text, key, _real=real: searched.append(len(text)) or _real(text, key))
    adversarial = RAW_KEY[:MIN_KEY_RUN] * (1024 * 1024 // MIN_KEY_RUN)  # a megabyte of the key's first characters

    said = cut_key(adversarial, RAW_KEY, KEEP)

    assert said == KEY_CUT  # one run after another, joined into one cut
    assert searched and max(searched) <= KEEP + len(RAW_KEY)
    long_plain = "no key here. " * 100_000
    assert cut_key(long_plain, RAW_KEY, KEEP) == long_plain[:KEEP]


# ── the Save answer and the stored message, for one refusal ─────────────────


class _KeysDB:
    def __init__(self):
        self.added = []

    def query(self, _model):
        return SimpleNamespace(get=lambda _id: None)

    def add(self, row):
        row.id, row.created_at = 1, datetime.utcnow()
        self.added.append(row)

    def commit(self):
        pass

    def refresh(self, _row):
        pass


def test_the_save_answer_and_the_stored_message_both_leave_the_key_out(monkeypatch):
    def _check(*_args):
        raise _SdkError(401, f"Incorrect API key provided: {RAW_KEY}. You can find your key ending "
                             f"{RAW_KEY[-12:]} in your account.")

    monkeypatch.setattr(key_check, "live_check_for", lambda _provider: _check)
    monkeypatch.setattr(uak, "current_install_policy", lambda: None)
    monkeypatch.setattr(uak, "clear_cache", lambda: None)
    monkeypatch.setattr(uak, "get_encryption_service", lambda: SimpleNamespace(encrypt=lambda s: s, decrypt=lambda s: s))
    db = _KeysDB()

    out = asyncio.run(uak.add_api_key(uak.ApiKeyCreate(provider="openai", api_key=RAW_KEY),
                                      ctx=SimpleNamespace(workspace_id="ws-1"), db=db))

    assert out.validation.valid is False and out.check_status == "refused"
    assert not _holds_key(out.validation.message)
    assert not _holds_key(db.added[0].check_message) and not _holds_key(out.check_message)
    assert KEY_CUT in out.validation.message and KEY_CUT in db.added[0].check_message
