"""PRD-299 wave 4 (part marketplace-b): the pure pieces behind the widget, skill and module reads.

- ``read_bounds``: a whole number within its bounds (a bool, a fraction or digits refused on a key's turn; digits
  taken on any other), text within its length, one of a closed list, true or false; null is not sent;
- ``widget_marketplace_key_view``: a widget's long texts are cut to their budgets and named in ``cut``, and the
  reviews' words stay inside one closed outside-text mark however long they are;
- ``skill_key_view`` and ``module_key_view``: what a key's record and row leave out.
"""
from __future__ import annotations

import pytest

from modules.tools.discovery import read_bounds as bounds
from modules.tools.discovery.module_key_view import OPEN_REQUEST, row_as_a_key_reads
from modules.tools.discovery.skill_key_view import record_as_a_key_reads
from modules.tools.discovery.widget_marketplace_key_view import (CUT_MARK, REVIEW_WORDS, REVIEW_WORDS_CHARS,
                                                                 TEXT_BUDGETS, installation_as_a_key_reads,
                                                                 widget_as_a_key_reads)
from modules.tools.untrusted_output import END_MARKER


def test_a_whole_number_is_held_to_its_bounds():
    assert bounds.whole({}, "page", default=1, low=1, high=5, strict=True) == 1
    assert bounds.whole({"page": None}, "page", default=1, low=1, high=5, strict=True) == 1
    assert bounds.whole({"page": "3"}, "page", default=1, low=1, high=5, strict=False) == 3
    for said in (True, 2.5, "3", 0, 6):
        with pytest.raises(bounds.OutOfBounds) as refused:
            bounds.whole({"page": said}, "page", default=1, low=1, high=5, strict=True)
        assert str(refused.value) == bounds.NOT_WHOLE.format(name="page", low=1, high=5, said=said)


def test_words_a_choice_and_yes_or_no_are_held_to_theirs():
    assert bounds.words({"q": ""}, "q", max_chars=3) is None
    with pytest.raises(bounds.OutOfBounds, match="q must be text of at most 3 characters."):
        bounds.words({"q": "abcd"}, "q", max_chars=3)
    with pytest.raises(bounds.OutOfBounds, match="q is required."):
        bounds.words({"q": " "}, "q", max_chars=3, required=True)
    assert bounds.one_of({}, "sort", ("a", "b"), default="a") == "a"
    with pytest.raises(bounds.OutOfBounds):
        bounds.one_of({"sort": "c"}, "sort", ("a", "b"))
    assert bounds.yes_or_no({"x": True}, "x") is True
    with pytest.raises(bounds.OutOfBounds):
        bounds.yes_or_no({"x": "true"}, "x")


def test_a_keys_widget_cuts_its_long_texts_and_keeps_the_reviews_mark_closed():
    long_readme = "r" * (TEXT_BUDGETS["readme"] + 500)
    answer = {"success": True,
              "widget": {"id": "w", "developer_id": "7", "developer_name": "Dana", "readme": long_readme,
                         "changelog": "short"},
              "reviews": [{"id": "r1", "user_id": "9", "rating": 4, "title": "t", "body": "b" * 50_000}]}
    seen = widget_as_a_key_reads(answer)
    assert "developer_id" not in seen["widget"] and "developer_name" not in seen["widget"]
    assert len(seen["widget"]["readme"]) == TEXT_BUDGETS["readme"] and seen["widget"]["readme"].endswith(CUT_MARK)
    assert seen["widget"]["cut"] == ["readme"] and seen["widget"]["changelog"] == "short"
    assert seen["reviews"] == [{"id": "r1", "rating": 4, "is_verified_purchase": None, "status": None,
                                "created_at": None, "updated_at": None}]
    assert len(seen[REVIEW_WORDS]) <= REVIEW_WORDS_CHARS and seen[REVIEW_WORDS].endswith(END_MARKER)
    assert answer["widget"]["readme"] == long_readme  # the handler's answer is not changed


def test_a_keys_installation_and_skill_record_and_module_row_leave_out_what_a_key_never_reads():
    installation = {"id": "i", "widget_id": "w", "workspace_id": "ws", "user_id": "5", "installed_at": "t",
                    "last_used_at": None, "use_count": 2, "widget": {"id": "w", "developer_name": "Dana"}}
    assert installation_as_a_key_reads(installation) == {"id": "i", "widget_id": "w", "installed_at": "t",
                                                         "last_used_at": None, "use_count": 2, "widget": {"id": "w"}}
    record = {"id": 1, "filesystem_path": "/srv", "git_repo_url": "https://x", "git_commit_sha": "abc",
              "files": [{"file_path": "SKILL.md", "content_summary": "Greets."}]}
    assert record_as_a_key_reads(record, reads_text=False) == {"id": 1, "files": [{"file_path": "SKILL.md",
                                                                                    "content_summary": None}]}
    assert record_as_a_key_reads(record, reads_text=True)["files"][0]["content_summary"] == "Greets."
    row = {"id": "acme.crm", "key": {"id": "k"}, "newer_defaults": [{"x": 1}], "contact": "a@b.invalid",
           "install_request": {"task_id": 4, "number": "#0004"}}
    assert row_as_a_key_reads(row, reads_tasks=False) == {"id": "acme.crm", "key": None, "newer_defaults": [],
                                                          "contact": None, "install_request": OPEN_REQUEST}
    assert row_as_a_key_reads(row, reads_tasks=True)["install_request"] == row["install_request"]
    assert row_as_a_key_reads({**row, "install_request": None}, reads_tasks=False)["install_request"] is None
