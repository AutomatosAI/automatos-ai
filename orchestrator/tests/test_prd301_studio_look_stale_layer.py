"""PRD-301 §4.3, §4.8 — what the server already keeps never blocks a person's write.

A person's fields, or a saved look, can stop fitting after they were stored (the workspace look or its locks
changed, or a limit did). Every read drops such a layer, so the editor shows nothing wrong; a rename, a
delete or a Save as sends the fields back unchanged and must still be stored. A change is checked as before.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

from services.themes.studio_look import StoredStudioLook, mine_errors  # noqa: E402
from tests.helpers_prd301_studio_look import PLAIN_COLOURS, colours_with_tokens, plain_look, with_tone  # noqa: E402

UNLOCKED = {"colours": False, "fonts": False, "shape": False}
# Light text on a white page: far under AA.
UNREADABLE = colours_with_tokens(with_tone(PLAIN_COLOURS, "light", text="#f0f0f0"))


def _stored(fields, saved=()) -> StoredStudioLook:
    return StoredStudioLook(workspace_look=None, locks=dict(UNLOCKED), fields=fields, saved=list(saved))


def test_a_changed_unreadable_layer_is_refused():
    errors = mine_errors({"colours": UNREADABLE}, [], None, UNLOCKED, _stored({}))
    assert any(error["path"].startswith("colours.light") for error in errors)


def test_fields_sent_back_unchanged_are_not_checked_again():
    fields = {"colours": UNREADABLE}
    assert mine_errors(fields, [], None, UNLOCKED, _stored(fields)) == []


def test_a_saved_look_kept_as_it_was_is_not_checked_again_but_a_new_one_is():
    stale = {"id": "old-look", "name": "Old", "look": plain_look(colours=UNREADABLE)}
    assert mine_errors({}, [stale], None, UNLOCKED, _stored({}, [stale])) == []
    fresh = {**stale, "id": "new-look"}
    errors = mine_errors({}, [stale, fresh], None, UNLOCKED, _stored({}, [stale]))
    assert errors and all(error["path"].startswith("saved[1]") for error in errors)


def test_without_what_is_stored_everything_is_checked():
    assert mine_errors({"colours": UNREADABLE}, [], None, UNLOCKED) != []
