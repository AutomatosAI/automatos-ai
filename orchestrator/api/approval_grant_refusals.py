"""F091-A2 (night 3): a click with the wrong verb for its card says exactly what to call instead.

The two kinds keep their own verbs (PRD-225): an approval is granted or denied, a question is
answered. A refusal names the real id and the real options; the old text said
"approval-grants/{id}/answer" literally. Moved out of ``api/approval_grants.py``, which is over
800 lines and does not grow.
"""
from __future__ import annotations

from typing import Any

_GRANTS_PATH = "/api/v1/approval-grants"
_DENY_WORDS = ("deny", "no", "refuse", "reject", "decline", "stop", "cancel")


def question_not_approval(grant: Any) -> str:
    """The 422 for /grant on a question: the exact /answer call to make."""
    options = [str(o) for o in (grant.options or []) if str(o).strip()]
    body = (f'{{"option": "<one of: {", ".join(options)}>"}}' if options
            else '{"answer_text": "<your answer>"}')
    return (f"Grant {grant.id} is a question, not an approval — answer it: "
            f"POST {_GRANTS_PATH}/{grant.id}/answer with {body}. "
            "The /grant route is only for approval rows.")


def approval_not_question(grant: Any, said: str) -> str:
    """The 422 for /answer on an approval: the exact /deny or /grant call."""
    deny = f"to refuse it: POST {_GRANTS_PATH}/{grant.id}/deny"
    allow = f"to approve it: POST {_GRANTS_PATH}/{grant.id}/grant"
    first, second = (deny, allow) if said.strip().lower().startswith(_DENY_WORDS) else (allow, deny)
    return (f"Grant {grant.id} is an approval, not a question — {first}; {second}. "
            "The /answer route is only for questions.")


__all__ = ["approval_not_question", "question_not_approval"]
