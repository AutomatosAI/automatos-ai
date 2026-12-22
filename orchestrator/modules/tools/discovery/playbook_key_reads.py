"""PRD-299 US-103: which turns read a Playbook as a visitor.

A widget turn, and a server key's turn whose key does not hold playbooks:read, keep the visitor's view
(F155). A server key holding playbooks:read reads its workspace's Playbooks and their runs as the owner
does: the steps, the timers, a run's results and why it stopped.

A run that stopped to ask the owner (F140, and a review gate that hands the decision to a person, PRD-298)
says so with its question, in the run's ``error_message`` and in the output of the step that asked. The
question is the run's own record: Studio shows a run, its error and its steps to every member of the
workspace, and the run's card on the board carries the same words (``blocked_reason``) for a key holding
tasks:read. Reading it is not answering it: no key answers a question (PRD-299 D3).

The Playbook handlers' file is over the size limit, so the rule lives here and the handlers call it.
"""
from __future__ import annotations


def seen_as_a_visitor() -> bool:
    """A key's turn reads a Playbook as a visitor, unless its server key holds playbooks:read."""
    from core.auth.scopes import PLAYBOOKS_READ
    from core.security.surface import visitor_view

    return visitor_view(PLAYBOOKS_READ)


__all__ = ["seen_as_a_visitor"]
