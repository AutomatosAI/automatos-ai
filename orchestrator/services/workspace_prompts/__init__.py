"""A workspace's own prompts, versioned and tested (PRD-307 §4.3): an agent's persona, a Playbook step's prompt.

* ``words``: reads the words in use out of an agent's or a Playbook's row (pure).
* ``capture``: every change of those words, whoever makes it and wherever, becomes a version (called by
  ``core.workspaces.audit_capture``), and an untested one is refused where the install asks for a passing test
  (``gate``).
* ``targets``, ``versions``: find a target in its workspace; save a draft, make it live, roll back, delete.
* ``cases``, ``runs``, ``runner``, ``render``: its test cases, its test runs and how a case becomes a model call.
* ``changes``, ``reads``: what the routes answer.
"""
