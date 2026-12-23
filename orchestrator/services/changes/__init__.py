"""PRD-316: a change to a customer's system, approved by a person's signature.

An agent or a person asks for a change on a ticket. The Executor, which runs on the customer's side,
writes the exact change. A person signs that change with a passkey. The Executor checks the signature
against its own configuration, applies the change, and reports what happened.

This package is the board's half. ``canonical``, ``documents``, ``approvals``, ``passkeys`` and ``hello``
read and check what crosses between the two; they touch no database. ``PRD-316`` section 11 is the
contract both halves are built to, and ``tests/fixtures/signed_approvals/examples.json`` holds the
examples both are tested against.
"""
