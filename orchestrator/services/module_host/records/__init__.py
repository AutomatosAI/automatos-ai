"""PRD-288 Wave 3 (§11.1 to §11.3): a module's records.

``declared`` reads a module's record types and actions from its ``records`` files; ``fields`` and ``rules`` check
a record's data against its type; ``store`` and ``query`` read and write records in a workspace; ``audit`` writes
the row each write leaves; ``export`` serves and deletes a module's records for a manager; ``retention`` removes
records past their type's ``remove_after_days``.
"""
