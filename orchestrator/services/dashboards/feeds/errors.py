"""PRD-300 §5.5: the one error a feed's checks raise.

``FeedRefused`` carries one sentence for a person that names the feed's key and what is wrong. The service that
saves a version turns it into its answer; Auto's tools give the sentence back so the document can be corrected.
"""
from __future__ import annotations


class FeedRefused(Exception):
    """A feed definition, or a feed in this workspace, that core will not take: ``message`` is one sentence that
    names the feed's key and what is wrong."""

    message: str

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


__all__ = ["FeedRefused"]
