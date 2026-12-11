"""Whose internal user id a widget Marketplace answer carries.

The widget catalogue and its reviews are read by every workspace. A review's
``user_id`` and a widget's ``developer_id`` are ``users.id`` values: an answer
carries one only to that person (their own review, their own widget) and leaves
it out (None) for everyone else. The rows are built in ``services/widget_marketplace_reads.py``, for the REST
routes and the platform actions alike.
"""
from typing import Any, Optional


def person_id_for(person_id: Any, viewer_id: Any) -> Optional[str]:
    """``str(person_id)`` when the viewer is that person; None for anyone else."""
    if person_id is None or viewer_id is None or str(person_id) != str(viewer_id):
        return None
    return str(person_id)
