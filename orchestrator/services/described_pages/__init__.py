"""PRD-288 §11.4 to §11.6 (D33, D41): described pages, a module's pages written as data.

* ``catalogue.py``: the ten components a page may use, their caps and their words (``describe_catalogue``);
* ``document.py``: the one check every page document passes (``checked_document``), its digest and the lock rule,
  built on ``shape.py``, ``tree.py`` and ``meaning.py``;
* ``compare.py``: what changed between two versions of a page (``changes_between``).

Pure checks: no database, no route, nothing stored.
"""
