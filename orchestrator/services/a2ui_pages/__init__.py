"""PRD-300 §5.1 to §5.3 and §5.12: a page document in A2UI 1.0.

A page, stored and served, is one A2UI 1.0 ``createSurface`` message on a catalogue core owns. Pure: no database, no
route, nothing stored.

* ``catalogue.py``: the one table of the thirteen components; the catalog document (``catalog_document``, written
  by ``catalog_json.py``) and the words (``describe_catalogue``) come from it. Each property's kind is in
  ``kinds.py``, ``formats.py`` (``format``) and ``actions.py`` (a Button's ``action``);
* ``document.py``: the one check every page document passes (``checked_page``), built on ``envelope.py``,
  ``shape.py``, ``tree.py``, ``library.py`` (the only file that imports ``a2ui``) and ``by_kind.py``; and the small
  helpers (``digest_of``, ``dashboard_surface_id``, ``components_of``, ``feeds_of``, ``with_data_model``,
  ``data_model_update``);
* ``compare.py``: what changed between two versions (``changes_between``);
* ``convert.py``: a page in ``automatos-page/v1`` as an A2UI message (``from_page_v1``): a module's page that is
  still in the old format is read through it (``module_host.page_format``).

A module's page is checked here and then against its module (``module_host.page_format.checked_module_page``).
"""
