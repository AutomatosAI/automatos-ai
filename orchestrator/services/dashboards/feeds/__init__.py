"""PRD-300 §5.5: feeds, what fills a dashboard's tiles.

Core's own numbers, a module's records, or a connected app's read-only action.

* ``definition``: a feed's definition checked for its structure (``checked_feed``, ``checked_feeds``), pure;
* ``read_rule``: whether an action only reads, by its name and the provider's mark, pure;
* ``reads``: core's named reads, the closed list an ``automatos`` feed may name, and who may use each;
* ``allowed``: whether a workspace may have a feed now (``feed_problem``, ``check_allowed``), with
  ``tool_allowed`` for a tool feed and ``connected`` for the connected apps and their actions;
* ``sources``: what a dashboard can read, for one caller (``list_sources``).
"""
