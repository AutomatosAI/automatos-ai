"""PRD-300: dashboards, a workspace's own pages of figures, charts and tables, filled by feeds.

* ``shapes``: how an answer becomes the small data a tile binds to (§5.6), and the time words of a parameter;
* ``feeds``: what a feed is, where it reads from and whether a workspace may have it (§5.5);
* ``access``: who may open, make and change a dashboard (§5.4), and finding one for a caller;
* ``checks``: the checks a version passes before it is stored, in their order;
* ``records``: a dashboard is made, changed and deleted; ``reading``: read and listed;
* ``versions``: a version is saved, approved or refused; ``history``: the history and compare;
* ``answers`` and ``audit``: what the routes answer, and the audit row of each act;
* ``edits`` and ``change``: the page's edits to a tile, on the server, and Auto's change tool's flat change read and
  made with them; ``turn_drafts``: the drafts handed over earlier in a chat turn, so changes stack;
* ``one_tile``: one tile laid out from a feed and flat values, the document of Auto's tile in the chat.

Every function takes a ``services.module_host.module_pages.PageCaller`` and raises its ``PageProblem`` (a status
and a sentence), so the routes and Auto's tools run the same checks. Nothing here commits.
"""
