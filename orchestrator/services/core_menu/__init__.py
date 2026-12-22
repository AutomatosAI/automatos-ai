"""PRD-288 US-105: one menu, served by core.

``entries`` holds core's own entries as data (Studio's menu, D19); ``gates`` decides who sees
each; ``document`` builds the §9.4 document ``GET /api/menu`` (``api/menu.py``) serves, with a
section for each module the caller may see (D23).
"""
