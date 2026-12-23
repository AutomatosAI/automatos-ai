"""The workspace's model usage, read from ``llm_usage`` (PRD-54; PRD-299 wave 4).

``reads`` sums the workspace's per-call rows by a grouping, into the dashboard summary and into the daily cost
per route; ``spend`` compares models, projects the month and suggests savings; ``work_cost`` places the calls on
the tasks, Missions and Playbook runs that made them (PRD-307 Wave 3); ``shapes`` holds the answers' pydantic
models. The routes of ``api/llm_analytics.py`` and ``api/kpi_api.py`` and the platform actions of the analytics
category call the same functions, so a route and its action give the same numbers for the same rows.
"""
