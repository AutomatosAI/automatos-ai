"""A workspace's spending limits (PRD-307 Wave 1).

One gate, in front of every model call ``LLMManager`` makes, on any key and in any edition:

* ``gate``: before a call, refuses it at the limit, or reserves what it may cost.
* ``settle``: the usage ledger adds a call's cost to the period's spend and gives the reservation back, in the
  transaction that writes the call's ``llm_usage`` row.
* ``known``: which workspaces have a limit, kept for 30 seconds, so a workspace with none costs no query.
* ``store``: the SQL. ``periods``: UTC days and months. ``estimate``: what a call may cost.
* ``notices``: tells the owners and admins. ``holds``, ``playbook_holds``: work that stopped, and its return.
* ``settings``: what ``/api/workspaces/current/budget`` reads and saves.
"""
