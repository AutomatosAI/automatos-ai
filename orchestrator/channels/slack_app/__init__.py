"""The shared Slack app behind "Add to Slack" (PRD-314).

* ``tokens``: the one place a Slack channel's bot token is read, pasted or encrypted.
* ``state``: the single-use OAuth state, bound to a workspace and a person.
* ``oauth``: Slack's side: the authorise address, the code exchange and the revoke.
* ``connections``: the channel rows the shared app answers for, one per Slack team.
* ``events``: what one of Slack's event bodies asks for, decided from the body alone.
"""
