"""Registers the same page twice."""

MODULE_ID = "acme.pagetwice"


def register(host) -> None:
    """``overview``, then ``overview`` again."""
    host.add_page("overview")
    host.add_page("overview")
