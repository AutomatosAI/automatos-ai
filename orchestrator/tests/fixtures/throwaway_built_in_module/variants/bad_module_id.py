"""A ``MODULE_ID`` that is not a module id."""

MODULE_ID = "Acme Throwaway"


def register(host) -> None:
    """Never reached: the loader refuses the id first."""
