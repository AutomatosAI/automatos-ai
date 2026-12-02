"""A second package with the throwaway module's id."""

MODULE_ID = "acme.throwaway"


def register(host) -> None:
    """Registers nothing: the loader refuses the id before it is called."""
