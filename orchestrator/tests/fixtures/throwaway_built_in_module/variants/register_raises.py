"""A ``register`` that raises."""

MODULE_ID = "acme.raises"
FAILURE = "the throwaway module failed on purpose"


def register(host) -> None:
    """Fails at once."""
    raise RuntimeError(FAILURE)
