"""Has ``register`` and no ``MODULE_ID``."""


def register(host) -> None:
    """Never reached: the loader refuses a package with no MODULE_ID first."""
