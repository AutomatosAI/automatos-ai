"""PRD-288 Wave 2: built-in module code, loaded at start-up from the packages ``BUILT_IN_MODULES`` names.

``loader.py`` imports each package and hands its ``register`` a host (``host.py``); ``registry.py`` keeps what each
registered; ``gate.py`` guards every built-in route. Nothing is imported here, so ``presence.py`` can read the
registry without loading the rest.
"""
