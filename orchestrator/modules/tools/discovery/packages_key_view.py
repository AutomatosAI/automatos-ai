"""PRD-299 wave 4 (marketplace): what ``platform_list_marketplace_packages`` takes.

A package is the Marketplace's own (a curated starter team): nothing in it is a person's or a workspace's, so a
server key holding ``marketplace:read`` reads each package as every other caller does, and its turn needs no change
to the answer. The one rule is the call's own, on every turn: a ``slug`` is text of at most ``MAX_SLUG`` characters
in the slugs' own form (lower-case letters, digits and dashes, starting with a letter or a digit), and
``showcase`` is true or false. A slug that names no package, or names one hidden for the workspace (the Socials
package while Socials is off), answers ``PACKAGE_NOT_FOUND``.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Optional

MAX_SLUG = 100
SLUG_FORM = re.compile(r"^[a-z0-9][a-z0-9-]*$")

BAD_SLUG = ("slug is a package's slug (lower-case letters, digits and dashes, at most 100 characters), as "
            "platform_list_marketplace_packages lists it.")
NOT_TRUE_OR_FALSE = "showcase is true or false."
PACKAGE_NOT_FOUND = "No Marketplace package has that slug. platform_list_marketplace_packages lists them."
PACKAGES_UNREAD = "The Marketplace's packages could not be read just now. Try again later."


def packages_refusal(params: Mapping[str, Any]) -> Optional[str]:
    """Why a packages call is refused before any query; None when it may run."""
    slug = params.get("slug")
    if slug is not None and (not isinstance(slug, str) or len(slug) > MAX_SLUG or not SLUG_FORM.match(slug)):
        return BAD_SLUG
    showcase = params.get("showcase")
    return None if showcase is None or isinstance(showcase, bool) else NOT_TRUE_OR_FALSE


__all__ = ["BAD_SLUG", "MAX_SLUG", "NOT_TRUE_OR_FALSE", "PACKAGES_UNREAD", "PACKAGE_NOT_FOUND", "SLUG_FORM",
           "packages_refusal"]
