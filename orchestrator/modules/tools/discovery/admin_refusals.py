"""What the executor's admin gate (US-003, F151) tells a person who is not a workspace owner or admin.

The gate refuses before the handler runs, so nothing was started. Most admin-only actions keep the
generic words; an action listed in ``OWN_WORDS`` says plainly what the person can do instead
(PRD-286 Wave 4: ask an owner or admin to connect or disconnect the app). The refusal's other keys
(``permission_denied``, ``required_role``) are the gate's and do not change.
"""
from __future__ import annotations

from typing import Dict

GENERIC = "Action '{action}' requires workspace admin or owner role."
OWN_WORDS: Dict[str, str] = {
    "platform_connect_app": ("Only a workspace owner or admin can connect an app, so nothing was started. "
                             "Ask an owner or admin to connect it on Tools & Integrations."),
    "platform_disconnect_app": ("Only a workspace owner or admin can disconnect an app, so nothing was changed. "
                                "Ask an owner or admin to disconnect it on Tools & Integrations."),
    # PRD-287 US-501: POST /api/keys needs workspace:manage, so the key card is an owner's or admin's.
    "platform_show_key_card": ("Only a workspace owner or admin can add a model key, so no key card was shown. "
                               "Ask an owner or admin to add it in Settings → Models."),
    # IDEA-068: POST /api/credentials/guided-setup needs workspace:manage + step-up.
    "platform_show_setup_card": ("Only a workspace owner or admin can connect workspace credentials, so no setup card was shown. "
                                 "Ask an owner or admin to connect it in Settings → Credentials."),
    # PRD-322 US-304: Zero-to-Site bootstrap creates/registers a PDLC app linked to a hosting credential.
    "platform_bootstrap_site_pdlc": ("Only a workspace owner or admin can bootstrap a Zero-to-Site repository and PDLC app, "
                                     "so nothing was changed. Ask an owner or admin to run this setup."),
}


def admin_refusal(action: str) -> str:
    """The admin gate's words for ``action``: its own when ``OWN_WORDS`` has them, else the generic ones."""
    return OWN_WORDS.get(action) or GENERIC.format(action=action)


__all__ = ["GENERIC", "OWN_WORDS", "admin_refusal"]
