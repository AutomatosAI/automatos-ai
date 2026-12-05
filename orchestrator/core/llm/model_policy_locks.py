"""Why a control on Settings → Models is locked (PRD-293 §4.10, US-216).

``GET /api/models/policy`` carries, beside the install's model lock (PRD-284, PRD-285 §5.9), one fact
per control the operator's model policy can lock: whether it is locked now and, when it is, why, as a
sentence a person reads. And one plain fact: whether a workspace may hold model keys of its own on this
install (``WORKSPACE_KEYS_ALLOWED``, PRD-287 D14; off, the install keeps model keys to itself).

These facts say only what the server already enforces, before a save; nothing here allows or refuses
anything. Each control and the check that refuses its write (``tests/test_prd293_us216_lock_reasons.py``
holds each pair together):

- ``provider``: the provider of Auto's platform default and of the System model
  (``model_policy_install.check_system_setting_write``);
- ``model``: the model of Auto, of an agent, of the platform default and of the System model, one of the
  models the lock allows (``check_install_chat_model``);
- ``embeddings``: the embedding provider, model and size (``check_system_setting_write``);
- ``install_keys``: the install's own provider keys (``PUT /api/keys/platform``,
  ``user_api_keys._enforce_install_provider``);
- ``workspace_keys``: adding, replacing or testing a workspace's own model key (``POST /api/keys``,
  ``user_api_keys.key_save_refusal``: keys kept to the install first, then the lock);
- ``use_own_key``: switching a provider's "use my key" on (``byok_override_refusal``: keys kept to the
  install first, then the lock). Switching one off is never refused.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from core.llm.model_policy_install import InstallModelPolicy

CONTROL_PROVIDER = "provider"
CONTROL_MODEL = "model"
CONTROL_EMBEDDINGS = "embeddings"
CONTROL_INSTALL_KEYS = "install_keys"
CONTROL_WORKSPACE_KEYS = "workspace_keys"
CONTROL_USE_OWN_KEY = "use_own_key"
CONTROLS = (
    CONTROL_PROVIDER,
    CONTROL_MODEL,
    CONTROL_EMBEDDINGS,
    CONTROL_INSTALL_KEYS,
    CONTROL_WORKSPACE_KEYS,
    CONTROL_USE_OWN_KEY,
)

# The keys these facts add to the policy answer.
KEY_CONTROLS = "controls"
KEY_WORKSPACE_KEYS_ALLOWED = "workspace_keys_allowed"
LOCK_FACT_KEYS = (KEY_CONTROLS, KEY_WORKSPACE_KEYS_ALLOWED)

# Under the install's model lock. ``{provider}`` is the locked provider's name.
LOCKED_PROVIDER = "The operator has locked this install's models to {provider}."
LOCKED_MODEL = "The operator allows only the models on this install's list."
LOCKED_EMBEDDINGS = "The operator has fixed this install's embedding model."
LOCKED_INSTALL_KEYS = "The operator has locked this install's models to {provider}, so no provider key is saved here."
LOCKED_WORKSPACE_KEYS = "The operator has locked this install's models to {provider}, so a workspace adds no model key."
LOCKED_USE_OWN_KEY = "The operator has locked this install's models to {provider}, so a workspace's own key stays off."
# With the install keeping model keys to itself.
KEPT_WORKSPACE_KEYS = "The operator keeps model keys to this install, so a workspace adds no key of its own."
KEPT_USE_OWN_KEY = "The operator keeps model keys to this install, so a workspace's own key is not used."


def _provider_name(policy: InstallModelPolicy) -> str:
    """The locked provider as a person reads it ("AWS Bedrock", "Your own model server")."""
    from core.llm.providers import get_spec

    spec = get_spec(policy.provider)
    return spec.label if spec is not None else policy.provider


def _lock_reasons(policy: Optional[InstallModelPolicy]) -> Mapping[str, Optional[str]]:
    """Each control's reason under the install's model lock; every one None when there is no lock."""
    if policy is None:
        return {control: None for control in CONTROLS}
    name = _provider_name(policy)
    return {
        CONTROL_PROVIDER: LOCKED_PROVIDER.format(provider=name),
        CONTROL_MODEL: LOCKED_MODEL,
        CONTROL_EMBEDDINGS: LOCKED_EMBEDDINGS,
        CONTROL_INSTALL_KEYS: LOCKED_INSTALL_KEYS.format(provider=name),
        CONTROL_WORKSPACE_KEYS: LOCKED_WORKSPACE_KEYS.format(provider=name),
        CONTROL_USE_OWN_KEY: LOCKED_USE_OWN_KEY.format(provider=name),
    }


def _reasons(policy: Optional[InstallModelPolicy], keys_allowed: bool) -> Mapping[str, Optional[str]]:
    """Each control's reason, in the order the server refuses: keys kept to the install comes before the lock
    on the two controls it touches (``refuse_when_keys_kept_to_install`` and ``byok_override_refusal`` ask it first)."""
    locked = _lock_reasons(policy)
    if keys_allowed:
        return locked
    return {
        **locked,
        CONTROL_WORKSPACE_KEYS: KEPT_WORKSPACE_KEYS,
        CONTROL_USE_OWN_KEY: KEPT_USE_OWN_KEY,
    }


def lock_facts(policy: Optional[InstallModelPolicy]) -> Dict[str, Any]:
    """What ``GET /api/models/policy`` adds for ``policy`` (the install's lock, or None):
    ``{"workspace_keys_allowed": bool, "controls": {control: {"locked": bool, "reason": str | None}}}``."""
    from core.llm.providers import workspace_keys_allowed

    keys_allowed = workspace_keys_allowed()
    reasons = _reasons(policy, keys_allowed)
    return {
        KEY_WORKSPACE_KEYS_ALLOWED: keys_allowed,
        KEY_CONTROLS: {control: {"locked": reasons[control] is not None, "reason": reasons[control]}
                       for control in CONTROLS},
    }
