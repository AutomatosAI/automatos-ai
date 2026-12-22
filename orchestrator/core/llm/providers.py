"""
Provider registry (PRD-236 S0.1)
================================

The ONE list of LLM serving providers. Every surface that used to carry its
own copy — the BYOK list, the workspace allowlist, the marketplace probe
list, the factory's DIRECT_PROVIDERS / provider_map / config_map, the
manager's env map, the key validator, the frontend selects — reads from
here. A provider is code (it needs an adapter and a validator); a
workspace's keys and installs stay data.

Vocabulary: ``slug`` is the user-facing provider name (what ``user_api_keys.provider``,
``byok_overrides`` and ``model_config.provider`` store). ``enum_value`` is the
``LLMProvider`` member the adapter switch keys on (``bedrock`` → ``aws_bedrock``).
``aliases`` are the legacy strings still found in stored configs.

Terms (PRD-236 §Terms): NVIDIA's hosted endpoint is a trial — the user's key
is the user's own agreement with NVIDIA, so it is ``byok_only``: the saas
edition never resolves a platform-level NVIDIA key (the factory skips the
platform tiers, the platform-key endpoint refuses the slot).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from config import config
from core import editions
from core.llm.clients.base import LLMProvider

KIND_DIRECT = "direct"          # the vendor's own API
KIND_AGGREGATOR = "aggregator"  # many vendors behind one paid API (OpenRouter)
KIND_HOSTED_OPEN = "hosted_open"  # open models hosted by a third party (NVIDIA)
KIND_OWN = "own"                # a model server the organisation runs itself (PRD-285)

ADAPTER_OPENAI = "openai"
ADAPTER_ANTHROPIC = "anthropic"
ADAPTER_GOOGLE = "google"
ADAPTER_AZURE = "azure"
ADAPTER_BEDROCK = "bedrock"
ADAPTER_GROK = "grok"
ADAPTER_HUGGINGFACE = "huggingface"
ADAPTER_OPENAI_COMPATIBLE = "openai_compatible"
ADAPTER_NONE = "none"  # key-only providers (no chat client yet)

VALIDATION_MODELS_LIST = "models_list"
VALIDATION_NONE = "none"

ATTRIBUTION_TITLE = "Automatos AI"

# How a workspace key's saved endpoint is normalised (``ProviderSpec.endpoint_form``, PRD-285 §5.2).
ENDPOINT_AS_GIVEN = "as_given"      # stored exactly as typed, after trimming
ENDPOINT_AZURE_V1 = "azure_v1"      # Azure's resource URL, rewritten to its /openai/v1/ base
ENDPOINT_AWS_REGION = "aws_region"  # an AWS region name (eu-west-1), never a URL (#1173)

# PRD-285 §5.3: what is stored, and sent as the bearer, for a server that needs no key. The
# OpenAI client library needs a non-empty key; a server that takes none ignores it.
NO_KEY_PLACEHOLDER = "no-key-needed"

# What a key's own endpoint is called on screen and in a refusal: "address" for your own model server
# (PRD-285: its screens say "Address"), "region" for Bedrock (#1173), "endpoint" for every other provider.
ENDPOINT_NOUN_OWN = "address"
ENDPOINT_NOUN_REGION = "region"
ENDPOINT_NOUN = "endpoint"
# PRD-285 §5.12: shown under the endpoint input where the edition guards a workspace's endpoint
# (``guards_user_endpoints``): the guard at save and the pin at call take only a public https:// address.
PUBLIC_ENDPOINT_NOTE = (
    "This install calls only a public https:// address: one inside a private network, or plain http://, "
    "is refused."
)


@dataclass(frozen=True)
class ProviderSpec:
    slug: str
    label: str
    kind: str
    adapter: str
    enum_value: Optional[str] = None
    env_key: Optional[str] = None          # config.py attribute holding the platform/env key
    base_url_key: Optional[str] = None     # config.py attribute holding the base URL
    hosts_vendor_models: bool = False      # accepts "vendor/model" ids (openrouter, nvidia)
    byok_only: bool = False                # never a platform key in saas
    free: bool = False                     # the provider does not bill for calls
    price_multiplier: float = 1.0          # W0 interim pricing (W1 prices per catalogue row)
    validation: str = VALIDATION_NONE
    attribution_headers: bool = False      # send HTTP-Referer / X-Title (OpenRouter)
    reports_cost: bool = False             # returns the credits charged per call in ``usage.cost``
    # Passes Anthropic ``cache_control`` breakpoints through on an OpenAI-shaped
    # request (OpenRouter). The client then marks the stable system prefix and
    # asks for automatic caching of the conversation tail (2026-09-16).
    prompt_cache_control: bool = False
    # PRD-240: the provider-executed web search tool a request may carry, or None.
    # Attached by the client when config.WEB_ACCESS is on; the model decides when
    # to search and the provider bills each search on the user's own account.
    web_search_tool: Optional[str] = None
    openrouter_prefix: Optional[str] = None  # vendor → its OpenRouter id prefix
    aliases: Tuple[str, ...] = ()
    embeddings: bool = False
    key_placeholder: str = "Paste your API key"
    docs_url: Optional[str] = None
    terms_note: Optional[str] = None
    rate_limit_note: Optional[str] = None
    setup_note: Optional[str] = None       # how to fill in the provider's fields (#873)
    endpoint_placeholder: Optional[str] = None  # set: a key carries its own endpoint (#873)
    # set: a key may carry the workspace it bills (an organization-level Anthropic key, 9 Oct 2026)
    workspace_id_placeholder: Optional[str] = None
    # PRD-278 US-103: the client can sign with the pod's own cloud role (the SDK's chain)
    # in place of a key, when AWS_USE_WORKLOAD_IDENTITY is on.
    workload_identity: bool = False
    # PRD-285 §5.1: the model field is the server's own name for the model (an Azure deployment,
    # a model on your own server). It is never read as another vendor's name, never rewritten.
    names_as_given: bool = False
    key_optional: bool = False             # PRD-285 §5.3: a key may be left empty
    # PRD-285 §5.6: a call meant for this provider is never sent to another provider.
    no_fallback: bool = False
    # PRD-285 §5.12: the endpoint input's placeholder where the edition guards a workspace's endpoint
    # (``guards_user_endpoints``): there only a public https:// address is taken. None: the one above.
    public_endpoint_placeholder: Optional[str] = None
    endpoint_form: str = ENDPOINT_AS_GIVEN  # how a key's saved endpoint is normalised
    endpoint_noun: Optional[str] = None     # what the key's endpoint is called, if not the default (#1173)
    # The config.py attribute holding the install's own endpoint, for a provider whose key carries one.
    install_endpoint_key: Optional[str] = None
    # PRD-287 R7: the config.py switch that must be on for the env key to count for chat calls, for a
    # provider whose env key other services share (Bedrock's AWS_ACCESS_KEY_ID is also the file store's).
    env_key_switch: Optional[str] = None

    @property
    def chat(self) -> bool:
        return self.adapter != ADAPTER_NONE


_NVIDIA_TERMS = (
    "NVIDIA's hosted API is a trial: internal testing and evaluation only, not "
    "production, and no personal, financial or health data (NVIDIA API Trial Terms "
    "§1.2, §1.4, §4.3). Your key is your own agreement with NVIDIA."
)
_NVIDIA_RATE_LIMIT = (
    "NVIDIA's free tier allows about 40 requests per minute per key, and a popular "
    "model can be at capacity (429 within a second even on your first call). The "
    "call fails; it is never rerouted to a paid provider. Wait a minute or pick "
    "another NVIDIA route — the smaller Nemotron models usually answer at once."
)

# #873: Azure OpenAI is part of Microsoft Foundry; the client calls its v1 route.
_AZURE_DOCS = "https://learn.microsoft.com/azure/foundry/openai/api-version-lifecycle"
_AZURE_SETUP = (
    "The model field is your deployment name in Microsoft Foundry, not the model's "
    "name. The endpoint is your resource URL (https://<resource>.openai.azure.com), "
    "saved with this key."
)
_AZURE_ENDPOINT_PLACEHOLDER = "https://<resource>.openai.azure.com"

# 9 Oct 2026: a key created at organization level must name a workspace on every call.
_ANTHROPIC_SETUP = (
    "A key created inside a Claude Console workspace needs nothing else. A key created "
    "at organization level also needs the workspace it bills: its ID (wrkspc_…) is on "
    "the workspace's page in the Console."
)
_ANTHROPIC_WORKSPACE_PLACEHOLDER = "wrkspc_… (organization-level keys only)"

# PRD-285: a model server the organisation runs (vLLM, Ollama, LM Studio, llama.cpp, TGI).
_OWN_SERVER_SETUP = (
    "The address is where your server answers the OpenAI protocol; include /v1 where the "
    "server needs it. The model names are your server's own."
)
_OWN_SERVER_ENDPOINT_PLACEHOLDER = "http://model-server:8000/v1"
_OWN_SERVER_PUBLIC_ENDPOINT_PLACEHOLDER = "https://models.example.com/v1"
_OWN_SERVER_KEY_PLACEHOLDER = "Leave empty if your server needs no key"

_SPECS: Tuple[ProviderSpec, ...] = (
    ProviderSpec(
        slug="openai", label="OpenAI", kind=KIND_DIRECT, adapter=ADAPTER_OPENAI,
        enum_value="openai", env_key="OPENAI_API_KEY", validation=VALIDATION_MODELS_LIST,
        openrouter_prefix="openai/", embeddings=True, key_placeholder="sk-…",
        docs_url="https://platform.openai.com/api-keys",
    ),
    ProviderSpec(
        slug="anthropic", label="Anthropic", kind=KIND_DIRECT, adapter=ADAPTER_ANTHROPIC,
        enum_value="anthropic", env_key="ANTHROPIC_API_KEY", validation=VALIDATION_MODELS_LIST,
        openrouter_prefix="anthropic/", key_placeholder="sk-ant-…",
        docs_url="https://console.anthropic.com/settings/keys",
        setup_note=_ANTHROPIC_SETUP, workspace_id_placeholder=_ANTHROPIC_WORKSPACE_PLACEHOLDER,
    ),
    ProviderSpec(
        slug="google", label="Google", kind=KIND_DIRECT, adapter=ADAPTER_GOOGLE,
        enum_value="google", env_key="GOOGLE_API_KEY", validation=VALIDATION_MODELS_LIST,
        openrouter_prefix="google/", embeddings=True, key_placeholder="AIza…",
        docs_url="https://aistudio.google.com/app/apikey",
    ),
    ProviderSpec(
        slug="openrouter", label="OpenRouter", kind=KIND_AGGREGATOR, adapter=ADAPTER_OPENAI_COMPATIBLE,
        enum_value="openrouter", env_key="OPENROUTER_API_KEY", base_url_key="OPENROUTER_BASE_URL",
        hosts_vendor_models=True, validation=VALIDATION_MODELS_LIST, attribution_headers=True,
        reports_cost=True, embeddings=True, key_placeholder="sk-or-…", docs_url="https://openrouter.ai/keys",
        web_search_tool="openrouter:web_search", prompt_cache_control=True,
    ),
    ProviderSpec(
        slug="nvidia", label="NVIDIA", kind=KIND_HOSTED_OPEN, adapter=ADAPTER_OPENAI_COMPATIBLE,
        enum_value="nvidia", env_key="NVIDIA_API_KEY", base_url_key="NVIDIA_BASE_URL",
        hosts_vendor_models=True, byok_only=True, free=True, price_multiplier=0.0,
        validation=VALIDATION_MODELS_LIST, key_placeholder="nvapi-…",
        docs_url="https://build.nvidia.com/", terms_note=_NVIDIA_TERMS,
        rate_limit_note=_NVIDIA_RATE_LIMIT,
    ),
    ProviderSpec(
        slug="deepseek", label="DeepSeek", kind=KIND_DIRECT, adapter=ADAPTER_OPENAI_COMPATIBLE,
        enum_value="deepseek", env_key="DEEPSEEK_API_KEY", base_url_key="DEEPSEEK_BASE_URL",
        validation=VALIDATION_MODELS_LIST, openrouter_prefix="deepseek/", key_placeholder="sk-…",
        docs_url="https://platform.deepseek.com/api_keys",
    ),
    ProviderSpec(
        slug="azure", label="Azure OpenAI (Microsoft Foundry)", kind=KIND_DIRECT, adapter=ADAPTER_AZURE,
        enum_value="azure", env_key="AZURE_OPENAI_API_KEY", aliases=("azure_openai",),
        docs_url=_AZURE_DOCS, setup_note=_AZURE_SETUP, endpoint_placeholder=_AZURE_ENDPOINT_PLACEHOLDER,
        workload_identity=True, names_as_given=True, endpoint_form=ENDPOINT_AZURE_V1,
        install_endpoint_key="AZURE_OPENAI_ENDPOINT", embeddings=True,
    ),
    ProviderSpec(
        slug="bedrock", label="AWS Bedrock", kind=KIND_DIRECT, adapter=ADAPTER_BEDROCK,
        enum_value="aws_bedrock", env_key="AWS_ACCESS_KEY_ID", aliases=("aws_bedrock",),
        docs_url="https://console.aws.amazon.com/bedrock", workload_identity=True, embeddings=True,
        env_key_switch="BEDROCK_USES_ENVIRONMENT_CREDENTIALS",
        endpoint_placeholder="eu-west-1", endpoint_form=ENDPOINT_AWS_REGION, endpoint_noun=ENDPOINT_NOUN_REGION,
    ),
    ProviderSpec(
        slug="grok", label="Grok / xAI", kind=KIND_DIRECT, adapter=ADAPTER_GROK,
        enum_value="grok", env_key="XAI_API_KEY", aliases=("x-ai", "xai"),
        openrouter_prefix="x-ai/", docs_url="https://console.x.ai",
    ),
    ProviderSpec(
        slug="cohere", label="Cohere", kind=KIND_DIRECT, adapter=ADAPTER_NONE,
        env_key="COHERE_API_KEY", embeddings=True,
        docs_url="https://dashboard.cohere.com/api-keys",
    ),
    ProviderSpec(
        slug="huggingface", label="HuggingFace", kind=KIND_DIRECT, adapter=ADAPTER_HUGGINGFACE,
        enum_value="huggingface", env_key=None, embeddings=True,  # credential store only
        docs_url="https://huggingface.co/settings/tokens",
    ),
    ProviderSpec(
        slug="own_server", label="Your own model server", kind=KIND_OWN, adapter=ADAPTER_OPENAI_COMPATIBLE,
        enum_value="own_server", env_key="OWN_MODEL_API_KEY", base_url_key="OWN_MODEL_BASE_URL",
        install_endpoint_key="OWN_MODEL_BASE_URL", byok_only=True, free=True, price_multiplier=0.0,
        validation=VALIDATION_MODELS_LIST, names_as_given=True, key_optional=True, no_fallback=True,
        endpoint_placeholder=_OWN_SERVER_ENDPOINT_PLACEHOLDER,
        public_endpoint_placeholder=_OWN_SERVER_PUBLIC_ENDPOINT_PLACEHOLDER,
        key_placeholder=_OWN_SERVER_KEY_PLACEHOLDER, setup_note=_OWN_SERVER_SETUP,
    ),
)

REGISTRY: Dict[str, ProviderSpec] = {s.slug: s for s in _SPECS}

_ALIAS_INDEX: Dict[str, str] = {}
for _s in _SPECS:
    for _a in _s.aliases:
        _ALIAS_INDEX[_a] = _s.slug
    if _s.enum_value and _s.enum_value != _s.slug:
        _ALIAS_INDEX[_s.enum_value] = _s.slug


def normalize_slug(provider: Optional[str]) -> Optional[str]:
    """Canonical slug for any provider string the platform has ever stored."""
    if not provider:
        return None
    key = str(provider).strip().lower()
    if key in REGISTRY:
        return key
    return _ALIAS_INDEX.get(key)


def get_spec(provider: Optional[str]) -> Optional[ProviderSpec]:
    slug = normalize_slug(provider)
    return REGISTRY.get(slug) if slug else None


def all_slugs() -> List[str]:
    return [s.slug for s in _SPECS]


def chat_slugs() -> List[str]:
    return [s.slug for s in _SPECS if s.chat]


def byok_slugs() -> List[str]:
    """Providers a workspace may add its own key for (every registered provider)."""
    return all_slugs()


def known_provider_names() -> frozenset:
    """Every string that names a registered provider: slugs, aliases, enum values."""
    names = set(REGISTRY.keys()) | set(_ALIAS_INDEX.keys())
    return frozenset(names)


def routable_provider_names() -> frozenset:
    """Names of providers that have a chat adapter (the factory can route to them).

    Key-only providers (cohere) are deliberately absent: a model configured
    against one keeps taking the legacy unknown-provider path (OpenRouter).
    """
    names = set()
    for spec in _SPECS:
        if not spec.chat:
            continue
        names.add(spec.slug)
        names.update(spec.aliases)
        if spec.enum_value:
            names.add(spec.enum_value)
    return frozenset(names)


def platform_key_allowed(provider: Optional[str], billing: Optional[bool] = None) -> bool:
    """May the operator hold a platform-level key for this provider?

    ``byok_only`` providers are refused where Automatos bills (PRD-236 §Terms): it
    would be reselling the key. Where it does not bill, the operator pays the
    provider, so their key is their own. ``billing`` defaults to the running
    edition's capability (``core.editions``).
    """
    spec = get_spec(provider)
    if spec is None:
        return False
    billing = editions.current().billing if billing is None else billing
    return not (spec.byok_only and billing)


# PRD-287 D14: why a workspace's own key is refused while the install keeps keys to itself.
WORKSPACE_KEYS_REFUSED = (
    "This install does not allow a workspace's own model keys: its models run on the install's keys."
)


def workspace_keys_allowed() -> bool:
    """May a workspace use a model key of its own (``WORKSPACE_KEYS_ALLOWED``, PRD-287 D14)? Off, the routes
    that save a key or switch one on refuse, and the key resolver never reads a workspace's own key."""
    return bool(config.WORKSPACE_KEYS_ALLOWED)


def platform_key_slugs(billing: Optional[bool] = None) -> List[str]:
    return [s.slug for s in _SPECS if platform_key_allowed(s.slug, billing)]


def enum_for(provider: Optional[str]) -> Optional[LLMProvider]:
    spec = get_spec(provider)
    if spec is None or not spec.enum_value:
        return None
    try:
        return LLMProvider(spec.enum_value)
    except ValueError:
        return None


def env_api_key(provider: Optional[str]) -> Optional[str]:
    spec = get_spec(provider)
    if spec is None or not spec.env_key:
        return None
    return getattr(config, spec.env_key, None) or None


def env_chat_key(provider: Optional[str]) -> Optional[str]:
    """The env key as the key of a chat call: ``env_api_key``, except for a provider whose env key other
    services share (``env_key_switch``) while that switch is off. PRD-287 R7 (D22): the default compose
    file sets ``AWS_ACCESS_KEY_ID`` to the file store's user, which is no Bedrock key. The key resolver's
    env tier and ``install_lane`` read this, and a settings tier's chat call the same rule
    (``env_key_counts_for_chat``), so what is offered and what is called agree. Bedrock embeddings and
    object storage read the env key as before."""
    return env_api_key(provider) if env_key_counts_for_chat(provider) else None


def env_key_counts_for_chat(provider: Optional[str]) -> bool:
    """False only for a provider whose env key other services share (``env_key_switch``) while that
    switch is off (PRD-287 R7): its env key is then no key for a chat call."""
    spec = get_spec(provider)
    return not (spec is not None and spec.env_key_switch and not getattr(config, spec.env_key_switch, False))


def runs_on_workload_identity(provider: Optional[str]) -> bool:
    """True when this provider's calls are signed by the pod's own cloud role, with no key.

    PRD-278 US-103 (Bedrock + ``AWS_USE_WORKLOAD_IDENTITY``) and ENT-016 (Microsoft Foundry
    ``azure`` + ``AZURE_USE_WORKLOAD_IDENTITY`` with ``AZURE_OPENAI_ENDPOINT`` set).
    """
    spec = get_spec(provider)
    if not (spec and spec.workload_identity):
        return False
    if spec.slug == "azure":
        from core.azure_identity import azure_workload_identity_enabled

        return azure_workload_identity_enabled() and bool(install_endpoint("azure"))
    return bool(config.AWS_USE_WORKLOAD_IDENTITY)


def stored_provider_enum(provider: Optional[str]) -> Optional[LLMProvider]:
    """The ``LLMProvider`` a provider name stored on an agent or a settings tier runs as, or None.

    The name's own value (``LLMProvider(name)``), for the paths that accept nothing else: agent
    activation and the settings loader. PRD-278 US-105: with ``AWS_USE_WORKLOAD_IDENTITY`` on, a
    provider whose calls the install's role signs (Bedrock) runs as its member under any name the
    registry knows for it (``bedrock``, ``aws_bedrock``), through ``enum_for``, as agent creation
    and the spoken model already do.
    """
    if runs_on_workload_identity(provider):
        return enum_for(provider)
    try:
        return LLMProvider(provider)
    except ValueError:
        return None


def _region_or_default(provider: Optional[str], saved: Optional[str]) -> Optional[str]:
    if normalize_slug(provider) == "azure":
        return saved or install_endpoint("azure")
    from core.llm.clients.bedrock_client import DEFAULT_REGION

    return saved or config.AWS_REGION or DEFAULT_REGION


def workload_identity_region(provider: Optional[str], named: Optional[str] = None, *,
                             on_role: bool = False) -> Optional[str]:
    """The region a call for ``provider`` goes to, with ``AWS_USE_WORKLOAD_IDENTITY`` on and a
    provider whose calls the install's role signs (Bedrock), PRD-278 US-105:

    - a call on the install's role (``on_role``): the install's region, ``AWS_REGION``;
    - a config that carries its own key: the region that key names (``named``), and
      ``AWS_REGION`` when it names none.

    With ``AWS_USE_WORKLOAD_IDENTITY`` off, a workspace Bedrock key still keeps the region it
    names (#1173). Returns None when the caller keeps its own region.
    A Bedrock config carries its region in ``base_url``.
    """
    saved = named if (named and not on_role) else None
    if runs_on_workload_identity(provider):
        return _region_or_default(provider, saved)
    spec = get_spec(provider)
    if spec and spec.endpoint_form == ENDPOINT_AWS_REGION:
        return saved
    return None


def base_url_for(provider: Optional[str]) -> Optional[str]:
    spec = get_spec(provider)
    if spec is None or not spec.base_url_key:
        return None
    return getattr(config, spec.base_url_key, None) or None


def headers_for(provider: Optional[str]) -> Dict[str, str]:
    spec = get_spec(provider)
    if spec is None or not spec.attribution_headers:
        return {}
    return {"HTTP-Referer": config.OPENROUTER_SITE_URL, "X-Title": ATTRIBUTION_TITLE}


def hosts_vendor_models(provider: Optional[str]) -> bool:
    spec = get_spec(provider)
    return bool(spec and spec.hosts_vendor_models)


def model_is_deployment_name(provider: Optional[str]) -> bool:
    """Is this provider's model field a name the customer chose (Azure deployments, #873; a
    model on your own server, PRD-285)? The spec's ``names_as_given``."""
    spec = get_spec(provider)
    return bool(spec and spec.names_as_given)


def never_rerouted(provider: Optional[str]) -> bool:
    """Is a call meant for this provider never sent to another one (``no_fallback``, PRD-285 §5.6)?"""
    spec = get_spec(provider)
    return bool(spec and spec.no_fallback)


def stays_put(provider: Optional[str]) -> bool:
    """Is a keyless call for ``provider`` never moved to OpenRouter (the fallback, PRD-287 R6): one the
    install's cloud role signs for (PRD-278 US-105), or one whose calls are never rerouted (PRD-285 §5.6)?
    The agent factory's fallback asks it, and so does the model an installed agent takes (US-404)."""
    return runs_on_workload_identity(provider) or never_rerouted(provider)


def install_endpoint(provider: Optional[str]) -> Optional[str]:
    """The install's own endpoint for a provider whose key carries one (``install_endpoint_key``), or None."""
    spec = get_spec(provider)
    if spec is None or not spec.install_endpoint_key:
        return None
    return getattr(config, spec.install_endpoint_key, None) or None


# How the install itself calls a provider with no workspace's key and no stored key (``install_lane``),
# in the order the key resolver tries them (``key_resolver._platform_key``, then ``_role_key``).
INSTALL_LANE_ENV = "env"                      # the config's env key
INSTALL_LANE_OWN_ADDRESS = "install_server"   # the install's own model server's address, no key (PRD-285 §5.3)
INSTALL_LANE_ROLE = "workload_identity"       # the pod's own cloud role (PRD-278 US-103)


def install_lane(provider: Optional[str]) -> Optional[str]:
    """Which of the install's own lanes serves this provider, or None: an env key (``env_chat_key``), then,
    for a provider whose key is optional, the install's own endpoint (PRD-285 §5.3), then the pod's own
    role (PRD-278 US-103). Presence only: never the key."""
    if env_chat_key(provider):
        return INSTALL_LANE_ENV
    spec = get_spec(provider)
    if spec and spec.key_optional and install_endpoint(provider):
        return INSTALL_LANE_OWN_ADDRESS
    return INSTALL_LANE_ROLE if runs_on_workload_identity(provider) else None


def install_can_call(provider: Optional[str]) -> bool:
    """Can the install itself call this provider, with no workspace's key (``install_lane``)?"""
    return install_lane(provider) is not None


def _guards_endpoints(guarded: Optional[bool]) -> bool:
    """``guarded`` when given, else the running edition's ``guards_user_endpoints``, read now."""
    return editions.current().guards_user_endpoints if guarded is None else guarded


def endpoint_noun(provider: Optional[str]) -> str:
    """What a key's own endpoint is called for this provider: its ``endpoint_noun`` when set (Bedrock's
    "region", #1173), "address" for your own model server (kind ``own``, PRD-285), else "endpoint"."""
    spec = get_spec(provider)
    if spec is not None and spec.endpoint_noun:
        return spec.endpoint_noun
    return ENDPOINT_NOUN_OWN if spec is not None and spec.kind == KIND_OWN else ENDPOINT_NOUN


def endpoint_placeholder_for(spec: ProviderSpec, guarded: Optional[bool] = None) -> Optional[str]:
    """The endpoint input's example for ``spec``: its public one where the edition guards a workspace's
    endpoint and it has one (``public_endpoint_placeholder``, PRD-285 §5.12), else its own; None for a
    provider whose key takes no endpoint."""
    if spec.public_endpoint_placeholder and _guards_endpoints(guarded):
        return spec.public_endpoint_placeholder
    return spec.endpoint_placeholder


def endpoint_note(spec: ProviderSpec, guarded: Optional[bool] = None) -> Optional[str]:
    """``PUBLIC_ENDPOINT_NOTE`` for a provider whose key takes a URL endpoint, where the edition guards a
    workspace's endpoint (PRD-285 §5.12); else None."""
    if not spec.endpoint_placeholder or spec.endpoint_form == ENDPOINT_AWS_REGION:
        return None
    return PUBLIC_ENDPOINT_NOTE if _guards_endpoints(guarded) else None


# A bare model id that names its vendor, for the factory's mismatch rule.
_VENDOR_BY_MODEL_PREFIX = (
    ("gemini", "google"),
    ("claude", "anthropic"),
    (("gpt-", "o1", "o3", "o4"), "openai"),
    ("grok", "grok"),
)


def mismatched_vendor(provider: str, model_lower: str, direct_providers) -> Optional[str]:
    """The vendor a model id names when it isn't ``provider``'s, else None.

    #873: an Azure model field is a deployment name, and Foundry suggests the model's
    own name for it ("gpt-4o"). It names no vendor, so Azure is never "corrected" to
    OpenAI, which sent those agents' calls to OpenAI or OpenRouter instead.
    """
    if provider not in direct_providers or model_is_deployment_name(provider):
        return None
    inferred = next((vendor for prefix, vendor in _VENDOR_BY_MODEL_PREFIX if model_lower.startswith(prefix)), None)
    return inferred if inferred != provider else None


def openrouter_prefix_for(provider: Optional[str]) -> Optional[str]:
    spec = get_spec(provider)
    return spec.openrouter_prefix if spec else None


def openrouter_model_id(vendor_provider: Optional[str], model_id: str) -> str:
    """A vendor's model id in OpenRouter's form (unchanged when already prefixed, or
    when the vendor has no OpenRouter prefix). A direct Claude id becomes OpenRouter's
    dotted twin (``claude-haiku-5-5`` → ``anthropic/claude-haiku-5.5``): OpenRouter
    lists no hyphenated Claude id."""
    from core.llm.anthropic_ids import DIRECT_ID_PREFIX, OPENROUTER_PREFIX, openrouter_twin_id

    if "/" in model_id:
        return model_id
    prefix = openrouter_prefix_for(vendor_provider)
    if prefix == OPENROUTER_PREFIX and model_id.startswith(DIRECT_ID_PREFIX):
        return openrouter_twin_id(model_id)
    return f"{prefix}{model_id}" if prefix else model_id


def price_multiplier_for(provider: Optional[str]) -> float:
    """W0 interim pricing: a free route books zero. Unknown providers price as-is."""
    spec = get_spec(provider)
    return float(spec.price_multiplier) if spec else 1.0


def to_public_dict(spec: ProviderSpec, billing: Optional[bool] = None,
                   guarded: Optional[bool] = None) -> Dict[str, object]:
    """The registry as the UI sees it — never a key, never a config attribute name. A workspace may add
    its own key for every provider (``byok``). Where the edition guards a workspace's endpoint
    (``guarded``, default the running edition's), a key's endpoint is a public https:// address: the
    input's example (``endpoint_placeholder_for``) and its note (``endpoint_note``) say so (PRD-285 §5.12)."""
    return {
        "slug": spec.slug,
        "label": spec.label,
        "kind": spec.kind,
        "chat": spec.chat,
        "embeddings": spec.embeddings,
        "byok": True,
        "key_optional": spec.key_optional,
        # Your own model server's install key is OWN_MODEL_API_KEY only (PRD-285 §5.3): the platform
        # keys card never offers it, though the resolver still reads that setting.
        "platform_key": spec.kind != KIND_OWN and platform_key_allowed(spec.slug, billing),
        "hosts_vendor_models": spec.hosts_vendor_models,
        "free": spec.free,
        "key_placeholder": spec.key_placeholder,
        "docs_url": spec.docs_url,
        "terms_note": spec.terms_note,
        "rate_limit_note": spec.rate_limit_note,
        "setup_note": spec.setup_note,
        "endpoint_placeholder": endpoint_placeholder_for(spec, guarded),
        "endpoint_note": endpoint_note(spec, guarded),
        "endpoint_form": spec.endpoint_form,
        "workspace_id_placeholder": spec.workspace_id_placeholder,
    }


BILLING_METERED = "metered"          # a paid API route (platform key or BYOK)
BILLING_FREE = "free"                # the provider does not bill for calls (NVIDIA trial)
BILLING_SUBSCRIPTION = "subscription"  # the user's own CLI plan (Claude Code, Codex)
BILLING_UNKNOWN = "unknown"

# PRD-251 D13: the ``media`` lane's own renderer. A render on the media-render
# service costs nothing per call: it books its rendered seconds as units at $0,
# and the monthly render quota reads them. Paid media rows name the workspace's
# Composio toolkit (``fal_ai``, ``kieai``, …) and read under that slug.
MEDIA_RENDER_PROVIDER = "media_render"
MEDIA_RENDER_LABEL = "Media render"


def describe_usage_provider(provider: Optional[str]) -> Dict[str, object]:
    """How a ``llm_usage.provider`` value reads on the analytics page.

    Covers the registry (API providers), the session runtimes
    (``claude_code`` / ``codex``), which are not API providers and never carry
    a key, and the media renderer. ``billing`` is what the calls cost the
    operator: metered, free or subscription. Unknown slugs keep their name so
    an old row is never hidden.
    """
    from core.cli_runtime import BILLING_SUBSCRIPTION as _SUB, USAGE_PROVIDER_LABELS

    raw = str(provider or "").strip().lower()
    if raw in USAGE_PROVIDER_LABELS:
        return {"slug": raw, "label": USAGE_PROVIDER_LABELS[raw], "kind": "runtime", "billing": _SUB}
    if raw == MEDIA_RENDER_PROVIDER:
        return {"slug": raw, "label": MEDIA_RENDER_LABEL, "kind": "media", "billing": BILLING_FREE}
    spec = get_spec(raw)
    if spec is None:
        return {"slug": raw or "unknown", "label": raw or "unknown", "kind": "unknown", "billing": BILLING_UNKNOWN}
    return {
        "slug": spec.slug,
        "label": spec.label,
        "kind": spec.kind,
        "billing": BILLING_FREE if spec.free else BILLING_METERED,
    }


def public_registry() -> Dict[str, object]:
    """The registry with the running edition's name, each provider's ``platform_key`` by its billing
    and its endpoint's example and note by whether it guards a workspace's endpoint, and whether a
    workspace may add a key of its own (``workspace_keys``, PRD-287 D14)."""
    capabilities = editions.current()
    return {
        "edition": editions.current_name(),
        "workspace_keys": workspace_keys_allowed(),
        "providers": [to_public_dict(s, capabilities.billing, capabilities.guards_user_endpoints) for s in _SPECS],
    }
