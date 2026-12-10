"""PRD-270 W2 (K8) — the item bundle format, schema 1: its caps, its patterns and its specs.

One JSON document per approved item (an agent, a Playbook, a package or a plugin) travels from
Automatos Cloud to a local install. The specs below are what ``validate.py`` walks. An object spec
names every key it allows, so a key outside the spec, at any depth, is refused: only the spec's
keys can ever cross. A key an object spec does not mark optional is required. An optional key is
absent rather than null, except where its spec allows null (a step's ``agent`` and ``pass_to``).
A package member's ``type`` says which member spec it follows. A Playbook's agent step names an
agent of the bundle and carries its prompt_template; its document step names none (validate.py
checks both). A step may carry a review gate (PRD-298): ``review_gate``, an object of
``send_back_to`` (an earlier step's order) and, optionally, ``max_loops``. Only its shape is
checked here; the local import's model check (WorkflowTemplate.validate_steps) refuses a gate that
could not work, such as one naming no earlier agent step. An install from before the key refuses a
bundle whose step carries one ('unknown-key').

A module's manifest (PRD-288 §9.1) is a bundle of type 'module' on the same envelope. Only its shape is
checked here; the module host checks its meaning (services/module_host/manifest.py). The Marketplace
never carries one: the items feed reads FEED_TYPES only, so a catalogue entry of type 'module' is
skipped as an unknown type is.

Stricter than K8's text, from the US-270-11c reviews: a package's setup objects take only the keys
the seeds write and the web reads (K8 allowed any key on a pattern, which no allowlist covers); a
plugin's scan report says only what the scanner says of a plugin it calls safe; a finding's file is
a relative path; a plugin's author holds no '@' (K9: never an email).

The caps come from the columns the local install writes (core.py: Agent.name String(255),
marketplace_category String(100), version String(50); composio_cache.py: app_name String(100);
the personas, plugins and packages tables' slugs; marketplace_plugins.py: author String(255),
license String(100)). Standard library only: the hosted export and the local import share this
package.
"""
from __future__ import annotations

import re
from types import MappingProxyType
from typing import Any, Mapping, Optional, Tuple

Spec = Mapping[str, Any]

BUNDLE_SCHEMA = 1

# The envelope, every type.
EXTERNAL_ID_LENGTH = 32
EXTERNAL_ID_PATTERN = r"^[0-9a-f]{32}$"
VERSION_MAX = 32
VERSION_PATTERN = r"^[0-9A-Za-z][0-9A-Za-z.-]{0,31}$"
NAME_MAX = 255
DESCRIPTION_MAX = 4000
CATEGORY_MAX = 100
ICON_MAX = 16
# An emoji or a short name, never an image URL, which a card would load from anywhere: of ASCII only
# letters, digits, space, '_' and '-' (so no '/', '\\', ':', '.', '%' or '@'), and any character past
# the C1 controls, which emoji and their joiners are.
ICON_PATTERN = r"^(?:[A-Za-z0-9 _-]|[^\x00-\x9f])*$"
TAGS_MAX = 20
TAG_MAX = 64
PUBLISHER_NAME_MAX = 100
# A revision is the sha256 of a bundle's canonical bytes; a local Cloud row's version is
# '<version>+<the revision's first 12>' (canonical.local_version, K10): at most 45 characters, under
# Agent.version's and WorkflowTemplate.version's String(50).
REVISION_PATTERN = r"^[0-9a-f]{64}$"
LOCAL_REVISION_LENGTH = 12
LOCAL_VERSION_MAX = VERSION_MAX + 1 + LOCAL_REVISION_LENGTH

# An agent.
AGENT_TYPE_MAX = 100
PROMPT_TEXT_MAX = 32768
PERSONA_SLUG_MAX = 100
PERSONA_SLUG_PATTERN = r"^[a-z0-9][a-z0-9-]{0,99}$"
MODEL_ID_MAX = 255
MODEL_ID_PATTERN = r"^[A-Za-z0-9._:/-]{1,255}$"
PROVIDER_MAX = 50
PROVIDER_PATTERN = r"^[a-z0-9_.-]{1,50}$"
SKILLS_MAX = 50
SKILL_NAME_MAX = 255
APPS_MAX = 50
APP_MAX = 100
APP_PATTERN = r"^[A-Z0-9_]{1,100}$"
PLUGINS_MAX = 20
PLUGIN_SLUG_MAX = 100
PLUGIN_SLUG_PATTERN = r"^[a-z0-9][a-z0-9-]{0,99}$"

# The targets a reference names (refs.py): a seeded agent's slug, a seeded Playbook's template id,
# a display name.
AGENT_SLUG_MAX = 255
AGENT_SLUG_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,254}$"
TEMPLATE_ID_MAX = 100
TEMPLATE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$"
REF_NAME_MAX = 255

# A Playbook. STEP_KEYS are the keys a stored step carries (core.py PLAYBOOK_STEP_FIELDS, the
# document step's, seed_socials_package.py, and PRD-298's review gate) less agent_id, which names a
# row of the submitter's workspace: a bundle's step names its agent by a local id of the bundle's
# `agents` instead.
LOCAL_ID_PATTERN = r"^a[0-9]{1,3}$"
AGENTS_MAX = 50
STEPS_MAX = 50
# A step's review gate (PRD-298 §4.1). Its names and loop bounds are core/playbook_review_gate.py's, which this
# package cannot import (standard library only); a test holds the two equal. send_back_to is an earlier step's
# order, so it has an order's bounds; max_loops is optional (core reads 2 when it is left out).
REVIEW_GATE_KEY = "review_gate"
REVIEW_GATE_SEND_BACK_TO = "send_back_to"
REVIEW_GATE_MAX_LOOPS = "max_loops"
REVIEW_GATE_KEYS = (REVIEW_GATE_SEND_BACK_TO, REVIEW_GATE_MAX_LOOPS)
REVIEW_LOOPS_MIN = 1
REVIEW_LOOPS_MAX = 5
STEP_KEYS = ("step_id", "order", "type", "prompt_template", "output_key", "error_handling", "pass_to",
             "config", "name", "title", "optional", "until", "instructions", REVIEW_GATE_KEY)
DOCUMENT_STEP_TYPE = "generate_document"  # core.py PLAYBOOK_DOCUMENT_STEP: renders a template, runs no agent
STEP_TYPES = ("agent", DOCUMENT_STEP_TYPE)
STEP_ERROR_HANDLING = ("stop", "skip", "retry", "fallback")
STEP_TOKEN_MAX = 100
STEP_TOKEN_PATTERN = r"^[A-Za-z0-9_.-]{1,100}$"
STEP_ORDER_MAX = 10000
PROMPT_TEMPLATE_MAX = 16384
STEP_TEXT_MAX = 255
STEP_UNTIL_MAX = 4096
STEP_CONFIG_KEYS = ("title", "format", "template_name", "data")
STEP_CONFIG_VALUE_MAX = 4096
IO_MAX = 50
IO_NAME_PATTERN = r"^[a-z][a-z0-9_]{0,63}$"
IO_FIELD_KEYS = ("type", "required", "description", "default", "enum")
IO_TYPE_MAX = 32
IO_DESCRIPTION_MAX = 1000
SCALAR_TEXT_MAX = 4096
SCALAR_NUMBER_MAX = 10 ** 15  # either side of zero; under JavaScript's largest safe integer
SCALAR_LIST_MAX = 50
# WorkflowTemplate.validate_execution_config's keys (core.py).
EXECUTION_KEYS = ("mode", "max_retries", "timeout_per_step", "total_timeout", "parallel_limit", "wait_for_me")
EXECUTION_MODES = ("sequential", "parallel")
EXECUTION_NUMBER_MAX = 1_000_000

# A package (core/models/marketplace_packages.py: slug String(120), its MEMBER_TYPES). Its setup
# manifest's four lists hold flat objects of the keys the seeds write (seed_packages.py,
# seed_socials_package.py) and the web reads (frontend/components/marketplace/package-types.ts).
PACKAGE_SLUG_MAX = 120
PACKAGE_SLUG_PATTERN = r"^[a-z0-9][a-z0-9-]{0,119}$"
VERTICAL_TAGS_MAX = 20
MATCHING_KEYS = ("platforms", "url_patterns", "vocabulary")
MATCHING_ITEMS_MAX = 50
MATCHING_TEXT_MAX = 255
MEMBER_TYPES = ("agent", "tool", "skill", "plugin", "playbook", "llm")  # marketplace_packages.MEMBER_TYPES
MEMBERS_MAX = 100
SETUP_OBJECT_KEYS: Mapping[str, Tuple[str, ...]] = MappingProxyType({
    "questions": ("id", "prompt", "setting"),
    "required_connects": ("app_name", "app_type", "needs_oauth", "optional", "group", "note"),
    "guide_steps": ("step", "title", "description"),
    "report_templates": ("name", "title", "description"),
})
SETUP_KEYS = tuple(SETUP_OBJECT_KEYS)
SETUP_REQUIRED_KEYS: Mapping[str, Tuple[str, ...]] = MappingProxyType({"required_connects": ("app_name",)})
SETUP_LIST_MAX = 50

# A plugin (core/models/marketplace_plugins.py) and the report of its scan on Automatos Cloud
# (plugin_security_scanner.py: StaticFinding less pattern and matched_text, which quote a file's
# content; LLMFinding's severity and description only).
LONG_DESCRIPTION_MAX = 20000
AUTHOR_MAX = 255
AUTHOR_PATTERN = r"^[^@]*$"  # a name, never an email (K9)
LICENSE_MAX = 100
CONTENT_KINDS = ("skills", "commands", "agents", "hooks")
CONTENT_COUNT_MAX = 500
RECOMMENDED_MODELS_MAX = 20
TOKEN_ESTIMATE_MAX = 10_000_000
# What the scanner says of every plugin it calls safe (PluginScanService.scan_plugin): any critical
# static finding blocks the plugin before the LLM scan, and the verdict is safe only when the LLM
# scan passed with a risk score under 20. A report saying otherwise is refused.
SCAN_VERDICTS = ("safe",)
STATIC_STATUSES = ("passed", "flagged")
SAFE_LLM_STATUSES = ("passed",)
SAFE_RISK_SCORE_MAX = 19
STATIC_SEVERITIES = ("high", "medium", "low")
SEVERITIES = ("critical", "high", "medium", "low")
FINDINGS_MAX = 50
FINDING_TYPE_MAX = 50
FINDING_TYPE_PATTERN = r"^[a-z][a-z0-9_]{0,49}$"
FINDING_FILE_MAX = 500
# A path inside the plugin, as its zip names it: not absolute, no '..' part, no backslash, no ':'
# (a drive or a URL scheme), no control character.
FINDING_FILE_PATTERN = r"^(?!/)(?!(?:.*/)?\.\.(?:/|$))[^\x00-\x1f\x7f\\:]{1,500}$"
FINDING_LINE_MAX = 10_000_000
FINDING_DESCRIPTION_MAX = 2000
SCAN_SUMMARY_MAX = 4000
SCANNED_AT_MAX = 32
SCANNED_AT_PATTERN = (r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?"
                      r"(?:Z|[+-][0-9]{2}:[0-9]{2})?$")

# A module's manifest (PRD-288 §9.1), on the unchanged envelope: its id is the body's ``id``, never the
# envelope's externalId (D12). The shape holds the structure and every cap; the names the module host
# reads (the id, the module ids it needs, each socket, form, path, page, permission key and scope) keep only
# their caps here, and the host checks their grammar, so its refusal can name the name that broke it
# (services/module_host/manifest.py). The id's cap is the namespace's 20 characters, a dot and the
# slug's 30; a permission key's is that id, ':' and a name of 32.
MODULE_TYPE = "module"
MODULE_SCHEMA = "automatos-module/v1"
MODULE_ID_MAX = 51
MODULE_NEEDS_MAX = 20
MODULE_PARTS_MAX = 50
MODULE_PERMISSIONS_MAX = 20
MODULE_PERMISSION_MAX = MODULE_ID_MAX + 1 + 32
MODULE_SCOPES_MAX = 20
MODULE_SCOPE_MAX = 64
MODULE_SOCKET_MAX = 32
MODULE_FORM_MAX = 16
MODULE_FILES_MAX = 100
MODULE_PATH_MAX = 255
MODULE_SHA256_LENGTH = 64
MODULE_SHA256_PATTERN = r"^[0-9a-f]{64}$"
MODULE_CORE_RANGE_MAX = 40
MODULE_CORE_RANGE_PATTERN = r"^>=(?:0|[1-9][0-9]{0,8})\.(?:0|[1-9][0-9]{0,8})\.(?:0|[1-9][0-9]{0,8})$"
# A service part's chart and images (ENT-010): an OCI reference, such as registry/name:tag or
# name@sha256:digest; no space, no scheme's '//' and no control character.
MODULE_REFERENCE_MAX = 255
MODULE_REFERENCE_PATTERN = r"^(?!.*//)[A-Za-z0-9][A-Za-z0-9._/:@+-]{0,254}$"
MODULE_IMAGES_MAX = 20
# A screens part's pages (PRD-288 §10.4, D28; §11.5, D40): up to 50 (the host refuses none on a built-in screens
# part, and any on a part that is not a screens part), each an id (a letter, then up to 31 more), a path under the
# module's own page (empty, or up to four segments), a label of up to 60 characters, whether the menu shows it and,
# on a data screens part, ``document``: the path of the part's file that is the page's document, capped as a file's
# path is. The host checks the id's and the path's grammar, each once in a manifest, that the label is not empty,
# and which pages name a document (services/module_host/manifest_pages.py).
MODULE_PAGES_MAX = 50
MODULE_PAGE_ID_MAX = 32
MODULE_PAGE_PATH_MAX = 128
MODULE_PAGE_LABEL_MAX = 60

# A skill a package names, by its name: any text but a control character.
SKILL_REF_NAME_PATTERN = r"^[^\x00-\x1f\x7f]{1,255}$"

# The fields whose value is a reference; refs.py says which kinds each takes.
PLAYBOOK_AGENT_REF = "playbook.agents"
PACKAGE_MEMBER_REF = "package.members"


def member_ref_field(member_type: str) -> str:
    """The reference field of a package member of ``member_type`` (refs.FIELD_REFS names its kinds)."""
    return f"{PACKAGE_MEMBER_REF}.{member_type}"


def is_plain_text(value: str) -> bool:
    """Whether ``value`` is text a row can hold: no NUL (Postgres refuses it) and valid UTF-8 (no
    lone surrogate, which a JSON escape can carry and the canonical bytes could not encode)."""
    if "\x00" in value:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def text(max_len: int, *, min_len: int = 0, pattern: Optional[str] = None, nullable: bool = False) -> Spec:
    """A string of ``min_len``..``max_len`` characters, matching ``pattern`` when one is given."""
    compiled = re.compile(pattern) if pattern else None
    return MappingProxyType({"kind": "text", "min": min_len, "max": max_len, "pattern": compiled, "nullable": nullable})


def number(max_value: int, *, min_value: int = 0, integer: bool = False) -> Spec:
    """A number (an integer when ``integer``) from ``min_value`` to ``max_value``."""
    return MappingProxyType({"kind": "number", "min": min_value, "max": max_value, "integer": integer})


def flag() -> Spec:
    """True or false."""
    return MappingProxyType({"kind": "flag"})


def choice(values: Tuple[str, ...]) -> Spec:
    """One of ``values``."""
    return MappingProxyType({"kind": "choice", "values": frozenset(values)})


def listing(items: Spec, max_items: int, *, min_items: int = 0) -> Spec:
    """A list of ``min_items``..``max_items`` entries, each matching ``items``."""
    return MappingProxyType({"kind": "list", "items": items, "min": min_items, "max": max_items})


def obj(fields: Mapping[str, Spec], *, optional: Tuple[str, ...] = ()) -> Spec:
    """An object with only ``fields``' keys; each is required unless named in ``optional``."""
    required = frozenset(key for key in fields if key not in optional)
    return MappingProxyType({"kind": "object", "fields": MappingProxyType(dict(fields)), "required": required})


def tagged(key: str, variants: Mapping[str, Spec]) -> Spec:
    """An object whose ``key`` names which of ``variants`` (object specs) it follows."""
    return MappingProxyType({"kind": "tagged", "key": key, "variants": MappingProxyType(dict(variants))})


def either(*variants: Spec) -> Spec:
    """One of ``variants``, picked by the value's JSON type: a string follows the first text or choice variant, an
    object the first object variant (a described page's Button ``open``: a page's id, or a room or ticket target,
    PRD-290 §5.6). A value of no variant's type has the wrong type."""
    return MappingProxyType({"kind": "either", "variants": tuple(variants)})


def named(key_pattern: str, values: Spec, max_entries: int) -> Spec:
    """An object used as a map: up to ``max_entries`` names matching ``key_pattern``, each value ``values``."""
    return MappingProxyType({"kind": "map", "key": re.compile(key_pattern), "values": values, "max": max_entries})


def ref(field: str) -> Spec:
    """A reference, of a kind ``field`` takes (refs.FIELD_REFS)."""
    return MappingProxyType({"kind": "ref", "field": field})


def instant(max_len: int, pattern: str) -> Spec:
    """A text on ``pattern`` that is also a real ISO 8601 date and time (validate.py parses it)."""
    return MappingProxyType({"kind": "instant", "text": text(max_len, pattern=pattern)})


def local_id() -> Spec:
    """A local id of the Playbook's ``agents``, or null; validate.py checks it names one."""
    return MappingProxyType({"kind": "local_id"})


def scalars(*, lists: bool) -> Spec:
    """A string (up to SCALAR_TEXT_MAX), a number (up to SCALAR_NUMBER_MAX either side of zero), true,
    false or null; with ``lists``, also a list of them."""
    return MappingProxyType({"kind": "scalars", "lists": lists, "max_items": SCALAR_LIST_MAX})


def _envelope(type_name: str, body: Spec) -> Spec:
    """Every bundle's fields, and the type's own object under the type's name."""
    return obj({
        "bundle": number(BUNDLE_SCHEMA, min_value=BUNDLE_SCHEMA, integer=True),
        "type": choice((type_name,)),
        "externalId": text(EXTERNAL_ID_LENGTH, pattern=EXTERNAL_ID_PATTERN),
        "version": text(VERSION_MAX, pattern=VERSION_PATTERN),
        "name": text(NAME_MAX, min_len=1),
        "description": text(DESCRIPTION_MAX),
        "category": text(CATEGORY_MAX),
        "icon": text(ICON_MAX, pattern=ICON_PATTERN),
        "tags": listing(text(TAG_MAX, min_len=1), TAGS_MAX),
        "publisher": obj({"name": text(PUBLISHER_NAME_MAX, min_len=1)}),
        type_name: body,
    })


APP = text(APP_MAX, pattern=APP_PATTERN)
PLUGIN_SLUG = text(PLUGIN_SLUG_MAX, pattern=PLUGIN_SLUG_PATTERN)
STEP_TOKEN = text(STEP_TOKEN_MAX, pattern=STEP_TOKEN_PATTERN)

AGENT_SPEC = obj({
    "agentType": text(AGENT_TYPE_MAX, min_len=1),
    "prompt": obj({"custom": flag(), "text": text(PROMPT_TEXT_MAX)}),
    "persona": text(PERSONA_SLUG_MAX, pattern=PERSONA_SLUG_PATTERN, nullable=True),
    "model": obj({
        "modelId": text(MODEL_ID_MAX, pattern=MODEL_ID_PATTERN, nullable=True),
        "provider": text(PROVIDER_MAX, pattern=PROVIDER_PATTERN, nullable=True),
    }),
    "skills": listing(obj({
        "name": text(SKILL_NAME_MAX, min_len=1),
        "package": text(PLUGIN_SLUG_MAX, pattern=PLUGIN_SLUG_PATTERN, nullable=True),
    }), SKILLS_MAX),
    "apps": listing(APP, APPS_MAX),
    "plugins": listing(PLUGIN_SLUG, PLUGINS_MAX),
})

REVIEW_GATE_SPEC = obj({
    REVIEW_GATE_SEND_BACK_TO: number(STEP_ORDER_MAX, integer=True),
    REVIEW_GATE_MAX_LOOPS: number(REVIEW_LOOPS_MAX, min_value=REVIEW_LOOPS_MIN, integer=True),
}, optional=(REVIEW_GATE_MAX_LOOPS,))

STEP_SPEC = obj({
    "step_id": STEP_TOKEN,
    "order": number(STEP_ORDER_MAX, integer=True),
    "agent": local_id(),
    "type": choice(STEP_TYPES),
    "prompt_template": text(PROMPT_TEMPLATE_MAX),
    "output_key": STEP_TOKEN,
    "error_handling": choice(STEP_ERROR_HANDLING),
    "pass_to": text(STEP_TOKEN_MAX, pattern=STEP_TOKEN_PATTERN, nullable=True),
    "config": obj({key: text(STEP_CONFIG_VALUE_MAX) for key in STEP_CONFIG_KEYS}, optional=STEP_CONFIG_KEYS),
    "name": text(STEP_TEXT_MAX),
    "title": text(STEP_TEXT_MAX),
    "optional": flag(),
    "until": text(STEP_UNTIL_MAX),
    "instructions": text(PROMPT_TEMPLATE_MAX),
    REVIEW_GATE_KEY: REVIEW_GATE_SPEC,
}, optional=tuple(key for key in STEP_KEYS if key not in ("step_id", "order")))

IO_FIELD_SPEC = obj({
    "type": text(IO_TYPE_MAX, min_len=1),
    "required": flag(),
    "description": text(IO_DESCRIPTION_MAX),
    "default": scalars(lists=True),
    "enum": listing(scalars(lists=False), SCALAR_LIST_MAX),
}, optional=IO_FIELD_KEYS)

EXECUTION_SPEC = obj({
    "mode": choice(EXECUTION_MODES),
    **{key: number(EXECUTION_NUMBER_MAX) for key in EXECUTION_KEYS if key not in ("mode", "wait_for_me")},
    "wait_for_me": flag(),
}, optional=EXECUTION_KEYS)

PLAYBOOK_SPEC = obj({
    "agents": named(LOCAL_ID_PATTERN, ref(PLAYBOOK_AGENT_REF), AGENTS_MAX),
    "steps": listing(STEP_SPEC, STEPS_MAX),
    "inputs": named(IO_NAME_PATTERN, IO_FIELD_SPEC, IO_MAX),
    "outputs": named(IO_NAME_PATTERN, IO_FIELD_SPEC, IO_MAX),
    "execution": EXECUTION_SPEC,
    "apps": listing(APP, APPS_MAX),
})


def _member(member_type: str) -> Spec:
    """A package member of ``member_type``: its reference is of a kind that type takes (refs.py)."""
    return obj({
        "type": choice((member_type,)),
        "ref": ref(member_ref_field(member_type)),
        "name": text(NAME_MAX, min_len=1),
        "description": text(DESCRIPTION_MAX),
    })




def _setup_object(list_name: str) -> Spec:
    """An object of a setup list: only its list's keys, each a scalar or a list of scalars."""
    keys = SETUP_OBJECT_KEYS[list_name]
    required = SETUP_REQUIRED_KEYS.get(list_name, ())
    return obj({key: scalars(lists=True) for key in keys}, optional=tuple(key for key in keys if key not in required))


PACKAGE_SPEC = obj({
    "slug": text(PACKAGE_SLUG_MAX, pattern=PACKAGE_SLUG_PATTERN),
    "verticalTags": listing(text(TAG_MAX, min_len=1), VERTICAL_TAGS_MAX),
    "matching": obj({key: listing(text(MATCHING_TEXT_MAX, min_len=1), MATCHING_ITEMS_MAX) for key in MATCHING_KEYS}),
    "members": listing(tagged("type", {kind: _member(kind) for kind in MEMBER_TYPES}), MEMBERS_MAX, min_items=1),
    "setup": obj({key: listing(_setup_object(key), SETUP_LIST_MAX) for key in SETUP_KEYS}),
})

STATIC_FINDING_SPEC = obj({
    "type": text(FINDING_TYPE_MAX, pattern=FINDING_TYPE_PATTERN),
    "severity": choice(STATIC_SEVERITIES),
    "file": text(FINDING_FILE_MAX, pattern=FINDING_FILE_PATTERN),
    "line": number(FINDING_LINE_MAX, integer=True),
    "description": text(FINDING_DESCRIPTION_MAX),
})

SCAN_SPEC = obj({
    "verdict": choice(SCAN_VERDICTS),
    "staticStatus": choice(STATIC_STATUSES),
    "staticFindings": listing(STATIC_FINDING_SPEC, FINDINGS_MAX),
    "llmStatus": choice(SAFE_LLM_STATUSES),
    "riskScore": number(SAFE_RISK_SCORE_MAX, integer=True),
    "summary": text(SCAN_SUMMARY_MAX),
    "findings": listing(obj({"severity": choice(SEVERITIES), "description": text(FINDING_DESCRIPTION_MAX)}),
                        FINDINGS_MAX),
    "scannedAt": instant(SCANNED_AT_MAX, SCANNED_AT_PATTERN),
})

PLUGIN_SPEC = obj({
    "slug": PLUGIN_SLUG,
    "longDescription": text(LONG_DESCRIPTION_MAX),
    "author": text(AUTHOR_MAX, pattern=AUTHOR_PATTERN),
    "license": text(LICENSE_MAX),
    "contents": obj({kind: number(CONTENT_COUNT_MAX, integer=True) for kind in CONTENT_KINDS}),
    "recommendedModels": listing(text(MODEL_ID_MAX, pattern=MODEL_ID_PATTERN), RECOMMENDED_MODELS_MAX),
    "tokenEstimate": number(TOKEN_ESTIMATE_MAX, integer=True),
    "scan": SCAN_SPEC,
})

MODULE_ID_TEXT = text(MODULE_ID_MAX, min_len=1)

MODULE_PAGE_SPEC = obj({
    "id": text(MODULE_PAGE_ID_MAX),
    "path": text(MODULE_PAGE_PATH_MAX),
    "label": text(MODULE_PAGE_LABEL_MAX),
    "menu": flag(),
    "document": text(MODULE_PATH_MAX, min_len=1),
}, optional=("document",))

MODULE_PART_SPEC = obj({
    "socket": text(MODULE_SOCKET_MAX, min_len=1),
    "form": text(MODULE_FORM_MAX, min_len=1),
    "files": listing(obj({
        "path": text(MODULE_PATH_MAX, min_len=1),
        "sha256": text(MODULE_SHA256_LENGTH, pattern=MODULE_SHA256_PATTERN),
    }), MODULE_FILES_MAX),
    "chart": text(MODULE_REFERENCE_MAX, pattern=MODULE_REFERENCE_PATTERN),
    "images": listing(text(MODULE_REFERENCE_MAX, pattern=MODULE_REFERENCE_PATTERN), MODULE_IMAGES_MAX, min_items=1),
    "needs": listing(MODULE_ID_TEXT, MODULE_NEEDS_MAX),
    "pages": listing(MODULE_PAGE_SPEC, MODULE_PAGES_MAX),
}, optional=("files", "chart", "images", "needs", "pages"))

MODULE_SPEC = obj({
    "schema": choice((MODULE_SCHEMA,)),
    "id": MODULE_ID_TEXT,
    "needs": obj({
        "core": text(MODULE_CORE_RANGE_MAX, pattern=MODULE_CORE_RANGE_PATTERN),
        "modules": listing(MODULE_ID_TEXT, MODULE_NEEDS_MAX),
        "optional": listing(MODULE_ID_TEXT, MODULE_NEEDS_MAX),
    }),
    "parts": listing(MODULE_PART_SPEC, MODULE_PARTS_MAX, min_items=1),
    "permissions": listing(text(MODULE_PERMISSION_MAX, min_len=1), MODULE_PERMISSIONS_MAX),
    "scopes": listing(text(MODULE_SCOPE_MAX, min_len=1), MODULE_SCOPES_MAX),
})

# One spec per bundle type; the types a reader knows are the ones with a spec.
TYPE_SPECS: Mapping[str, Spec] = MappingProxyType({
    "agent": _envelope("agent", AGENT_SPEC),
    "playbook": _envelope("playbook", PLAYBOOK_SPEC),
    "package": _envelope("package", PACKAGE_SPEC),
    "plugin": _envelope("plugin", PLUGIN_SPEC),
    MODULE_TYPE: _envelope(MODULE_TYPE, MODULE_SPEC),
})
BUNDLE_TYPES: Tuple[str, ...] = tuple(TYPE_SPECS)
# The types Automatos Cloud's catalogue carries as item entries, which the items feed reads and the Sync
# fetches and imports (items_feed.py). A module is not one of them: a catalogue entry of type 'module' is
# skipped as an unknown type is (PRD-288 §9.1).
FEED_TYPES: Tuple[str, ...] = ("agent", "playbook", "package", "plugin")
