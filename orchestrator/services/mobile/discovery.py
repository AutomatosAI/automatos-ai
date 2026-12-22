"""PRD-266 §4.1 (US-001) — the discovery document: what this server is, before any sign-in.

``GET /.well-known/automatos.json`` (``api/well_known.py``) answers ``build_discovery``, so one
app binary can talk to hosted Studio and to a self-hosted install alike:

* ``schema`` is ``automatos-discovery/v1``. ``auth.modes`` may hold ``"oidc"`` (enterprise only)
  and the schema stays v1: the app picks the first mode it supports and treats a mode it does
  not know as "not supported by this app version".
* ``edition`` is the edition's name (``editions.current_name``). saas signs in with Clerk: ``auth.modes ["clerk"]`` and
  ``clerk {publishable_key, frontend_api}``, the frontend API decoded from the publishable key
  (``clerk_frontend_api``; no setting of its own). local signs in with a paired device:
  ``auth.modes ["device"]``, ``clerk`` null, and ``pairing.enabled`` only while the install
  takes paired devices (``LOCAL_REMOTE_ACCESS=paired``, ``services.mobile.remote_access``).
  enterprise (PRD-277 US-602) lists ``["oidc", "device"]``, or ``["oidc"]`` while
  ``ENTERPRISE_DEVICE_PAIRING`` is off, with ``pairing.enabled`` to match, ``clerk`` null and
  ``oidc {start_url, exchange_url, app_link, code_challenge_method}``: Automatos's own start and
  code-exchange addresses, the app link key a phone names and ``S256`` (US-603), and nothing about
  the identity provider. Between the two, the install's own page asks the person to confirm the
  sign-in; the code reaches the app link only after their Continue.
  The ``local`` and ``saas`` documents carry no ``oidc`` key. Any other way of signing in raises
  ``DiscoveryUnavailable``: never a Clerk block it would not honour.
* ``api_url`` and ``web_url`` are ``services.mobile.urls``'s, the helpers the pair link uses
  (K15): a local install never advertises the hosted API. In enterprise both, and so
  ``oidc.start_url`` and ``oidc.exchange_url``, are the install's configured public address (``FRONTEND_URL``), whatever
  the request's host or scheme.
* ``push.expo`` says whether this server sends notifications through Expo's push service
  (``services.push.consent.expo_push_allowed``, W2 K13): always on SaaS; on a local install
  only once the operator agreed. It is read from the DB settings table on every call.
* ``capabilities`` lists only what this build implements, each name mapped in
  ``CAPABILITY_ROUTES`` to the live route that implements it (a test checks every entry
  against the app's routes). The app gates every feature on these names, never on a version.
  A capability that also needs this server set up for it is listed only while it is, read
  from config on every call (``CONFIGURED_CAPABILITIES``): ``tts`` only with ``VOICE_TTS_URL``,
  so a phone never asks a server with no voice for one; ``suggestion_push`` only while
  ``SUGGESTION_PUSH_ENABLED`` is on (PRD-268 K9, K20: it ships off); ``calibration`` only while
  ``CALIBRATION_ENABLED`` is on (PRD-268 K15, K21: it ships off); ``turn_timing`` only while
  ``CHAT_TURN_TIMING_ENABLED`` is on, so turning it off also stops phones sending ``turnRef``;
  ``spoken_unit_ends`` only while ``SPOKEN_MODE_UNIT_ENDS`` is on, and ``tts_first_clause`` only
  with ``VOICE_TTS_URL`` and while ``VOICE_TTS_FIRST_CLAUSE`` is on (both ship off); ``rooms``
  only while ``ROOMS_ENABLED`` is on (PRD-289 Wave 4, US-401: every room route answers 404 while it is
  off). A capability whose feature spans several routes names them all in ``CAPABILITY_ROUTE_SETS``
  (a test checks each against the app's routes); ``CAPABILITY_ROUTES`` holds the first.

Names and capabilities only, never a secret: the publishable key is the one key in the body,
and it is public by design (the web app ships it in its bundle). A misconfigured address or
publishable key raises ``DiscoveryUnavailable`` naming the setting, never its value.
"""
from __future__ import annotations

import base64
import binascii
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from config import config
from core import editions
from core.auth.phone_sign_in import CHALLENGE_METHOD
from core.monitoring import turn_clock
from modules.voice.speech import is_configured as voice_tts_configured
from services.calibration.switch import calibration_enabled
from services.mobile.remote_access import MODE_PAIRED
from services.mobile.urls import MobileUrlError, api_url, web_url
from services.push.consent import expo_push_allowed
from services.push.suggestion_rules import suggestion_push_enabled

DISCOVERY_SCHEMA = "automatos-discovery/v1"
SERVER_NAME = "Automatos"
AUTH_MODE_CLERK = "clerk"
AUTH_MODE_DEVICE = "device"
AUTH_MODE_OIDC = "oidc"
# PRD-277 §5.7: where a phone starts signing in, on this API (api/auth_oidc.py's /start).
OIDC_START_PATH = "/api/v1/auth/oidc/start"
# US-603: where the phone exchanges its one-time code (api/mobile_devices.py's /sign-in/exchange).
OIDC_EXCHANGE_PATH = "/api/v1/mobile/sign-in/exchange"
# The one app link Automatos Go names at the start (core.auth.phone_sign_in.APP_LINKS).
GO_APP_LINK = "go"
# A sign-in kind this build has no discovery block for.
SIGN_IN_NOT_BUILT = "this build cannot tell phones how to sign in to this edition"
# A Clerk publishable key is one of these prefixes, then base64 of "<frontend API host>$".
CLERK_KEY_PREFIXES = ("pk_test_", "pk_live_")
CLERK_KEY_TERMINATOR = "$"
BASE64_BLOCK = 4
PUBLISHABLE_KEY_SETTING = "NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY"


def spoken_unit_ends_enabled() -> bool:
    """Whether phones may end a sentence at the end of a spoken turn's text so far."""
    return config.SPOKEN_MODE_UNIT_ENDS


def rooms_enabled() -> bool:
    """Whether this install has rooms switched on (PRD-289): the room routes answer 404 while it is off."""
    return bool(config.ROOMS_ENABLED)


def first_clause_enabled() -> bool:
    """Whether phones may ask the server voice for a long first sentence's first clause alone."""
    return voice_tts_configured() and config.VOICE_TTS_FIRST_CLAUSE


# Capability name -> (method, path) of the live route that implements it. Only what this build
# implements. spoken_mode: ``spokenMode`` on the chat request (US-007a). voice_live: the Auto
# Live mint with Retell's transport fields (US-008a; Business-only on SaaS, D34). push: the
# phone registers its Expo token for push (W2 US-009). digest: Auto's Read is posted daily at
# the phone's digest time (W2 US-013); its switch is the daily_digest push preference row.
# digest_now: "Send me today's brief now", that digest posted on request for testing it
# (services/mobile/digest_now.py); the app shows the button only when this is listed.
# mobile_theme: the member's installed theme as data for the phone (PRD-261 M-04: colours,
# fonts and mascot files, never code), which the app offers under Studio only when this is listed.
# tts: Auto's server voice, a sentence of a reply as MP3 (services/voice-tts); the phone speaks
# with the device's voice without it. brief: the day's brief waiting on open (PRD-268 US-C10b),
# claimed once per person per local date with the scheduled digest; every device and tab calls it.
# suggestions: Auto's suggestions with Start and Hide (PRD-268 W1), refetched on the live lane's
# suggestion_changed (US-C08b). readiness: what Auto depends on, with Check again (US-C18).
# suggestion_push: a today suggestion pushed to a phone that registered the category with
# push_categories (US-C09b); the app registers it only when this is listed. approval_view: the
# ApprovalView@1 by the id a view carries, an approval grant's number or a Mission plan's id
# (PRD-268 US-C24); the app opens its approval sheet from a card or a push only when this is listed.
# calibration: Auto says back what it thinks it knows from the titles of the person's recent work,
# after their consent, once per workspace (PRD-268 US-C22b); listed only while it is switched on.
# turn_timing: this server times its chat turns (core/monitoring/turn_clock.py), so a phone may
# send ``turnRef`` on a voice turn's chat request and on that reply's speech requests; listed
# only while CHAT_TURN_TIMING_ENABLED is true.
# spoken_unit_ends: every text frame of a spoken turn is a whole speech unit, so a sentence that
# ends the text so far has ended; listed only while SPOKEN_MODE_UNIT_ENDS is true.
# tts_first_clause: the phone may ask for the first clause of a long first sentence as its own
# speech request; listed only with VOICE_TTS_URL and while VOICE_TTS_FIRST_CLAUSE is true.
# menu: core serves the menu (PRD-288 US-105, §9.4): core's entries, then a section for each module
# the caller may see. modules: the modules this install knows, with their states for the caller's
# workspace (US-101). Both are listed in every edition; which modules an install has is told only
# to a signed-in member, through those routes, never here (D22).
# module_records: a module's records, read and written by the caller's keys (PRD-288 §11.3).
# module_pages: a module's described page, its document as this caller sees it (§11.6, §11.8).
# Both are listed in every edition, as menu and modules are.
# rooms: team chat with people and agents (PRD-289 Wave 4, US-401): the person's rooms, a room with its
# members, its messages, posting, the members, leaving and muting (CAPABILITY_ROUTE_SETS["rooms"]). Listed
# only while ROOMS_ENABLED is on. The app registers the room_mention push category only when this is listed.
# studio_look: the Studio look the person sees, workspace's and their own resolved, as data (PRD-301 §4.9:
# tokens per tone, fonts by id, shape, density and motion); the app paints it over its Studio style under
# Studio, and keeps plain Studio when this isn't listed. Listed in every edition.
CAPABILITY_ROUTES: Mapping[str, Tuple[str, str]] = MappingProxyType({
    "approval_view": ("GET", "/api/v1/approval-grants/{grant_id}/view"),
    "brief": ("POST", "/api/proactive/brief/open"),
    "calibration": ("POST", "/api/auto/calibration"),
    "digest": ("GET", "/api/notification-preferences"),
    "digest_now": ("POST", "/api/v1/mobile/digest/now"),
    "menu": ("GET", "/api/menu"),
    "mobile_theme": ("GET", "/api/themes/mobile/{install_id}"),
    "module_pages": ("GET", "/api/modules/{module_id}/pages/{page_id}"),
    "module_records": ("GET", "/api/modules/{module_id}/records"),
    "modules": ("GET", "/api/modules"),
    "push": ("POST", "/api/v1/mobile/devices"),
    "readiness": ("GET", "/api/readiness"),
    # PRD-266 §4.8 US-016a: "Report this" on an AI reply; the app offers it only when this is listed.
    "report_content": ("POST", "/api/v1/reports"),
    "rooms": ("GET", "/api/rooms"),
    "spoken_mode": ("POST", "/api/chat"),
    "spoken_unit_ends": ("POST", "/api/chat"),
    "studio_look": ("GET", "/api/themes/studio-look/resolved"),
    "suggestion_push": ("POST", "/api/v1/mobile/devices"),
    "suggestions": ("GET", "/api/proactive/suggestions"),
    "tts": ("POST", "/api/voice/speech"),
    "tts_first_clause": ("POST", "/api/voice/speech"),
    "turn_timing": ("POST", "/api/chat"),
    "voice_live": ("POST", "/api/voice/web-call"),
})
# The capabilities this build implements that need the server set up for them, each with the
# check that says it is. The others are listed whenever this build runs.
CONFIGURED_CAPABILITIES: Mapping[str, Callable[[], bool]] = MappingProxyType({
    "calibration": calibration_enabled,
    "rooms": rooms_enabled,
    "spoken_unit_ends": spoken_unit_ends_enabled,
    "suggestion_push": suggestion_push_enabled,
    "tts": voice_tts_configured,
    "tts_first_clause": first_clause_enabled,
    "turn_timing": turn_clock.enabled,
})


# The room routes the app calls (api/rooms.py, api/rooms_members.py), in the (method, path) shape of
# CAPABILITY_ROUTES: the list, a room (its members are in it), its messages, posting, adding and removing
# a member, leaving, and muting and unmuting.
ROOM_ROUTES: Tuple[Tuple[str, str], ...] = (
    ("GET", "/api/rooms"),
    ("GET", "/api/rooms/{room_id}"),
    ("GET", "/api/rooms/{room_id}/messages"),
    ("POST", "/api/rooms/{room_id}/messages"),
    ("POST", "/api/rooms/{room_id}/members"),
    ("DELETE", "/api/rooms/{room_id}/members"),
    ("POST", "/api/rooms/{room_id}/leave"),
    ("POST", "/api/rooms/{room_id}/mute"),
    ("DELETE", "/api/rooms/{room_id}/mute"),
)
# A capability whose feature spans several routes -> every route it names, its CAPABILITY_ROUTES entry first.
CAPABILITY_ROUTE_SETS: Mapping[str, Tuple[Tuple[str, str], ...]] = MappingProxyType({"rooms": ROOM_ROUTES})


class DiscoveryUnavailable(RuntimeError):
    """This server cannot describe itself: a setting the document needs is misconfigured."""


def clerk_frontend_api(publishable_key: Optional[str]) -> Optional[str]:
    """The Clerk frontend API host a publishable key encodes, or None for anything else.

    ``pk_test_`` / ``pk_live_`` followed by base64 of ``"<host>$"`` (Clerk's format); a key
    without the prefix, with bad base64, without the trailing ``$`` or naming no host is None.
    """
    key = (publishable_key or "").strip()
    prefix = next((p for p in CLERK_KEY_PREFIXES if key.startswith(p)), None)
    if prefix is None:
        return None
    encoded = key[len(prefix):]
    padded = encoded + "=" * (-len(encoded) % BASE64_BLOCK)
    try:
        decoded = base64.b64decode(padded, validate=True).decode("ascii")
    except (binascii.Error, UnicodeDecodeError):
        return None
    host = decoded[:-len(CLERK_KEY_TERMINATOR)] if decoded.endswith(CLERK_KEY_TERMINATOR) else ""
    return host or None


def _clerk_block() -> Dict[str, str]:
    """``{publishable_key, frontend_api}`` for saas; refused when the key is not Clerk's."""
    key = (config.CLERK_PUBLISHABLE_KEY or "").strip()
    frontend_api = clerk_frontend_api(key)
    if frontend_api is None:
        raise DiscoveryUnavailable(f"{PUBLISHABLE_KEY_SETTING} is not a Clerk publishable key")
    return {"publishable_key": key, "frontend_api": frontend_api}


def _oidc_auth_and_pairing(api_address: str) -> Tuple[Dict[str, Any], Dict[str, bool]]:
    """Enterprise (PRD-277 US-602, §5.7): sign-in first, then pairing while ``device_pairing`` is on.

    ``oidc`` holds only Automatos's own addresses on this API (D-8: the phone talks to Automatos,
    never to the identity provider), so nothing about the provider is published: where a phone
    starts and exchanges its code, the app link it names, and the one PKCE method (US-603).
    """
    pairs = editions.current().device_pairing
    modes = [AUTH_MODE_OIDC, AUTH_MODE_DEVICE] if pairs else [AUTH_MODE_OIDC]
    api = api_address.rstrip("/")
    oidc = {"start_url": api + OIDC_START_PATH, "exchange_url": api + OIDC_EXCHANGE_PATH,
            "app_link": GO_APP_LINK, "code_challenge_method": CHALLENGE_METHOD}
    return {"modes": modes, "clerk": None, "oidc": oidc}, {"enabled": pairs}


def _auth_and_pairing(api_address: str) -> Tuple[Dict[str, Any], Dict[str, bool]]:
    """The ``auth`` and ``pairing`` blocks for this edition's ``sign_in`` and remote-access mode."""
    sign_in = editions.current().sign_in
    if sign_in == editions.SIGN_IN_NONE:
        auth = {"modes": [AUTH_MODE_DEVICE], "clerk": None}
        return auth, {"enabled": config.LOCAL_REMOTE_ACCESS == MODE_PAIRED}
    if sign_in == editions.SIGN_IN_CLERK:
        return {"modes": [AUTH_MODE_CLERK], "clerk": _clerk_block()}, {"enabled": False}
    if sign_in == editions.SIGN_IN_OIDC:
        return _oidc_auth_and_pairing(api_address)
    raise DiscoveryUnavailable(SIGN_IN_NOT_BUILT)


def offered_capabilities() -> List[str]:
    """``CAPABILITY_ROUTES``'s names, less any whose setup this server lacks, sorted."""
    return sorted(name for name in CAPABILITY_ROUTES if CONFIGURED_CAPABILITIES.get(name, lambda: True)())


def build_discovery(request_base_url: str) -> Dict[str, Any]:
    """The §4.1 discovery document for this server, read fresh from config on every call.

    ``request_base_url`` is the base URL the caller reached the API on; a local install that
    has not named its own ``PUBLIC_API_HOST`` answers with it (K15). Raises
    ``DiscoveryUnavailable`` when an address or the publishable key is misconfigured.
    """
    try:
        addresses = {"api_url": api_url(request_base_url), "web_url": web_url()}
    except MobileUrlError as misconfigured:
        raise DiscoveryUnavailable(str(misconfigured)) from misconfigured
    auth, pairing = _auth_and_pairing(addresses["api_url"])
    return {
        "schema": DISCOVERY_SCHEMA,
        "name": SERVER_NAME,
        "edition": editions.current_name(),
        **addresses,
        "auth": auth,
        "pairing": pairing,
        "push": {"expo": expo_push_allowed()},
        "capabilities": offered_capabilities(),
    }


__all__ = [
    "CAPABILITY_ROUTES",
    "CAPABILITY_ROUTE_SETS",
    "CONFIGURED_CAPABILITIES",
    "ROOM_ROUTES",
    "DISCOVERY_SCHEMA",
    "DiscoveryUnavailable",
    "build_discovery",
    "clerk_frontend_api",
    "offered_capabilities",
]
