"""PRD-251 S1.5 (D11): a post's script spoken by the workspace's Composio voice toolkit.

Kokoro, inside media-render, is the default and needs nothing here: the render
bundle carries the script's text and the renderer speaks it. A post may instead
choose a voice toolkit the workspace has connected in Composio: Fish Audio
(``fish_audio``) or ElevenLabs (``elevenlabs``). Its render then speaks the same
script through that toolkit (:func:`speak`):

* one call per script line, with the toolkit's ``tts`` action as the media
  capability registry offers it (connected, allowlisted, in the cached schemas,
  not denied: ``modules/socials/capabilities.py``), made through
  ``ComposioToolExecutor.execute``, which checks the Wave 0 deny list again;
* each line's audio is copied into our storage the moment it returns
  (``social-media/{workspace}/{post}/voice-<line>.<ext>``, D9): a toolkit's
  file link expires, and Automatos holds no provider key (D15);
* the render bundle's lines then name those files instead of their text
  (``core.media_render_bundle.with_voice_files``), and media-render fetches them
  from our storage like any media. The same script, the same line ids and start
  times: the scene renders with no other change, and media-render fits each
  line into its script window (services/media-render/media_render/fit.py);
* money (D13): before the first line is spoken the script is priced, its units
  (Fish Audio's UTF-8 bytes, ElevenLabs's characters) at the toolkit's
  configured price per unit (``SOCIALS_VOICE_*_USD_PER_*``), and the price must
  fit the post's cap and the workspace's monthly media cap
  (``modules/socials/media_caps.py``). The check runs inside the workspace's
  spend window, which the render's footage takes before it
  (``toolkit.spend_window``), so footage and voice are checked against one
  running total and two renders never spend the same headroom. Over either cap
  nothing is spoken (:class:`VoiceRefused`). The priced amount is booked on the
  media lane against the post before the first line is spoken
  (``media_ledger.commit``, P251W1-RVW-5), off the event loop, so the row is
  written at once and never dropped, and a process that stops mid-script (a
  redeploy, a crash) leaves it booked. When the script ends, whatever happened,
  the booking is settled in place to what speaking cost, before the window
  closes (``media_ledger.settle``). Fish Audio bills credit: its balance is read
  before the first line and after the last (the ``balance`` action) and the
  difference is the cost, inside one credit window per workspace and toolkit
  across every worker process (a Postgres advisory lock,
  ``toolkit.credit_window``), so two renders' readings never overlap; a balance
  that cannot be read after speaking settles at the configured price of the
  lines it was asked. ElevenLabs bills the customer's own plan and has no
  balance action on the allowlist: its characters settle at the configured
  price, so the caps see them.

The voice picker reads :func:`voice_sources` (Kokoro always; each voice toolkit
the workspace can speak with; each allowlisted one it has not connected, to
connect) and :func:`list_voices` (a toolkit's voices, through its ``voices``
action). No recordings, no Automatos-held voice keys (D11): the Composio
connection is the key.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import tempfile
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from config import config
from core import generation_guard
from core.composio.tool_executor import ComposioToolExecutor
from modules.socials import media_ledger, service
from modules.socials.capabilities import BALANCE, TTS, VOICES, MediaCapabilities, OfferedAction
from modules.socials.kokoro_voices import kokoro_listing
from modules.socials.media_caps import MediaCapExceeded, check_spend
from modules.socials.media_ledger import Settlement
from modules.socials.media_store import MediaNameError, MediaStore, media_key
from modules.socials.recipes.files import FileOutputError, fetch, returned_file
from modules.socials.recipes.toolkit import (
    ToolkitSchemaChanged,
    balance_of,
    call,
    credit_window,
    error_of,
    params_for,
    spend_window,
)

logger = logging.getLogger(__name__)

KOKORO_LABEL = "Kokoro (built in)"
# Where the generation guard says a refusal came from (ART5-1): logged, never the script.
GUARD_PATH = "socials.voice"
AVAILABLE, CONNECT, UNAVAILABLE = "available", "connect", "unavailable"
# The keys a voice listing's items carry, in the order they are trusted.
VOICE_ID_KEYS = ("voice_id", "_id", "id", "model_id")
VOICE_NAME_KEYS = ("name", "title")
VOICE_DESCRIPTION_CHARS = 200
# Audio by its first bytes → (extension, content type). ADTS is read before MPEG
# audio, which shares its sync bits.
AUDIO_TYPES = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "ogg": "audio/ogg",
    "flac": "audio/flac",
    "m4a": "audio/mp4",
    "aac": "audio/aac",
}


class VoiceError(Exception):
    """A voice toolkit could not speak the script, or its lines could not be kept."""


class VoiceUnavailable(service.InvalidPost):
    """The post's voice is not one this workspace can speak with now (422)."""


class VoiceToolError(VoiceError):
    """The toolkit answered with an error, or with no audio (502 when listing voices)."""


class VoiceRefused(VoiceError):
    """Speaking the script would take the post or the workspace over its media cap: nothing was spoken."""


class ScriptRefused(VoiceRefused):
    """The generation guard refused the script (PRD-264 ART5-1): nothing was spoken, by a toolkit or by Kokoro."""


def _utf8_bytes(text: str) -> int:
    return len(text.encode("utf-8"))


def _fish_audio_usd_per_byte() -> float:
    return float(config.SOCIALS_VOICE_FISH_AUDIO_USD_PER_BYTE)


def _elevenlabs_usd_per_character() -> float:
    return float(config.SOCIALS_VOICE_ELEVENLABS_USD_PER_CHARACTER)


@dataclass(frozen=True)
class VoiceRecipe:
    """How one voice toolkit speaks a line and lists its voices (D12: one small recipe per toolkit)."""

    toolkit: str
    label: str
    # The speech action's parameters: the line's text, and the voice (a list for Fish Audio).
    text_param: str
    voice_param: str
    voice_as_list: bool
    # What the toolkit bills a line by, booked as units on the media lane, and
    # the dollars one unit costs (D13, read from config when a script is priced).
    units: Callable[[str], int]
    usd_per_unit: Callable[[], float]
    speak_extra: Mapping[str, Any] = field(default_factory=dict)
    # The voices action's parameters: a title filter and a page size, where the toolkit takes them.
    list_query_param: Optional[str] = None
    list_limit_param: Optional[str] = None
    list_extra: Mapping[str, Any] = field(default_factory=dict)
    # A credit-billed toolkit books its balance difference (D13): the keys its
    # balance action carries the money under, in the order they are trusted.
    credit_billed: bool = False
    balance_keys: Tuple[str, ...] = ()


# Parameter names as docs.composio.dev lists them (FISH_AUDIO_SYNTHESIZE_SPEECH,
# FISH_AUDIO_LIST_VOICE_MODELS checked 2026-09-26; ELEVENLABS_TEXT_TO_SPEECH 2026-09-26).
# The action slugs are the registry's (the allowlist is data); a parameter the
# cached schema does not list is left out.
RECIPES: Mapping[str, VoiceRecipe] = {
    "elevenlabs": VoiceRecipe(
        toolkit="elevenlabs",
        label="ElevenLabs",
        text_param="text",
        voice_param="voice_id",
        voice_as_list=False,
        units=len,
        usd_per_unit=_elevenlabs_usd_per_character,
    ),
    "fish_audio": VoiceRecipe(
        toolkit="fish_audio",
        label="Fish Audio",
        text_param="text",
        voice_param="voice_model_ids",
        voice_as_list=True,
        units=_utf8_bytes,
        usd_per_unit=_fish_audio_usd_per_byte,
        speak_extra={"format": "mp3"},
        list_query_param="title",
        list_limit_param="page_size",
        list_extra={"sort_by": "score"},
        credit_billed=True,
        # Fish Audio's API credit (dollars) is "credit"; its package allowance
        # ("balance", "total") is free quota, not money, and is never booked.
        balance_keys=("credit", "api_credit"),
    ),
}


@dataclass(frozen=True)
class VoicePlan:
    """What a render needs to speak its script through a voice toolkit, resolved as it starts."""

    toolkit: str
    label: str
    voice_id: str
    speak_action: OfferedAction
    balance_action: Optional[OfferedAction] = None
    name: str = ""  # the voice's name as the toolkit lists it: the generation guard reads it (ART5-1)


@dataclass(frozen=True)
class SpokenLine:
    """One line's audio, copied into our storage."""

    line_id: str
    key: str
    extension: str
    content_type: str
    bytes: int
    sha256: str


# ── what a workspace can speak with ─────────────────────────────────────────
def _why_unavailable(recipe: VoiceRecipe, caps: MediaCapabilities) -> Optional[str]:
    """Why the workspace cannot speak with ``recipe``'s toolkit now; ``None`` when it can."""
    if caps.problem:
        return caps.problem
    if recipe.toolkit not in caps.connected:
        return f"{recipe.label} is not connected in this workspace: connect it on Tools & Integrations, or choose Kokoro."
    if not caps.actions(recipe.toolkit, TTS):
        return (
            f"{recipe.label}'s speech action is not available here (not on the Socials media allowlist, "
            "not in its synced actions, or blocked): choose Kokoro."
        )
    if recipe.credit_billed and not caps.actions(recipe.toolkit, BALANCE):
        return (
            f"{recipe.label} bills credit, and its balance action is not available here, so what it spends "
            "could not be booked: sync its actions on Tools & Integrations, or choose Kokoro."
        )
    return None


def plan_for(voice: Optional[Mapping[str, Any]], caps: MediaCapabilities) -> Optional[VoicePlan]:
    """The plan for the post's ``voice`` (``service.validate_voice``'s shape): ``None`` for
    Kokoro; :class:`VoiceUnavailable` when the workspace cannot speak with it now."""
    if not voice or voice.get("toolkit") in (None, service.KOKORO):
        return None
    toolkit = str(voice["toolkit"])
    recipe = RECIPES.get(toolkit)
    if recipe is None:
        raise VoiceUnavailable(f"{toolkit} is not a voice Socials can speak with: choose Kokoro or a voice toolkit.")
    why = _why_unavailable(recipe, caps)
    if why:
        raise VoiceUnavailable(why)
    balances = caps.actions(toolkit, BALANCE) if recipe.credit_billed else ()
    return VoicePlan(
        toolkit=toolkit,
        label=recipe.label,
        voice_id=str(voice["voice_id"]),
        speak_action=caps.actions(toolkit, TTS)[0],
        balance_action=balances[0] if balances else None,
        name=str(voice.get("name") or ""),
    )


def voice_sources(caps: MediaCapabilities) -> Dict[str, Any]:
    """The voice picker's choices (D11, D15): Kokoro, always; each voice toolkit
    the workspace can speak with; each allowlisted one it has not connected,
    with a link to the Composio connect flow; a connected one it cannot use, and why."""
    sources: List[Dict[str, Any]] = [
        {"toolkit": service.KOKORO, "label": KOKORO_LABEL, "status": AVAILABLE, "builtin": True, "lists_voices": True}
    ]
    connectable = set(caps.connectable(TTS))
    for toolkit, recipe in sorted(RECIPES.items()):
        entry = {"toolkit": toolkit, "label": recipe.label, "builtin": False, "lists_voices": bool(caps.actions(toolkit, VOICES))}
        why = _why_unavailable(recipe, caps)
        if why is None:
            sources.append({**entry, "status": AVAILABLE})
        elif toolkit in connectable and not caps.problem:
            sources.append({**entry, "status": CONNECT})
        elif toolkit in caps.connected:
            sources.append({**entry, "status": UNAVAILABLE, "reason": why})
    return {"sources": sources, "problem": caps.problem}


# ── calling the toolkit ─────────────────────────────────────────────────────
def _params(action: OfferedAction, wanted: Mapping[str, Any], required: Sequence[str]) -> Dict[str, Any]:
    """``wanted`` as the action's cached schema takes it (``toolkit.params_for``);
    a required parameter the schema no longer lists is a :class:`VoiceToolError`."""
    try:
        return params_for(action, wanted, required)
    except ToolkitSchemaChanged as exc:
        raise VoiceToolError(str(exc)) from None


def audio_extension(data: bytes) -> Optional[str]:
    """The audio format of ``data`` by its first bytes; ``None`` when it is not audio."""
    head = data[:12]
    if head.startswith(b"ID3"):
        return "mp3"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if head[:4] == b"OggS":
        return "ogg"
    if head[:4] == b"fLaC":
        return "flac"
    if head[4:8] == b"ftyp":
        return "m4a"
    if len(head) >= 2 and head[0] == 0xFF and head[1] & 0xF6 == 0xF0:
        return "aac"  # ADTS: sync, then layer 00
    if len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0:
        return "mp3"  # MPEG audio frame sync
    return None


async def _read_balance(executor: Any, workspace_id: UUID, plan: VoicePlan) -> Optional[Decimal]:
    if plan.balance_action is None:
        return None
    try:
        result = await call(executor, workspace_id, plan.balance_action, {})
    except Exception:  # noqa: BLE001 — a balance that cannot be read is said so by the caller
        logger.exception("[SocialsVoice] %s's balance could not be read", plan.label)
        return None
    if not result.get("success"):
        logger.warning("[SocialsVoice] %s's balance could not be read: %s", plan.label, error_of(result))
        return None
    return balance_of(result.get("data"), RECIPES[plan.toolkit].balance_keys)


# ── the voices a toolkit lists ──────────────────────────────────────────────
def _first_text(item: Mapping[str, Any], keys: Sequence[str]) -> Optional[str]:
    for key in keys:
        value = item.get(key)
        if isinstance(value, (str, int)) and not isinstance(value, bool) and str(value).strip():
            return str(value).strip()
    return None


def parse_voices(response: Any, *, limit: int, query: Optional[str] = None) -> List[Dict[str, str]]:
    """The first list of voices in a listing (items with an id and a name), as
    ``[{id, name, description?}]``; filtered by ``query`` in the name when the
    toolkit could not filter, at most ``limit``."""
    frontier = [response]
    for _ in range(6):
        for item in frontier:
            if not isinstance(item, list):
                continue
            voices = []
            for entry in item:
                if not isinstance(entry, Mapping):
                    continue
                voice_id, name = _first_text(entry, VOICE_ID_KEYS), _first_text(entry, VOICE_NAME_KEYS)
                if voice_id and name:
                    voice = {"id": voice_id, "name": name}
                    description = entry.get("description")
                    if isinstance(description, str) and description.strip():
                        voice["description"] = description.strip()[:VOICE_DESCRIPTION_CHARS]
                    voices.append(voice)
            if voices:
                wanted = (query or "").strip().lower()
                return [v for v in voices if not wanted or wanted in v["name"].lower()][:limit]
        frontier = [
            v
            for item in frontier
            for v in (item.values() if isinstance(item, dict) else item if isinstance(item, list) else [])
        ]
        if not frontier:
            break
    return []


async def list_voices(
    db: Any,
    workspace_id: UUID,
    toolkit: str,
    *,
    caps: MediaCapabilities,
    limit: int,
    query: Optional[str] = None,
    executor: Any = None,
) -> List[Dict[str, str]]:
    """The voices ``toolkit`` offers the workspace, through its ``voices`` action; Kokoro's
    catalogue for Kokoro (PRD-251B US-B306), with no toolkit called."""
    if toolkit == service.KOKORO:
        return kokoro_listing(query, limit)
    recipe = RECIPES.get(toolkit)
    if recipe is None:
        raise VoiceUnavailable(f"{toolkit} is not a voice Socials can speak with.")
    why = _why_unavailable(recipe, caps)
    if why:
        raise VoiceUnavailable(why)
    listers = caps.actions(toolkit, VOICES)
    if not listers:
        raise VoiceUnavailable(f"{recipe.label} does not list its voices here: enter a voice id instead.")
    action = listers[0]
    wanted: Dict[str, Any] = dict(recipe.list_extra)
    if recipe.list_limit_param:
        wanted[recipe.list_limit_param] = limit
    if recipe.list_query_param and query and query.strip():
        wanted[recipe.list_query_param] = query.strip()
    params = _params(action, wanted, ())
    # A toolkit that does not take the filter lists everything: filter here instead.
    filtered_by_toolkit = bool(recipe.list_query_param) and recipe.list_query_param in params
    result = await call(executor or ComposioToolExecutor(db), workspace_id, action, params)
    if not result.get("success"):
        raise VoiceToolError(f"{recipe.label} did not list its voices: {error_of(result)}")
    return parse_voices(result.get("data"), limit=limit, query=None if filtered_by_toolkit else query)


# ── the money (D13) ─────────────────────────────────────────────────────────
def script_units(recipe: VoiceRecipe, texts: Sequence[str]) -> int:
    """What the toolkit bills ``texts`` by: Fish Audio's UTF-8 bytes, ElevenLabs's characters."""
    return sum(recipe.units(text) for text in texts)


def price_usd(recipe: VoiceRecipe, texts: Sequence[str]) -> float:
    """What speaking ``texts`` costs: their units at the toolkit's configured price per unit."""
    return script_units(recipe, texts) * recipe.usd_per_unit()


def _what(plan: VoicePlan, lines: Sequence[Tuple[str, str]]) -> str:
    return f"The {plan.label} voice ({len(lines)} line{'' if len(lines) == 1 else 's'})"


def _check_caps(session_factory: Callable[[], Any], workspace_id: UUID, post_id: UUID, price: float, what: str) -> None:
    try:
        check_spend(session_factory, workspace_id, post_id, price, what)
    except MediaCapExceeded as exc:
        raise VoiceRefused(str(exc)) from exc


def _cost(plan: VoicePlan, recipe: VoiceRecipe, units: int, before: Optional[Decimal],
          after: Optional[Decimal]) -> Tuple[float, Optional[str]]:
    """What speaking ``units`` cost, and why it was priced rather than read: a
    credit-billed toolkit's balance difference; otherwise, or when a balance
    could not be read, the units at the configured price (never $0)."""
    priced = units * recipe.usd_per_unit()
    if not recipe.credit_billed:
        return priced, None
    if before is None or after is None:
        return priced, f"{plan.label}'s balance could not be read after speaking: booked at its configured price"
    return float(max(before - after, Decimal(0))), None


async def _commit(plan: VoicePlan, recipe: VoiceRecipe, session_factory: Callable[[], Any], *, workspace_id: UUID,
                  post_id: UUID, texts: Sequence[str], price: float) -> int:
    """Book the script's priced amount against the post before its first line is
    spoken (D13, P251W1-RVW-5), off the event loop, so the row is written at
    once: a process that stops mid-script leaves it booked. Its llm_usage row."""
    try:
        return await asyncio.to_thread(
            media_ledger.commit, session_factory, workspace_id, post_id, provider=plan.toolkit,
            model_id=plan.speak_action.slug.lower(), units=script_units(recipe, texts), usd=price,
        )
    except media_ledger.BookingFailed as exc:
        raise VoiceError(f"What {plan.label} would spend could not be booked: nothing was spoken.") from exc


def _settlement(plan: VoicePlan, recipe: VoiceRecipe, booking: int, texts: Sequence[str],
                before: Optional[Decimal], after: Optional[Decimal]) -> Settlement:
    """What the booking settles to (D13): what speaking ``texts``, the lines the
    toolkit was asked, cost. A script none of which was asked is reversed."""
    units = script_units(recipe, texts)
    usd, problem = _cost(plan, recipe, units, before, after)
    if problem:
        logger.error("[SocialsVoice] %s (booking %s)", problem, booking)
    if not units and not usd:
        return Settlement(booking, reverse=True)
    return Settlement(booking, units=units, usd=usd, error_message=problem)


# ── speaking the script ─────────────────────────────────────────────────────
def voice_file_name(line_id: str, extension: str) -> str:
    return f"voice-{line_id.lower()}.{extension}"


async def _audio_of(result: Mapping[str, Any], plan: VoicePlan, line_id: str) -> Tuple[bytes, str]:
    """The line's audio from the speech action's answer, fetched now: provider links expire."""
    returned = returned_file(result.get("data"))
    if returned is None:
        raise VoiceToolError(f"{plan.label} returned no audio for line {line_id}.")
    try:
        data = returned.data or await fetch(
            returned.url,
            max_bytes=config.SOCIALS_VOICE_LINE_MAX_BYTES,
            timeout_seconds=config.SOCIALS_MEDIA_FETCH_TIMEOUT_SECONDS,
        )
    except FileOutputError as exc:
        raise VoiceToolError(f"{plan.label}'s audio for line {line_id} could not be fetched: {exc}.") from exc
    if len(data) > config.SOCIALS_VOICE_LINE_MAX_BYTES:
        raise VoiceToolError(f"{plan.label}'s audio for line {line_id} is larger than the {config.SOCIALS_VOICE_LINE_MAX_BYTES}-byte limit.")
    extension = audio_extension(data)
    if extension is None:
        raise VoiceToolError(f"{plan.label} returned something that is not audio for line {line_id}.")
    return data, extension


def _store(store: MediaStore, key: str, data: bytes, content_type: str) -> None:
    with tempfile.TemporaryDirectory(prefix="socials-voice-") as scratch:
        path = Path(scratch) / "line"
        path.write_bytes(data)
        store.put_file(key, path, content_type)


async def _speak_line(
    executor: Any, store: MediaStore, plan: VoicePlan, recipe: VoiceRecipe,
    workspace_id: UUID, post_id: UUID, line_id: str, text: str,
) -> SpokenLine:
    voice = [plan.voice_id] if recipe.voice_as_list else plan.voice_id
    wanted = {recipe.text_param: text, recipe.voice_param: voice, **recipe.speak_extra}
    params = _params(plan.speak_action, wanted, (recipe.text_param, recipe.voice_param))
    result = await call(executor, workspace_id, plan.speak_action, params)
    if not result.get("success"):
        raise VoiceToolError(f"{plan.label} could not speak line {line_id}: {error_of(result)}")
    data, extension = await _audio_of(result, plan, line_id)
    try:
        key = media_key(workspace_id, post_id, voice_file_name(line_id, extension))
    except MediaNameError as exc:
        raise VoiceError(f"line {line_id} cannot be stored: {exc}") from exc
    content_type = AUDIO_TYPES[extension]
    try:
        await asyncio.to_thread(_store, store, key, data, content_type)
    except Exception as exc:  # noqa: BLE001 — any storage error fails the render, loudly
        logger.exception("[SocialsVoice] storing %s failed", key)
        raise VoiceError(f"{plan.label}'s audio for line {line_id} could not be stored.") from exc
    return SpokenLine(
        line_id=line_id, key=key, extension=extension, content_type=content_type,
        bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
    )


async def _speak_lines(
    plan: VoicePlan,
    recipe: VoiceRecipe,
    *,
    workspace_id: UUID,
    post_id: UUID,
    lines: Sequence[Tuple[str, str]],
    price: float,
    session_factory: Callable[[], Any],
    store: MediaStore,
) -> Dict[str, SpokenLine]:
    """Each line spoken and stored, one call per line. The script's price is
    booked before the first line, and settled to what speaking spent, off the
    event loop, whatever happened (P251W1-RVW-5)."""
    spoken: Dict[str, SpokenLine] = {}
    attempted: List[str] = []
    db = session_factory()
    try:
        executor = ComposioToolExecutor(db)
        # Only a credit-billed toolkit reads a balance difference: only it needs the credit window.
        credits = credit_window(session_factory, workspace_id, plan.toolkit) if recipe.credit_billed else nullcontext()
        async with credits:
            started = time.monotonic()
            before = await _read_balance(executor, workspace_id, plan)
            if recipe.credit_billed and before is None:
                raise VoiceToolError(
                    f"{plan.label}'s balance could not be read, so what it would spend could not be booked: "
                    "nothing was spoken."
                )
            booking = await _commit(plan, recipe, session_factory, workspace_id=workspace_id, post_id=post_id,
                                    texts=[text for _, text in lines], price=price)
            try:
                for line_id, text in lines:
                    attempted.append(text)
                    spoken[line_id] = await _speak_line(executor, store, plan, recipe, workspace_id, post_id, line_id, text)
            finally:
                after = await _read_balance(executor, workspace_id, plan) if recipe.credit_billed else None
                settlement = _settlement(plan, recipe, booking, attempted, before, after)
                latency_ms = int((time.monotonic() - started) * 1000)
                await asyncio.to_thread(media_ledger.settle, session_factory, [settlement], latency_ms)
    finally:
        db.close()
    return spoken


async def _check_script(plan: Optional[VoicePlan], lines: Sequence[Tuple[str, str]], workspace_id: UUID) -> None:
    """PRD-264 ART5-1: the script's lines, and the name of the voice that speaks them (a voice cloned
    from a real person may say so), through the generation guard; :class:`ScriptRefused` when refused."""
    voice = (f"The voice it is spoken in: {plan.label}, {plan.name}",) if plan is not None and plan.name else ()
    request = generation_guard.GenerationRequest(path=GUARD_PATH, texts=tuple(text for _, text in lines) + voice)
    verdict = await generation_guard.check(request, workspace_id=workspace_id)
    if not verdict.allowed:
        raise ScriptRefused(f"{verdict.message} Nothing was spoken.")


async def speak(
    plan: Optional[VoicePlan],
    *,
    workspace_id: UUID,
    post_id: UUID,
    lines: Sequence[Tuple[str, str]],
    session_factory: Callable[[], Any],
    store: MediaStore,
) -> Dict[str, SpokenLine]:
    """Speak each ``(line id, text)`` through the plan's toolkit, one call per
    line, and copy each line's audio into our storage as it returns.

    Priced first (D13): the script's units at the toolkit's configured price must
    fit the post's cap and the workspace's monthly media cap, read inside the
    workspace's spend window (the one footage takes), so every check sees what
    was booked before it. Over either cap nothing is spoken:
    :class:`VoiceRefused`. The price is booked on the media lane before the first
    line is spoken, and settled to what speaking spent before the window closes,
    whatever happened (P251W1-RVW-5). :class:`VoiceError` when a line cannot be
    spoken or kept.

    Every line goes through the generation guard first (PRD-264 ART5-1), whoever
    speaks it: :class:`ScriptRefused` when it refuses. ``plan`` None is Kokoro,
    which speaks the script inside media-render: checked, then nothing is spoken
    here."""
    await _check_script(plan, lines, workspace_id)
    if plan is None:
        return {}
    recipe = RECIPES[plan.toolkit]
    price = price_usd(recipe, [text for _, text in lines])
    async with spend_window(session_factory, workspace_id):
        await asyncio.to_thread(_check_caps, session_factory, workspace_id, post_id, price, _what(plan, lines))
        return await _speak_lines(
            plan, recipe, workspace_id=workspace_id, post_id=post_id, lines=lines, price=price,
            session_factory=session_factory, store=store,
        )
