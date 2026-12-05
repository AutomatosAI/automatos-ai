"""PRD-251 S2.2a (US-207): the composer turns a brief into a draft proposal.

ONE call to the workspace's model, through the platform's LLM manager (usage is
tracked under ``request_type='socials_compose'``), with what the workspace
already has: the brand kit's voice, its social templates and their variables,
the connected channels and their copy limits, candidate sources for the brief,
and the built-in Socials skills when present. The proposal is NOT saved: the
person reviews it in the composer, then saves the draft.

The model's JSON is never trusted (``compose_checks.py``): a template must be one
of the workspace's, variables must fit its schema, a source must be one of the
candidates (the model cannot invent a figure's source), and each channel's copy
fits its limits. JSON the model gets wrong is asked for once more; a second
failure is :class:`ComposeFailed` (the API answers 502). A call that outlasts
``SOCIALS_COMPOSE_TIMEOUT_SECONDS`` is :class:`ComposeTimedOut` (504).

An answer that leaves its template's required variables empty (a video template has
dozens) is followed up (``_filled``): those variables are asked for by name, at most
``FILL_BATCH`` a call so each answer fits the output budget, and merged in. A post Auto
writes is then one the render can make; what the model still leaves empty stays in
the warnings ("No value yet for: ...").

F378 (night 11, 7 Oct): the follow-ups go round again (``FILL_ROUNDS``, all within
``PROPOSE_BUDGET_CALLS`` timeouts) for what is still missing, a refused value with the
reason; the model may answer null for a fact the brief does not give, and every required
field still empty comes back as an owner's question (``questions``), by its label.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from core.social_cuts import schema_for_length
from core.services.prompt_registry import live_prompt
from core.social_templates import resolve_variables
from modules.socials import compose_checks, compose_facts
from modules.socials.copy_limits import limits_for

logger = logging.getLogger(__name__)

SERVICE_NAME = "socials"
REQUEST_TYPE = "socials_compose"
ATTEMPTS = 2  # the first answer, and one retry when its JSON is unusable
SKILL_NAMES = ("social-brand-voice", "social-template-payloads")
SKILL_MAX_CHARS = 6000
TEXT_FORMAT = "text"
WORDS_PER_SECOND = 2.5  # the editor's rule of thumb for a spoken line (PRD-251B mockup)
VOICE_EXAMPLES_NOTE = (
    "voice_examples are posts you drafted and the owner rewrote before approving them: write as the "
    "approved versions do (their length, their words, what they leave out), never as your drafts did."
)
RECENT_OPENINGS_NOTE = (
    "recent_openings are how this workspace's last posts began: open this one differently, and never "
    "reuse their hook."
)
VISUAL_PROMPTS_NOTE = (
    'Also answer "visual_prompts": {"<slot>": "..."}, one for each slot in visual_slots: what its image '
    "or footage shows, in one or two sentences, following brand_style when it is given. No words, letters, "
    "numbers or logos in it: every word on screen is template text."
)
# The fields the owner wrote themselves stay theirs: Auto writes the rest around them.
GIVEN_FIELDS_NOTE = (
    "given_fields are fields of the template the owner wrote themselves. Each stays exactly as written: leave "
    "them out of variables, and write every other field to fit them."
)
# F382 (night 11): "|" in a feature's text printed as it is. Only a display line breaks on it.
LINE_BREAK_NOTE = (
    'Only a variable whose description says to use | to break the line takes "|"; write every other '
    "variable as plain text, with no |."
)
_FENCED = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.S)

FILL_BATCH = 25  # the most variables one follow-up asks for: its answer stays inside the output budget
# F378 (night 11): the follow-ups go round again for what the last round left empty or got
# refused, at most FILL_ROUNDS times, and the whole proposal (its answer, the copy's re-ask and
# every follow-up) takes at most PROPOSE_BUDGET_CALLS model timeouts.
FILL_ROUNDS = 3
PROPOSE_BUDGET_CALLS = 4
# 19 Nov 2026: a template's words are Auto's to write; only a claim waits for a fact. Answering null
# for every field the brief did not spell out left a week of plan posts waiting on the owner for
# headings, list labels and a phone screen's example text (55 of an App promo's 87 fields).
TEMPLATE_WORDS_NOTE = (
    "A variable not marked claim is the template's own words (a heading, a slogan, a label, a list item, a "
    "button, a spoken line, the example text on a product's screen or in a chat): write it from the brief, its "
    "facts and the brand voice, and never leave it empty. A product's screens show it in use with everyday "
    "example content; that content states no figure, result or customer as the product's."
)
FILL_NOTE = (
    "Your answer left these variables of the template you chose without a value, and the post cannot be "
    'made without them. Answer with ONE JSON object only, shaped {"variables": {"<name>": "<value>"}}, giving '
    "each of them a value that fits its schema below, from the brief and in the brand voice. A variable marked "
    "refused had a value that does not fit, for the reason given: give one that does. The rules above still hold: "
    "use only the facts the brief gives for what the post states as true. " + TEMPLATE_WORDS_NOTE + " Only for a "
    "variable marked claim whose fact the brief does not give, answer null and the owner is asked; never invent "
    "a source, a URL, a figure, a price or a date."
)
# F378 (night 11): the composer uses the facts it is given and nothing else; 19 Nov 2026: for what the
# post states as true. The template's words are written (TEMPLATE_WORDS_NOTE).
FACTS_NOTE = (
    "Use only the facts the brief gives for what the post states as true. Never add a product detail, a tasting "
    "note, a price, an offer, shipping or delivery, a handle, a growth claim, a customer's name, a date or a "
    "source that nobody gave. " + TEMPLATE_WORDS_NOTE + " Where a variable marked claim needs a fact the brief "
    "does not give, leave it out of variables and say what you need in questions, in the owner's words: the "
    "owner is asked, nothing is made up."
)
HANDLE_NOTE = "A handle is one of brand_handles, the brand kit's own; with none there, leave every handle empty."
# 19 Nov 2026: every video's end card asks for the web address, and the composer was never given
# the brand kit's own, so it stayed empty and the render waited on the owner.
WEBSITE_NOTE = (
    "A web address on the post is brand_website, the brand kit's own, written as its field asks; with none "
    "there, leave it empty. Never write another."
)
# F378 (B11, B16): a retake starts from the post as it is and the guidance is a hard rule.
RETAKE_RULES_NOTE = (
    "This is another take of a post: current_take is the post as it is now, its copy and its fields. Start from "
    "it and change only what the owner's guidance (the brief's 'Changes requested:' line) asks: keep every other "
    "word, value and fact as it is, and add no fact it does not hold. The guidance is a hard rule: what it says not "
    "to say goes and nothing like it comes back; what it says to keep stays word for word. Without guidance, write "
    "a better take of the same facts."
)
# F378 (B19, B18): the template that fits the brief, by what each one is for.
PICK_NOTE = (
    "Pick the template whose description fits the brief. A template made for software (an app, a dashboard, "
    "agents) suits only a brief about software. A template with photo_slots suits only a brief that has a photo or "
    "says the owner will add one, and then name the photo in questions; never pick one whose photo slot is "
    "required when the brief says there is no photo."
)
# F378 (night 11): a placeholder left in the copy is asked about once, with the reason.
COPY_FIX_NOTE = (
    "Your copy holds template placeholders, which a post never shows (listed below). Answer with ONE JSON "
    'object only, shaped {"copy": {"base": "...", "channels": {"<toolkit>": "..."}}}: the same copy with each '
    "placeholder replaced by the real words the brief gives. Where the brief does not give the fact a placeholder "
    "stands for, rewrite the sentence without it: never make the fact up."
)
# F378: the skills write tool calls with {braces} where a value goes; a post never does.
SKILLS_NOTE = (
    "The skills below write examples with {braces} or [brackets] where a value goes. A post never carries "
    "braces, brackets, field names or the words true, false or null as text: write the real words."
)
RETRY_NOTE = (
    "Your answer was not the JSON object asked for. Answer again with ONLY that "
    "JSON object, no prose and no code fence."
)


class ComposeFailed(Exception):
    """The model did not give a usable proposal (502)."""


class ComposeTimedOut(Exception):
    """The model did not answer in time (504)."""


@dataclass(frozen=True)
class ComposeContext:
    """Everything the composer knows, gathered from the caller's workspace."""

    brief: str
    format: Optional[str]
    channels: Sequence[Mapping[str, Any]]  # {toolkit, label}: the selected, connected channels
    templates: Sequence[Mapping[str, Any]]  # {id, name, description, format, sizes, variables_schema, photo_slots}
    candidates: Sequence[Mapping[str, Any]]  # sources.search() candidates
    voice: Mapping[str, Any] = field(default_factory=dict)  # the brand kit's voice
    skills: Mapping[str, str] = field(default_factory=dict)  # built-in skill name → its text
    warnings: Sequence[str] = ()  # what gathering already had to say
    # PRD-251B (B5, US-B103): the editor's choices. A chosen template is the ONLY one
    # listed and is used whatever the model answers; a chosen length is one the template
    # declares, and the model gets its spoken-word budget. A text post has no template.
    template_id: Optional[str] = None
    length_seconds: Optional[int] = None
    # PRD-251B (B9, US-B303): the brand kit's style profile, as a paragraph; empty without one.
    style: str = ""
    # PRD-251B (US-B305): the template slots an AI tool fills for this post ({slot, kind, label}),
    # each needing a prompt from the model (``visual_prompts``); none for most posts.
    visual_slots: Tuple[Mapping[str, str], ...] = ()
    # PRD-251C (C5, US-C105): how the workspace's last posts began, newest first.
    recent_openings: Tuple[str, ...] = ()
    # PRD-251C (C8, US-C406): copy Auto drafted and the copy the owner approved instead, newest first.
    voice_examples: Tuple[Mapping[str, str], ...] = ()
    # F378 (night 11): the brand kit's social_handles (toolkit → handle), the only handles a post carries.
    handles: Mapping[str, str] = field(default_factory=dict)
    # The brand kit's company website without its scheme (automatos.app): the only web address a post carries.
    website: str = ""
    # F378: on a retake, the post as it is now ({copy, variables: {name: value}}), the take to start from.
    current_take: Mapping[str, Any] = field(default_factory=dict)
    # The template fields the owner filled in themselves (name → value): kept as written, never rewritten.
    given_fields: Mapping[str, Any] = field(default_factory=dict)


# ── the prompt ──────────────────────────────────────────────────────────────
# The opening and the answer shape are code; the instructions after them are the stored prompt.
_ANSWER_SHAPE = {
    "title": "a short working title",
    "copy": {"base": "the text every channel starts from", "channels": {"<toolkit>": "that channel's text"}},
    "format": "one of video, image, carousel, fact_card, infographic, text",
    "template_id": "the id of ONE template listed (null for a text post)",
    "variables": {"<variable name>": "its value"},
    "sources": {"<claim variable name>": {"kind": "<candidate kind>", "ref": "<candidate ref>"}},
    "questions": ["what you need from the owner to finish the post, in plain words"],
}


def _channel_lines(ctx: ComposeContext) -> List[Dict[str, Any]]:
    return [{**dict(c), "limits": limits_for(str(c.get("toolkit")))} for c in ctx.channels]


def _candidate_lines(ctx: ComposeContext) -> List[Dict[str, Any]]:
    keys = ("kind", "ref", "title", "detail", "value", "as_of")
    return [{k: c.get(k) for k in keys if c.get(k) is not None} for c in ctx.candidates]


def _turn_notes(ctx: ComposeContext) -> List[str]:
    """The notes this compose's own choices call for, in the order the system prompt gives them."""
    notes = (
        (ctx.template_id, "The template is chosen: use the one template listed, and no other."),
        (ctx.length_seconds,
         f"The video is {ctx.length_seconds} seconds long: fit the spoken words into the budget given "
         "(spoken_words_budget) and keep every on-screen line short."),
        (ctx.format == TEXT_FORMAT,
         "This is a text-only post: no template, no variables and no image; write the copy only."),
        (ctx.format != TEXT_FORMAT, LINE_BREAK_NOTE),
        (ctx.visual_slots, VISUAL_PROMPTS_NOTE),
        (ctx.current_take, RETAKE_RULES_NOTE),
        (ctx.given_fields, GIVEN_FIELDS_NOTE),
        (ctx.recent_openings, RECENT_OPENINGS_NOTE),
        (ctx.voice_examples, VOICE_EXAMPLES_NOTE),
        (ctx.skills, SKILLS_NOTE),
    )
    return [note for wanted, note in notes if wanted]


def _system(ctx: ComposeContext, text: Optional[str] = None) -> str:
    """The system prompt: the opening and answer shape (code), then the stored prompt "socials-compose" as it
    is live now (PRD-294 §4.2), or ``text`` when given (a prompt test's draft, §4.5), then the notes. Reads the
    store on a cache miss: build it off the event loop."""
    instructions = live_prompt("socials-compose").text if text is None else text
    parts = [
        "You draft social media posts for this workspace. Answer with ONE JSON object only, shaped:",
        json.dumps(_ANSWER_SHAPE),
        instructions,
        FACTS_NOTE,
        HANDLE_NOTE,
        WEBSITE_NOTE,
        PICK_NOTE,
    ]
    parts.extend(_turn_notes(ctx))
    for name, text in ctx.skills.items():
        parts.append(f"## Skill: {name}\n{text[:SKILL_MAX_CHARS]}")
    return "\n\n".join(parts)


def build_messages(ctx: ComposeContext) -> List[Dict[str, str]]:
    """The one conversation the model is asked (system, then the workspace's material)."""
    material = {
        "brief": ctx.brief,
        "format": ctx.format,
        "brand_voice": dict(ctx.voice),
        "channels": _channel_lines(ctx),
        "templates": [dict(t) for t in ctx.templates],
        "candidate_sources": _candidate_lines(ctx),
        "brand_handles": dict(ctx.handles),  # F378: the only handles a post may carry
        "brand_website": ctx.website,  # the only web address a post may carry
    }
    if ctx.template_id:
        material["template_id"] = ctx.template_id
    if ctx.length_seconds:
        material["length_seconds"] = ctx.length_seconds
        material["spoken_words_budget"] = int(round(ctx.length_seconds * WORDS_PER_SECOND))
    if ctx.style:
        material["brand_style"] = ctx.style  # every image and footage prompt follows it (US-B303)
    if ctx.visual_slots:
        material["visual_slots"] = [dict(slot) for slot in ctx.visual_slots]
    if ctx.recent_openings:
        material["recent_openings"] = list(ctx.recent_openings)
    if ctx.voice_examples:
        material["voice_examples"] = [dict(example) for example in ctx.voice_examples]
    if ctx.current_take:
        material["current_take"] = dict(ctx.current_take)  # F378: the take a retake starts from
    if ctx.given_fields:
        material["given_fields"] = dict(ctx.given_fields)  # the owner's own words, kept as written
    return [
        {"role": "system", "content": _system(ctx)},
        {"role": "user", "content": json.dumps(material, default=str, ensure_ascii=False)},
    ]


# ── the model ───────────────────────────────────────────────────────────────
def llm_factory(workspace_id: Any) -> Callable[[], Any]:
    """The workspace's model, through the platform's LLM manager: usage is tracked
    as ``socials_compose`` for the workspace."""

    def build() -> Any:
        from core.llm import create_llm_manager

        return create_llm_manager(service_name=SERVICE_NAME, workspace_id=workspace_id, request_type=REQUEST_TYPE)

    return build


# ── the answer ──────────────────────────────────────────────────────────────
def parse_answer(text: Any) -> Optional[Dict[str, Any]]:
    """The JSON object in the model's answer (bare, or in a code fence), or ``None``."""
    if not isinstance(text, str) or not text.strip():
        return None
    body = text.strip()
    fenced = _FENCED.search(body)
    if fenced:
        body = fenced.group(1)
    elif not body.startswith("{"):
        start, end = body.find("{"), body.rfind("}")
        body = body[start:end + 1] if 0 <= start < end else body
    try:
        parsed = json.loads(body)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


async def _ask(llm: Any, messages: List[Dict[str, str]], timeout: float) -> Optional[Dict[str, Any]]:
    try:
        response = await asyncio.wait_for(llm.generate_response(messages), timeout=timeout)
    except asyncio.TimeoutError:
        raise ComposeTimedOut(f"The model did not answer within {timeout:g} seconds. Try again.") from None
    return parse_answer(getattr(response, "content", None))


def _missing(proposal: Mapping[str, Any]) -> List[str]:
    """The chosen template's variables with neither a value nor a default: the render's own test,
    at the post's length (F377: a cut asks only for what it shows)."""
    schema = schema_for_length(proposal.get("template") or {}, proposal.get("length_seconds"))
    supplied = {name: spec.get("value") for name, spec in (proposal.get("variables") or {}).items()}
    return resolve_variables(schema, supplied).missing if schema else []


def _blank(value: Any) -> bool:
    """A value that says "I don't know": nothing, or empty text."""
    return value is None or (isinstance(value, str) and not value.strip())


def _refused(given: Mapping[str, Any], schema: Mapping[str, Any]) -> Dict[str, str]:
    """F378: each variable ``given`` holds a value for that does not fit, with why ("is longer
    than 24 characters (31 given)"), so the follow-up can say it."""
    supplied = {name: (v.get("value") if isinstance(v, dict) else v) for name, v in given.items() if name in schema}
    problems = resolve_variables(schema, supplied).invalid  # each "<name> <why>"
    return dict(problem.split(" ", 1) for problem in problems if " " in problem)


async def _fills(llm: Any, history: List[Dict[str, str]], asks: Mapping[str, Any],
                 timeout: float) -> Tuple[Dict[str, Any], Set[str]]:
    """The values one follow-up gives for the variables ``asks`` names, and the ones it
    answered null for (F378: the brief does not give them; the owner is asked). Nothing when
    its answer is unusable or late."""
    ask = FILL_NOTE + "\n" + json.dumps(dict(asks), ensure_ascii=False, default=str)
    try:
        raw = await _ask(llm, [*history, {"role": "user", "content": ask}], timeout)
    except ComposeTimedOut:
        logger.warning("[Socials] compose follow-up for %d variables timed out", len(asks))
        return {}, set()
    values = raw.get("variables") if isinstance(raw, dict) else None
    if not isinstance(values, dict):
        return {}, set()
    answered = {name: values[name] for name in asks if name in values}
    return ({name: v for name, v in answered.items() if not _blank(v)},
            {name for name, v in answered.items() if _blank(v)})


async def _fill_round(llm: Any, history: List[Dict[str, str]], schema: Mapping[str, Any], given: Mapping[str, Any],
                      names: Sequence[str], timeout: float, deadline: float) -> Tuple[Dict[str, Any], Set[str]]:
    """One round of follow-ups for ``names``, ``FILL_BATCH`` a call, each within the time left;
    a value that was refused is asked for with the reason."""
    refused = _refused(given, schema)
    fills: Dict[str, Any] = {}
    declined: Set[str] = set()
    for start in range(0, len(names), FILL_BATCH):
        left = deadline - _now()
        if left <= 0:
            break
        batch = names[start:start + FILL_BATCH]
        asks = {name: {**schema[name], "refused": refused[name]} if name in refused else schema[name] for name in batch}
        values, nulls = await _fills(llm, history, asks, min(timeout, left))
        fills.update(values)
        declined |= nulls
    return fills, declined


async def _filled(raw: Mapping[str, Any], proposal: Dict[str, Any], ctx: ComposeContext, llm: Any,
                  messages: List[Dict[str, str]], timeout: float, deadline: float) -> Dict[str, Any]:
    """The proposal with the required variables its answer left empty (``_missing``) asked
    for by name, merged over the answer (a value it gave that holds is never replaced) and
    checked again; F378: round after round (``FILL_ROUNDS``, within ``deadline``) until none
    is missing, a round adds nothing, or the model says the brief does not give it. What is
    still missing becomes the owner's questions (``propose``)."""
    if not _missing(proposal):
        return proposal
    schema = proposal["template"]["variables_schema"]
    history = [*messages, {"role": "assistant", "content": json.dumps(raw, ensure_ascii=False, default=str)}]
    given: Dict[str, Any] = dict(raw.get("variables")) if isinstance(raw.get("variables"), dict) else {}
    declined: Set[str] = set()
    for _round in range(FILL_ROUNDS):
        skipped = declined | compose_facts.unaskable(proposal, ctx)  # the owner's to give, never the model's
        names = [name for name in _missing(proposal) if name not in skipped]
        if not names or deadline - _now() <= 0:
            break
        fills, nulls = await _fill_round(llm, history, schema, given, names, timeout, deadline)
        declined |= nulls
        if not fills:
            break
        given = {**given, **fills}
        proposal = compose_checks.checked_proposal({**raw, "template_id": proposal["template_id"], "variables": given}, ctx)
    return proposal


def _with_questions(proposal: Dict[str, Any]) -> Dict[str, Any]:
    """F378: the proposal with each required variable still missing asked of the owner, by
    its label ("Source line"), never as an incomplete proposal that says nothing."""
    missing = _missing(proposal)
    if not missing:
        return proposal
    schema = proposal["template"]["variables_schema"]
    return compose_facts.with_notes(proposal, [], [compose_facts.field_label(name, schema.get(name)) for name in missing])


def _now() -> float:
    return asyncio.get_running_loop().time()


async def _copy_fixed(raw: Dict[str, Any], proposal: Dict[str, Any], ctx: ComposeContext, llm: Any,
                      messages: List[Dict[str, str]], timeout: float) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """F378: the answer and its proposal, with the copy asked for once more when it holds a
    template placeholder; an unusable or late answer leaves both as they were (the placeholder
    stays a warning and an owner's question)."""
    found = compose_facts.copy_placeholders(proposal["copy"])
    if not found:
        return raw, proposal
    listed = {"copy": proposal["copy"], "placeholders": [f"{where}: {placeholder}" for where, placeholder in found]}
    history = [*messages, {"role": "assistant", "content": json.dumps(raw, ensure_ascii=False, default=str)}]
    ask = COPY_FIX_NOTE + "\n" + json.dumps(listed, ensure_ascii=False)
    try:
        answer = await _ask(llm, [*history, {"role": "user", "content": ask}], timeout)
    except ComposeTimedOut:
        logger.warning("[Socials] compose follow-up for the copy's placeholders timed out")
        return raw, proposal
    copy = answer.get("copy") if isinstance(answer, dict) else None
    if not isinstance(copy, dict):
        return raw, proposal
    fixed = {**raw, "copy": copy}
    return fixed, compose_checks.checked_proposal(fixed, ctx)


async def propose(ctx: ComposeContext, llm_factory: Callable[[], Any], timeout: float) -> Dict[str, Any]:
    """The proposal for ``ctx``: one call, one retry when the JSON is unusable, the copy asked
    for again when it holds a placeholder (F378), and follow-ups for the template's required
    variables the answer left empty; what is still missing is asked of the owner (``questions``)."""
    llm = llm_factory()
    messages = await asyncio.to_thread(build_messages, ctx)  # the stored prompt's read stays off the loop
    deadline = _now() + timeout * PROPOSE_BUDGET_CALLS  # F378: every follow-up fits in this
    for attempt in range(ATTEMPTS):
        raw = await _ask(llm, messages, timeout)
        if raw is not None:
            left = min(timeout, deadline - _now())  # the copy's follow-up fits in the budget too
            raw, proposal = await _copy_fixed(raw, compose_checks.checked_proposal(raw, ctx), ctx, llm, messages, left)
            return _with_questions(await _filled(raw, proposal, ctx, llm, messages, timeout, deadline))
        logger.warning("[Socials] compose answer %d was not JSON", attempt + 1)
        messages = [*messages, {"role": "user", "content": RETRY_NOTE}]
    raise ComposeFailed("The model's answer could not be read as a proposal. Try again, or start from a blank draft.")
