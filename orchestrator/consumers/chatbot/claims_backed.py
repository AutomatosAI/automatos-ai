"""PRD-256 FX-006: each claim of the answer is matched to the turn's done writes.

US-002's rule fired the not-done line only when NO write went through, so one successful
write silenced it for every other claim of the reply: night 12 (A697) said "I've reverted
the heartbeat" with no call at all, beside a refused playbook write and a saved memory, and
no line was shown. Now each completed-action claim of the answer (``COMPLETED_ACTION``) is
read for its verb and matched to the turn's done write receipts by the verb's family
(``FAMILIES``: created → a create, sent → a send, saved → a memory or a thing saved,
reverted → an update, installed → an install, …). A claim no done write of its family backs is not done, whatever
else succeeded in the turn. A claim with no verb of its own ("Done.", "it's now on your board",
"you should now see it", "I've made the changes") says no more than that work happened: any done
write backs it. P256-FIX-RVW-36: any other verb in no family ("I've rejected the card.", "I've
stopped the mission.") needs a done write whose name shares its stem (reject_mission, stop_…) or
goes by its other words ("put it on your board" is a create, "marked it as done" an approval):
a saved memory backs no rejection.
P256-FIX-RVW-6: added, paused, enabled, "set up", "turned off", uploaded, booked, paid,
connected, … have families (the deleted families asked an update for paused or "set up"), a
participle coordinated with a claim is a claim of its own ("I've created the task and sent it
to Declan" is created and sent), and the reply's own content exempts only its clause ("Here's
the update: the card has been approved." is a claim).

The line names what was not done ("Just to be clear: I haven't reverted anything in this
reply…"); a bare "Done." gets the plain not-done line ("…nothing has changed"). P256-FIX-N15-1/N15-2:
it is said in the claim's place, the claim taken out (``claim_removed``), never above the reply.

The shapes read as a report of work done: "I've <verb>", "has/have been <verb>" (a state like
"has been based on" is not a report), "it's been <verb>", "is now <verb>", "<Subject> launched ✅",
"you should now see", "was/were <verb>", and a sentence that is only "Done." (a shape with no
verb of its own: its verb is ""). P256-FIX-RVW-7: the first person ("I've <verb>", and what it
coordinates) is the writer's own claim; an agent's run reads only that (``first_person``): its
passives are its customer draft's voice. A simple-past passive with a past time in its sentence
("Ticket #1110 was completed at 03:04", "were approved this morning", "the order was placed last
week") reports history, not this turn's own work (P256-FIX-RVW-1, F186): it is no claim; without
one ("The card was approved.") it is (P256-FIX-RVW-20), unless it denies ("Nothing was done
yet.", "no step was added"), describes ("the coffees that were identified") or says a refusal
("was refused"). Replied, texted and dm'd are sends; shared and invited need a share/invite
write or a send, refunded a refund or a payment write: a mail draft or a saved memory backs none.
What the answer quotes ("> " lines, a fenced block) is a draft in its writer's voice, never a
claim. A plan word exempts only the claim it introduces ("Once I've sent it…"), never a claim
further on ("I'll just confirm that the card has been approved" is a claim); the reply's own
content ("I've drafted the email below", in its clause) and a past time ("was approved
yesterday", "as I've noted before", in its sentence) are not reports of this turn's work, nor is
the owner heard ("I've noted that you're happy to…") or a read begun ("I've started reading…").
P256-FIX-RVW-25: with the families gone this rule is the only guard, and a passive escaped it. A
stative passive ("The post is published.", "The task is done.", "is based on" a state), "got/went"
("The post got sent.", "It went out."), the first person's simple past ("I sent the email to
Declan.") and a sentence that is only "<Noun> <participle>." ("Email sent.", "Posted!") are claims,
under the same plan-word, reply-content, history and denial exemptions, and a stative one that
says what a read found ("I found that the boxes are posted on Monday") is none; a participle that
continues the claim's list after a comma is a claim of its own ("I've created the ticket, emailed Sam.").
P256-FIX-RVW-30: a turn that raised a card for the owner's click (a waiting receipt) says so in the
first person ("I've raised a card to change Scout's model", "I've sent you an approval card"): a
claim of raising, requesting, sending, submitting, putting or queuing whose clause names the ask (a
card, an approval, a click, an OK, a sign-off) is the ask, backed by it (``waiting``). A claim of the
change itself ("I've changed Scout's model.") never is, nor a numbered card sent or a card sent back.
P256-FIX-RVW-34: "made" is in no family of its own: "I've made a note of that." is noted, "I've made Scout
the owner of #0931." assigned, "I've made a carousel" a create, "I've made the changes" only that work
happened. A calendar write (GOOGLECALENDAR_CREATE_EVENT) backs "scheduled" and "booked". A question asks,
it reports nothing ("Can you confirm the invoice was paid?"), unless it opens on no question word and its
claim comes before a clause break ("I've sent it to Declan, want me to chase?"). "Mission #0365 has been
cancelled." after a read of #0365 says what the read found: a has-been or was claim about a number a
done read of the turn names is no claim.
P256-FIX-RVW-35: common report shapes escaped. A looking verb before the done verb ("I've reviewed and approved
the card.", "I checked the board and approved #0931.") claims the done verb, a family's; a line that opens on
its verb, after a bullet, a tick, "Okay," or "Just" ("Sent the email to Declan.", "Okay, sent it to Sam.") with
an object after it ("Scheduled for Monday", "Approved by Rosa" and a label like "Completed" say a state), or on
a numbered thing ("Card 0931 moved to Done."), is a claim; so is a bulleted "- Task created" with no full stop
and a ticked "✅ Email sent to Sam". "Done:" or "Done —" is the bare done claim, unless a claim of its sentence
follows ("Done — I've created the agent." is created); "went ahead and" is an adverb of the first person, an
adverb may follow "been" ("has been successfully created"), and "<noun>'s been <verb>" is the has-been shape
("The card's been approved.", never "Nothing's been sent" or "who's been assigned").
P256-FIX-RVW-37: four claims a verb's family alone cannot read come back through this rule (``claims_by_kind``): a
document said created, generated or saved needs a write that makes one (F351), "each step will pause" a mission whose
receipt says each step waits (F308), "all agents know" a write other than memory (F324), and a reply ending "I will now
send …" a write of that family (F261-A).
P256-FIX-N17-5 (F446/F441): ``own_only`` reads only the writer's own reports (``_own``), for the gate after a turn that
only read (``claim_removed``); a sentence ends at a full stop only before whitespace, a closing mark or the end
(``SENTENCES``), read where the reply as written splits; an upload backs "updated", and a memory "replaced".
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

from consumers.chatbot import claims_by_kind as kinds
from consumers.chatbot.claim_check import NOT_DONE
from consumers.chatbot.claims_not_reports import looked_something_up, not_a_report, recalled
from modules.tools.execution.call_effects import ROOM_LINKED_SAID, ROOM_THERE_SAID, SIGN_IN_LINK_ONLY
from modules.tools.execution.composio_action import is_slug, slug_stems

Receipt = Dict[str, Any]
Backs = Callable[[Receipt], bool]

NOT_DONE_PREFIX = NOT_DONE.split("{", 1)[0]          # "Just to be clear: "
_NOT_DONE_SAID = re.compile("{}[^\n]*?{}".format(*(re.escape(part) for part in NOT_DONE.split("{said}"))))
NAMED_SAID = "I haven't {verbs} anything in this reply"

# Looking things up is not work done: "I've checked the board" claims no change.
_LOOKING = ("looked|checked|read|reviewed|found|searched|seen|noticed|pulled|gone|been|had|got|heard|understood|"
            "asked|tried|confirmed|verified|explored|listed|counted|compared|considered|included|outlined|"
            "summari[sz]ed|explained|mentioned|attached")
# A passive that says how a thing is, not what was done to it: "was based on", "were meant to".
_STATES = ("based|called|named|supposed|meant|designed|intended|used|related|interested|concerned|involved|"
           "expected|required|needed|caused|limited|located|pleased|surprised|worried|confused|excited|"
           "planned|proposed|suggested|requested|recommended|allowed|linked|connected|labell?ed|titled|told|informed|"
           "refused|denied|failed|skipped")
_DONE_VERB = rf"(?!(?:{_LOOKING})\b)(?:[a-z]+ed|dm['’]d|sent|made|set|put|given|done|written|built|run|begun|" \
             rf"kept|told|taken|brought|chosen|paid|sold|cut|shut|drawn|thrown)\b"
_PASSIVE_VERB = rf"(?!(?:{_STATES})\b){_DONE_VERB}"
_ADVERBS = r"(?:(?:now|just|already|also|successfully|all)\s+)*"
_FIRST_ADVERBS = (r"(?:(?:now|just|already|also|then|successfully|correctly|finally|actually|gone ahead and|"
                  r"went ahead and)\s+)*")
# The shapes the completed-action pattern (``COMPLETED_ACTION``, below the families) reads. A match
# ends on the claim's verb where the shape has one. P256-FIX-N17-5: each shape but the first person's
# is a named group, so the gate after a read-only turn (``_own``) can tell the writer's own report
# ("Done.", "Mission launched ✅", "you'll now see it") from a third-person one ("It has been unassigned.").
_SHAPES = (
    rf"\bI(?:'ve|’ve| have)\s+{_FIRST_ADVERBS}{_DONE_VERB}"
    rf"|(?P<has_been>\b(?:has|have)\s+{_ADVERBS}been\s+{_ADVERBS}{_PASSIVE_VERB})"
    rf"|(?P<its_been>\b(?!(?:who|which|what|where|there|here|nothing|nobody|none)['’])[\w-]+(?:'s|’s|'ve|’ve)\s+"
    rf"{_ADVERBS}been\s+{_ADVERBS}{_PASSIVE_VERB})"
    rf"|(?P<past>\b(?:was|were)\s+{_ADVERBS}{_PASSIVE_VERB})"
    rf"|(?P<is_now>\b(?:it'?s|it’s|they'?re|they’re|is|are)\s+now\s+(?:(?:on|in)\s+(?:your|the)\b|running\b|live\b|"
    rf"{_DONE_VERB}))"
    rf"|(?P<tick>\b{_DONE_VERB}(?=\s*[!.]?\s*[✅✔☑]))"
    rf"|(?P<now_see>\byou(?:'ll|’ll| will| should)\s+now\s+see\b)|\byou should see (?:it|this|them)\b"
    rf"|(?P<done_opener>^\s*(?:all\s+)?(?:(?:done|sorted|set)\s*[.!,]|done\s*(?::|[—–]|-\s)))")
# P256-FIX-RVW-25: what a stative passive or "got/went" says was done to a thing ("The post is
# published.", "The post got sent."); a state of it ("is based on", "is assigned to Scout") is none.
_OUTCOMES = (r"(?:done|sorted|fixed|published|posted|scheduled|created|sent|emailed|submitted|approved|closed|"
             r"completed|finished|cancell?ed|deleted|archived|removed|saved|installed|uploaded|booked|ordered|"
             r"purchased|paid|refunded|launched|added|shared|set(?=\s+up\b))\b")
# A plan word introduces the claim right after it ("once I've sent it", "when the card has been
# approved", "as soon as the agent is installed"): that claim is not a report. Further on, it governs nothing.
_PLANNED = re.compile(r"\b(?:i'?ll|i’ll|i will|i'?m going to|i am going to|once|when|after|if|until|before|"
                      r"as soon as)"
                      r"\s+(?:[\w'’]+\s+){0,2}$", re.I)
# Not a report of this turn's work: a past time exempts its sentence ("as I've noted before," /
# "earlier": FX-007 keeps the families' back-references; "before Friday" is no past) …
_PAST = re.compile(r"\b(?:yesterday|ago|previously|earlier|last (?:week|month|night|time|turn)|"
                   r"before(?=\s*(?:[,.;:!?)]|$)))\b", re.I)
# … a simple past is history when its sentence has a past time (P256-FIX-RVW-1, F186: "Ticket #1110
# was completed at 03:04", RVW-25: "It went out this morning."); "The card was approved." alone is a
# claim (P256-FIX-RVW-20) … and so is a denial ("Nothing was done yet.", "no step was added": Auto's
# own refusal lines, "No post is scheduled") or a relative clause ("the coffees that were identified").
# RVW-25: a stative passive or "went out" after a read says what the read found ("I found that the boxes are
# posted on Monday", "the board shows the post is published"), not this turn's work.
_READ_SAYS = re.compile(rf"\b(?:{_LOOKING}|see|sees|shows?|says?)\b(?:\s+(?:that|and))?(?:\s+[\w#'’-]+){{0,6}}\s+$",
                        re.I)
_DENIED = re.compile(r"\b(?:nothing(?:\s+(?:new|else|more))?|none|nobody|no\s+one|no(?:\s+[\w'’-]+){1,4}|"
                     r"that|which|who)\s+$", re.I)
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
_HISTORY = re.compile(
    rf"\b(?:at\s+\d{{1,2}}(?:[:.]\d{{2}}\s*(?:am|pm)?|\s*(?:am|pm))|this\s+(?:morning|afternoon|evening)|"
    rf"last\s+(?:week|night)|ago|earlier|yesterday|on\s+(?:(?:mon|tues|wednes|thurs|fri|satur|sun)day|"
    rf"(?:the\s+)?\d{{1,2}}(?:st|nd|rd|th)|\d{{1,2}}\s+(?:of\s+)?{_MONTH}|{_MONTH}\s+\d{{1,2}}|"
    rf"\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}/\d{{1,2}}))\b", re.I)
# … the reply's own content only its clause (P256-FIX-RVW-6): "Here's the update: the card has
# been approved." is a claim after the colon; "I've drafted the email below" is none.
_REPLY_CONTENT = re.compile(r"\b(?:below|here(?:'s|’s| is| are)|the following)\b", re.I)
_CLAUSE_BREAK = re.compile(r"[:;—–]")
# A participle coordinated with a claim is a claim (P256-FIX-RVW-6): "I've created the task and sent it";
# so is one that continues its list after a comma (RVW-25: "I've created the ticket, emailed Sam."), not
# a state ("…, called 'Wholesale'") nor a new clause with its own subject ("…, Sam emailed").
_AND_THEN = re.compile(rf"\b(?:and|then)\s+(?:(?:then|also|just|now)\s+)?({_DONE_VERB})"
                       rf"|[,;]\s+(?:(?:and|then|also|just|now)\s+)*({_PASSIVE_VERB})", re.I)
# A phrasal claim's particle: "set up" and "turned off" are read whole when a family names them.
_PARTICLE = re.compile(r"\s+(up|off|on)\b", re.I)
# What follows the verb says it was no work (FX-007 keeps the families' two, F187 night 6): the
# owner heard ("I've noted that you're happy to…"), a read begun ("I've started reading…"), or
# (RVW-25) a slip owned ("I made a mistake in the call").
_NO_WORK_AFTER = re.compile(
    r"\s+(?:an?\s+(?:mistake|error|typo)\b|"
    r"(?:that\s+)?you(?:'re|’re| are|'d|’d| would| want| wish| have|'ve|’ve|'ll|’ll| will)\b|"
    r"to\s+(?:read|review|look|check|analy[sz]e|process|search|dig)\b|"
    r"(?:reading|reviewing|looking|checking|analy[sz]ing|processing|searching|digging|going\s+through)\b)", re.I)
# P256-FIX-N17-5 (F446): a full stop ends a sentence only before whitespace, a closing mark or the end, and
# the sentence keeps its closing marks: "8.5%", "ruling.md", "example.com" and "it.**" stay whole.
SENTENCES = re.compile(r"(?:[^.!?\n]|[.!?](?![\s*_`'\"’”)]|$))+(?:[.!?]+[*_`'\"’”)]*)?")
_MARKS = re.compile(r"[*_`#>]")
_SENT_BACK = re.compile(r"\bsent\b.*\bback\b", re.I)
# P256-FIX-RVW-30: the verbs that say an ask was raised, and the words that name the ask in their clause
# ("Approve", "an approval card", "your OK"); "card #0422" (its "#" read off) is a card, never the ask's.
_ASKED = frozenset({"raised", "requested", "sent", "submitted", "put", "queued"})
_THE_ASK = re.compile(r"\b(?:approv(?:al|e)\b|click(?:s|ing)?\b|(?-i:OK)\b|sign[- ]?off\b|cards?\b(?!\s*#?\d))", re.I)
# P256-FIX-RVW-34: a question reports nothing: one that opens on its question word ("Should I tell
# Declan it's been sent?", "How many boxes went out on Monday, October 5th?"), or a claim with no clause
# break before its "?" ("…the invoice was paid?"); "I've sent it to Declan, want me to chase?" is a claim.
_QUESTION = re.compile(r"^\s*(?:can|could|would|should|shall|will|do|does|did|is|are|was|were|has|have|had|how|"
                       r"what|when|where|why|who|which|may|might)\b[^?]*\?['\"’”)]*\s*$", re.I)
_ASKS = re.compile(r"[^:;—–,]*\?['\"’”)]*\s*$")
# … nor a has-been or was claim about a number a read of the turn named ("#0365 has been cancelled").
_REPORTED = re.compile(r"\b(?:been|was|were)\b", re.I)
_CARD_NUMBER = re.compile(r"#\s?(\d+)")
# A shape that ends on its verb ("I've sent", "has been approved", "launched ✅"); "Done.", "is now live"
# and "you should now see" have none (P256-FIX-RVW-7).
_ON_ITS_VERB = re.compile(rf"\b{_DONE_VERB}$", re.I)
_FIRST_PERSON = re.compile(r"I(?:'ve|’ve| have)?\s", re.I)
# "It went out." is a send (RVW-25); "went live", like "is now live", says only that work happened.
_GONE_OUT = re.compile(r"\bout$", re.I)
# P256-FIX-RVW-35: "Done —" or "Done:" before a claim of its own sentence ("Done — I've created the agent.")
# introduces that claim; alone ("Done — email's out to Declan.") it is the bare done claim.
_DONE_FIRST = re.compile(r"^\s*(?:all\s+)?done\b", re.I)
# The claims that say only that work was done ("Done.", "it's been done", "is now live"): the nudge's
# "done". Any other verb in no family ("I've prepared a summary") is the line's alone.
SAYS_DONE = frozenset({"", "done"})


def _stem(r: Receipt) -> str:
    return str(r.get("action") or "").lower().removeprefix("platform_")


def _composio(r: Receipt) -> bool:
    return is_slug(str(r.get("action") or ""))


def _stems(r: Receipt) -> Tuple[str, ...]:
    """What a receipt's action is read by: a platform call's name, or each word of the Composio
    action that ran (P256-FIX-RVW-5: HUBSPOT_CREATE_CONTACT is "create_", "contact_"; a send
    word is "send_"), so a write backs only the claims its own verbs say."""
    return slug_stems(str(r["action"])) if _composio(r) else (_stem(r),)


def _effect(r: Receipt) -> str:
    return str(r.get("effect") or "").lower()


def _starts(*prefixes: str) -> Backs:
    return lambda r: any(stem.startswith(prefixes) for stem in _stems(r))


def _exact(*names: str) -> Backs:
    """An exact tool name after ``_stem`` strips ``platform_`` (Composio slugs never match)."""
    wanted = frozenset(names)
    return lambda r: not _composio(r) and _stem(r) in wanted


def _has(*words: str) -> Backs:
    """A word in the call's name; in a Composio slug, a whole word ("email" is no "mail")."""
    return lambda r: any(f"{word}_" in _stems(r) if _composio(r) else word in _stem(r) for word in words)


def _says(*effects: str) -> Backs:
    return lambda r: any(effect in _effect(r) for effect in effects)


def _any(*tests: Backs) -> Backs:
    return lambda r: any(test(r) for test in tests)


_CARD_MOVES = ("update_task_status", "update_task", "send_back")


_MOVE_EFFECTS = ("moved to", "sent back", "started", "marked blocked")
# FX-007 (F261, night 8): "Task #0422 has been moved to 'cancelled'" after a move to done. A
# claim that names the column needs the move there (the receipt's effect: receipts._MOVES).
_MOVED_TO = re.compile(r"\bmoved\b.*?\bto\s+(?:the\s+)?[\"'“‘]?(done|cancell?ed|review|inbox|blocked)\b", re.I)
_WHERE: Dict[str, Backs] = {
    "done": _any(_starts("approve_"), _says("moved to done")), "cancelled": _says("moved to cancelled"),
    "canceled": _says("moved to cancelled"), "review": _says("moved to review"),
    "inbox": _says("moved to the inbox"), "blocked": _says("marked blocked")}


def _moved(r: Receipt) -> bool:
    """A card the board moved (any column, or sent back): an edit that moved nothing is no move."""
    return _stem(r) in _CARD_MOVES and any(word in _effect(r) for word in _MOVE_EFFECTS)


_MEMORY = _has("memory", "remember", "note")
# A draft post is not a send: a post is sent when it is submitted, published or posted by its channel.
_SENDS = _has("send", "publish", "mail", "tweet", "notify", "reply", "forward", "broadcast", "submit_social_post",
              "create_post", "linked_in_post")
_BACK = _any(_says("sent back"), _starts("send_back", "reject"))
# P256-FIX-RVW-6: a setting switched or set up is an update, a configure, a schedule or a create.
_SETTING = ("update_", "configure_", "set_", "pause_", "resume_", "schedule_", "create_")


def _named(*words: str) -> Backs:
    """A word anywhere in the call's name or its slug's words (GOOGLECALENDAR is a calendar)."""
    return lambda r: any(word in stem for stem in _stems(r) for word in words)


# P256-FIX-RVW-34: a write whose slug or name says event, meeting, calendar or booking schedules or books.
_CALENDAR = _named("event", "meeting", "calendar", "booking")


def _placed(*words: str) -> Backs:
    """An order, a booking or a payment: a send, or a write that names it (SHOPIFY_CREATE_ORDER)."""
    return _any(_SENDS, _has(*words))


def _connected(r: Receipt) -> bool:
    """A connect that connected (platform_connect_channel, platform_connect_app): one that only handed
    over a sign-in link connected nothing yet (PRD-286 Wave 4), so it backs no "connected"."""
    return _starts("connect_")(r) and not _says(SIGN_IN_LINK_ONLY)(r)


def _room_opened(r: Receipt) -> bool:
    """A room made this turn (PRD-312), not one its ticket already had."""
    return _starts("create_room")(r) and not _says(ROOM_THERE_SAID)(r)


def _newly_made(r: Receipt) -> bool:
    """A call that makes a thing, less a room its ticket already had (PRD-312)."""
    return _starts("create_", "generate_", "make_", "build_", "sandbox_create")(r) and not _says(ROOM_THERE_SAID)(r)


def _opens(r: Receipt) -> bool:
    """A call one of whose words is "open": e.g. ``m_<module>__open_incident`` or ``widget_open_*``, never an app's."""
    return not _composio(r) and any("open" in stem.split("_") for stem in _stems(r))


# PRD-300 (15 Dec 2026): a dashboard drafted or changed is on the person's screen, unsaved: it backs what was made of it
# ("I've added a Tasks by status bar chart", "I've changed it to a pie chart"), never "saved" (no tool saves one unasked).
_DASHBOARD_CHANGED = _starts("draft_dashboard", "compose_dashboard", "change_dashboard")
_DASHBOARD_MADE = _starts("draft_dashboard", "compose_dashboard", "show_dashboard_tile")
_SANDBOX_EXEC = _exact("sandbox_exec")


# The verb families: the claim's verb → what done write backs it. A verb in none is backed by its
# stem (``_unfamiliar``, P256-FIX-RVW-36).
FAMILIES: Tuple[Tuple[FrozenSet[str], Backs], ...] = (
    (frozenset({"created", "built", "generated"}),
     _any(_newly_made, _SANDBOX_EXEC, _DASHBOARD_MADE)),
    (frozenset({"approved", "closed", "completed", "finished"}), _any(_starts("approve_"), _says("moved to done"))),
    (frozenset({"started", "launched", "kicked", "resumed", "initiated", "triggered"}),
     _any(_starts("start_", "launch_", "execute_", "run_", "resume_", "trigger_", "approve_mission",
                  "create_mission"), _says("started"))),
    (frozenset({"sent", "emailed", "mailed", "posted", "published", "messaged", "tweeted", "forwarded",
                "notified", "submitted", "replied", "texted", "dm'd", "dmed"}), _any(_SENDS, _BACK)),
    # P256-FIX-RVW-20: a share, an invite or a refund is said only by its own write (a draft backs none).
    (frozenset({"shared"}), _any(_SENDS, _has("share", "shares", "sharing"))),
    (frozenset({"invited"}), _any(_SENDS, _has("invite", "invites", "invitation", "invitations"))),
    (frozenset({"refunded"}), _has("refund", "refunds", "payment", "payments")),
    # F363 (night 10c, FX-007 keeps it): a decision written onto the card the turn made is noted.
    (frozenset({"noted", "remembered", "stored", "memorised", "memorized"}),
     _any(_MEMORY, _starts("create_task", "update_task"))),
    (frozenset({"saved"}),
     _any(_MEMORY, _starts("create_", "generate_", "update_", "upload_", "submit_", "save_"), _SANDBOX_EXEC)),
    # P256-FIX-N17-5 (F441): a same-name upload replaces the document (F087), so it is an update; a rule stored
    # with ``replaces`` replaced the old one, so a memory backs "replaced" (never "changed": A697 holds).
    (frozenset({"updated", "changed", "renamed", "reverted", "switched", "edited", "amended", "modified",
                "adjusted", "fixed", "configured"}),
     _any(_starts("update_", "configure_", "set_", "edit_", "rename_", "patch_", "revert_", "upload_"),
          _SANDBOX_EXEC, _DASHBOARD_CHANGED)),
    (frozenset({"replaced"}),
     _any(_MEMORY, _starts("update_", "configure_", "set_", "edit_", "rename_", "patch_", "revert_", "upload_"),
          _DASHBOARD_CHANGED)),
    (frozenset({"deleted", "cancelled", "canceled", "archived", "unassigned"}),
     _any(_starts("delete_", "unassign_", "remove_", "cancel_", "archive_", "sandbox_destroy"), _says("moved to cancelled"))),
    # F379 (FX-007 keeps it): "I've removed the tasting notes from the carousel" is an edit of the post.
    (frozenset({"removed"}),
     _any(_starts("delete_", "unassign_", "remove_", "update_", "edit_", "disconnect_", "sandbox_destroy"),
          _SANDBOX_EXEC, _DASHBOARD_CHANGED)),
    (frozenset({"scheduled"}),
     _any(_starts("schedule_", "create_playbook", "create_schedule", "update_schedule"), _CALENDAR)),
    (frozenset({"assigned"}), _any(_starts("assign_"), _says("agent set", "sent back to its agent"))),
    # F222 (FX-007 keeps it): an empty copy of a marketplace playbook is a create, never an install.
    (frozenset({"installed"}), _starts("install_")),
    (frozenset({"moved"}), _any(_moved, _DASHBOARD_CHANGED)),
    # P256-FIX-RVW-6: the verbs that said only "work happened" (A697's shape) now need their own kind.
    (frozenset({"added"}), _any(_starts("add_", "assign_", "create_", "install_"), _SANDBOX_EXEC, _DASHBOARD_CHANGED)),
    (frozenset({"committed", "pushed", "staged", "branched"}), _SANDBOX_EXEC),
    (frozenset({"paused", "disabled", "enabled", "activated", "deactivated", "turned off", "turned on"}),
     _starts(*_SETTING)),
    # F337 (FX-007 keeps it): "I've set up an invoice template" over a generate_document.
    (frozenset({"set up"}), _starts(*_SETTING, "generate_")),
    (frozenset({"uploaded"}), _starts("upload_", "create_document", "save_")),
    (frozenset({"booked"}), _any(_placed("book", "booking", "bookings"), _CALENDAR)),
    (frozenset({"ordered", "purchased"}), _placed("order", "orders", "purchase", "purchases")),
    (frozenset({"paid"}), _placed("pay", "payment", "payments", "charge", "charges")),
    (frozenset({"connected"}), _any(_connected, _starts("link_", "install_", "update_"))),
    # PRD-312 US-312-02: "linked" is backed by task-linked room creation without widening "connected".
    (frozenset({"linked"}), _any(_connected, _starts("link_", "install_", "update_"), _says(ROOM_LINKED_SAID))),
    # PRD-312 US-312-02: opening a room (scoped to room sentences by _ROOM_OPENED) backs "I've opened ... room".
    (frozenset({"opened"}), _any(_room_opened, _opens)),
    # PRD-286 Wave 4: an app disconnected is said only by a disconnect (platform_disconnect_app).
    (frozenset({"disconnected"}), _starts("disconnect_")),
)
# The families' two-word verbs: a claim's particle is read with its verb only for these.
_PHRASAL = frozenset(verb for verbs, _ in FAMILIES for verb in verbs if " " in verb)
# P256-FIX-RVW-34: "made" says what it made by what follows it; the family it takes ("made the changes": none).
_MADE = "made"
# PRD-312: "opened" is a write's claim when a room is what was opened; "I've opened a ticket" after
# platform_create_task or "I've opened the report" is not restricted to this family.
_OPENED = "opened"
_ROOM_OPENED = re.compile(
    r"\bopened\s+(?:(?!(?:in|on|for|at|to|from|with|and|by|of|about)\b)[\w'’-]+\s+){0,4}room\b"
    r"(?!\s+(?:link|page|list)\b)",
    re.I,
)
_MADE_AS = (
    (re.compile(r"\bmade\s+a\s+note\b", re.I), "noted"),
    (re.compile(r"\bmade\s+(?:[\w'’-]+\s+){1,3}(?:the\s+)?(?:owner|assignee)\b", re.I), "assigned"),
    (re.compile(r"\bmade\s+an?\s+(?!(?:change|edit|update|tweak|fix|correction|adjustment|start|decision)s?\b)\w",
                re.I), "created"),
)


def _said_as(verb: str) -> str:
    """A family verb as the pattern reads it: a phrasal one's first word before its particle."""
    word, _, particle = verb.partition(" ")
    word = re.escape(word).replace("'", "['’]")
    return rf"{word}(?=\s+{particle}\b)" if particle else rf"{word}\b"


# P256-FIX-RVW-25: the families' verbs, for the shapes that read no other ("I sent the email."); a
# "<Noun> <participle>." has no auxiliary ("Rosa has ordered." is hers, "is paused" a state).
_AUXILIARY = r"(?:is|are|was|were|be|been|being|has|have|had)\b"
_DID = "(?:" + "|".join(sorted({_said_as(verb) for verbs, _ in FAMILIES for verb in verbs} | {_said_as(_MADE)},
                               reverse=True)) + ")"
# P256-FIX-RVW-35: a looking verb before the done verb ("I've reviewed and approved the card.", "I've checked
# the board and approved #0931."): the done verb, a family's, is the claim.
_LOOKED_AND = rf"(?:{_LOOKING})\b[^:;—–]*?\b(?:and|then)\s+(?:(?:then|also|just|now)\s+)?"
_NEGATED = r"(?!.*(?:\b(?:not|never|nothing|no|none|yet)\b|n['’]t\b))"
# … a line that opens on its verb, after a bullet, a tick, "Okay," ("Sent the email to Declan.", "- Cancelled
# the order", "Okay, sent it."), or on a numbered thing ("Card 0931 moved to Done."); the "#" is read off.
_LEAD = r"^\s*(?:[-•+✅✔☑]\uFE0F?\s*)?(?:(?:okay|ok|alright|great|perfect|sure|right)\s*[,!]\s*)?"
_NUMBERED = rf"(?P<numbered>(?:(?!{_AUXILIARY})[\w'’-]+\s+){{1,2}}[\w-]*\d{{3,}}[\w-]*\s+)"
# A verb that opens its line takes an object ("Sent the email", "Sent Declan the invoice."): "Scheduled for
# Monday", "Approved by Rosa", "Approved cards stay in Done" and a label ("Completed", "Renamed Operator") say a
# state; "Approved." alone is the bare shape's.
_OBJECT = (r"(?=(?:\s+(?:up|off|out|over|back))?(?:\s+(?:the|a|an|your|his|her|their|its|it|them|this|that|"
           r"these|those|him|you|everything|all)\b|\s+to\s+(?:the|your|you|him|her|them|(?-i:[A-Z]))|"
           r"\s+(?!(?:in|on|at|by|for|from|of|with|to)\b)(?-i:[A-Z])[\w'’-]*(?=\s*[.!,]|\s+\w)))")
# The ONE completed-action pattern: the shapes above and, since RVW-25, a stative passive ("The post is
# published."), "got/went/gone" ("The post got sent.", "It went out."), the first-person simple past
# ("I sent the email to Declan.") and a sentence that is only "<Noun> <participle>." ("Email sent.",
# "Posted!", not "Not sent yet.").
COMPLETED_ACTION = re.compile(
    rf"{_SHAPES}"
    rf"|(?P<state>\b(?:is|are|(?:it|that|this|everything|they)['’](?:s|re))\s+{_ADVERBS}{_OUTCOMES})"
    rf"|(?P<said>\b(?:got|went|gone)\s+{_ADVERBS}(?:{_OUTCOMES}|out\b|live\b))"
    rf"|\bI(?:'ve|’ve| have)\s+{_FIRST_ADVERBS}{_LOOKED_AND}{_DID}"
    rf"|(?P<mine>\bI\s+{_FIRST_ADVERBS}(?:{_LOOKED_AND})?{_DID})"
    rf"|(?P<bare>^\s*(?:(?P<bullet>[-•+])\s*)?{_NEGATED}"
    rf"(?:(?!{_AUXILIARY})[\w#'’-]+\s+){{0,3}}(?:{_DID}|done\b)"
    rf"(?=(?:\s+(?:up|off|on))?\s*(?:[.!]+\s*$|(?(bullet)$|(?!)))))"
    rf"|(?P<ticked>^\s*[✅✔☑]\uFE0F?\s*{_NEGATED}(?:(?!{_AUXILIARY})[\w'’-]+\s+){{0,3}}{_DID})"
    rf"|(?P<opens>{_LEAD}{_NUMBERED}?{_FIRST_ADVERBS}(?:{_LOOKED_AND})?{_DID}(?(numbered)|{_OBJECT}))", re.I)


# PRD-286 Wave 4: "I've sent you the sign-in link", "I've started the sign-in for Gmail" are true after a
# connect that handed over a sign-in link. Only when what each such verb names, up to the next "and", comma
# or clause break, is the sign-in and no mail: a link never backs "I sent the email" nor "…and sent the invoice".
# The link went to the person in the chat: "sent the sign-in link to Declan" is no link handed over ("to you" is).
_SIGN_IN_VERBS = frozenset({"sent", "given", "started", "initiated"})
_THE_SIGN_IN = re.compile(r"\b(?:sign|log)[- ]?in\b|\blogin\b|\bconnect(?:ing|ion)\b|\blink\b.*\bconnect|"
                          r"\bconnect\w*\b.*\blink\b", re.I)
_MAIL = re.compile(r"\b(?:e-?mails?|mail(?:ed)?|messages?|texts?|sms|dms?|invoices?)\b"
                   r"|\bto\s+(?!(?:you|yourself|your|connect|sign|log|finish|open|use)\b)\w", re.I)
_OBJECT_END = r"(?=\b(?:and|then)\b|[,;:—–]|$)"


def _names_the_sign_in(verb: str, sentence: str) -> bool:
    """Whether every ``verb`` in the sentence names the sign-in it handed over (``_THE_SIGN_IN``)."""
    named = [found.group(1) for found in re.finditer(rf"\b{verb}\b(.*?){_OBJECT_END}", sentence, re.I)]
    return bool(named) and all(_THE_SIGN_IN.search(said) and not _MAIL.search(said) for said in named)


def _family(verb: str, sentence: str) -> Optional[Backs]:
    """What backs a claim of ``verb``: "sent … back" is a card sent back, not a send; "moved to
    <column>" is the move to that column; a sign-in link sent or started is the link handed over."""
    if verb == "sent" and _SENT_BACK.search(sentence):
        return _any(_BACK, _moved)
    if verb in _SIGN_IN_VERBS and _names_the_sign_in(verb, sentence):
        return _any(_of(verb) or _unfamiliar(verb), _says(SIGN_IN_LINK_ONLY))
    where = _MOVED_TO.search(sentence) if verb == "moved" else None
    if where:
        return _WHERE[where.group(1).lower()]
    if verb == _MADE:
        said = next((family for pattern, family in _MADE_AS if pattern.search(sentence)), None)
        return _of(said) if said else None
    if verb == _OPENED and not _ROOM_OPENED.search(sentence):
        return None
    return kinds.document_backs(verb, sentence) or _of(verb)       # RVW-37 (F351): a document needs one made


def _of(verb: str) -> Optional[Backs]:
    """The family of ``verb``: what done write backs it, None when it is in none."""
    return next((backs for verbs, backs in FAMILIES if verb in verbs), None)


def _verb(sentence: str, said: str, end: int) -> str:
    """The claim's verb ("" for a shape with none), with its particle when a family names the
    pair ("I've set up the report" is "set up"; "kicked off" stays "kicked")."""
    found = _ON_ITS_VERB.search(said)
    if not found:
        return "sent" if _GONE_OUT.search(said) else ""
    verb = found.group(0).lower().replace("’", "'")
    particle = _PARTICLE.match(sentence, end)
    phrasal = f"{verb} {particle.group(1).lower()}" if particle else ""
    return phrasal if phrasal in _PHRASAL else verb


def _clause(sentence: str, start: int, end: int) -> str:
    """The clause of the sentence that holds sentence[start:end] (between ":", ";" or a dash)."""
    breaks = [found.end() for found in _CLAUSE_BREAK.finditer(sentence, 0, start)]
    after = _CLAUSE_BREAK.search(sentence, end)
    return sentence[(breaks[-1] if breaks else 0): (after.start() if after else len(sentence))]


def _in_reply_content(sentence: str, start: int, end: int) -> bool:
    """Whether the clause holding sentence[start:end] is the reply's own content ("below", "here's")."""
    return bool(_REPLY_CONTENT.search(_clause(sentence, start, end)))


def _asked(verb: str, sentence: str) -> bool:
    """Whether a claim of ``verb`` reports the ask for the owner's click (P256-FIX-RVW-30): a card
    raised, an approval requested, an approval card sent; never a card sent back. A claim with no verb
    of its own names the ask anywhere in its sentence (P256-FIX-N15-1: "The run is now on the board as
    a card for playbook 85")."""
    if not verb:
        return bool(_THE_ASK.search(sentence))
    if verb not in _ASKED or (verb == "sent" and _SENT_BACK.search(sentence)):
        return False
    found = re.search(rf"\b{verb}\b", sentence, re.I)
    return bool(found and _THE_ASK.search(_clause(sentence, found.start(), found.end())))


def _reported(sentence: str, start: int, end: int) -> bool:
    """Whether the claim shape at sentence[start:end] reports work: not the reply's own content,
    not the owner heard nor a read begun."""
    return not (_in_reply_content(sentence, start, end) or _NO_WORK_AFTER.match(sentence, end))


def _coordinated(sentence: str, start: int, end: int) -> List[str]:
    """The participles coordinated with a claim, up to the next claim ("…and sent it to Declan")."""
    return [_verb(sentence, found.group(found.lastindex), found.end())
            for found in _AND_THEN.finditer(sentence, start, end)
            if _reported(sentence, found.start(found.lastindex), found.end())]


def _history_or_denial(sentence: str, match: re.Match) -> bool:
    """Whether a simple past is history ("at 03:04", "this morning"); a stative passive or "went out"
    says what a read found ("I found that the boxes are posted"); or a simple past or a stative passive
    follows a denial ("Nothing was", "No post is") or a relative pronoun ("that were identified")."""
    before = sentence[: match.start()]
    past = any(match.group(shape) for shape in ("past", "said", "mine", "bare", "ticked", "opens"))
    if past and _HISTORY.search(sentence):
        return True
    if (match.group("state") or match.group("said")) and _READ_SAYS.search(before):
        return True
    return bool((past or match.group("state")) and _DENIED.search(before))


def _found_by_a_read(sentence: str, match: re.Match, read: FrozenSet[str],
                     sent_back: FrozenSet[str] = frozenset()) -> bool:
    """Whether a has-been or was claim names a number a done read of the turn named (P256-FIX-RVW-34):
    "Mission 0365 has been cancelled." after a read of #0365 is what the read found, as is "Card 0931
    moved to Done." (RVW-35). "I've cancelled 0365" is the writer's own work. P256-FIX-N17-6: so is a
    send-back the one card read shows went through (``_the_send_back_read``)."""
    said = _REPORTED.search(match.group(0)) or match.group("numbered")
    if not read or _FIRST_PERSON.match(match.group(0)) or not said:
        return False
    if any(re.search(rf"(?<!\d){re.escape(number)}(?!\d)", sentence) for number in read):
        return True
    return _the_send_back_read(sentence, read, sent_back)


def _the_send_back_read(sentence: str, read: FrozenSet[str], sent_back: FrozenSet[str]) -> bool:
    """P256-FIX-N17-6 (F445): "It was sent back to RESEARCHER with your note." after the turn read one
    card, whose read shows a send-back that went through (``sent_back``: those reads' numbers), is what
    the read found, unless it names another card."""
    if not sent_back or len(read) != 1 or not read <= sent_back or not _SENT_BACK.search(sentence):
        return False
    return {number.lstrip("0") for number in _CARD_NUMBER.findall(sentence)} <= {n.lstrip("0") for n in read}


def _counts(sentence: str, match: re.Match, first_person: bool, read: FrozenSet[str], looked_up: bool = False,
            sent_back: FrozenSet[str] = frozenset()) -> bool:
    """Whether a claim shape reports this turn's work: no plan word before it, not the reply's own
    content, nor a simple past's history, a read's finding or a denial, nor a question or what a read
    of the turn found (RVW-34; N17-6: a send-back it shows, ``sent_back``), nor a read-only report
    (P256-FIX-N15-1, ``claims_not_reports``); with ``first_person``, only the writer's own "I've <verb>"
    (P256-FIX-RVW-7) or "I <verb>" (RVW-25)."""
    if first_person and not _FIRST_PERSON.match(match.group(0)):
        return False
    if _history_or_denial(sentence, match) or _QUESTION.match(sentence) or _ASKS.match(sentence, match.end()):
        return False
    if _found_by_a_read(sentence, match, read, sent_back) or not_a_report(sentence, match, looked_up):
        return False
    return not _PLANNED.search(sentence[: match.start()]) and _reported(sentence, match.start(), match.end())


# P256-FIX-N17-5: the shapes that are the writer's own report, whoever its subject: "Done.", a tick, "you'll
# now see it", a bare or ticked participle ("Email sent.", "✅ Sent to Sam"), the first person's simple past.
_OWN_SHAPES = ("done_opener", "tick", "now_see", "bare", "ticked", "mine")
_MENU_VERB = "set up"    # "- Set up KERBSIDE CLERK as a new agent": a line opening on it offers, it reports nothing


def _own(sentence: str, match: re.Match) -> bool:
    """Whether a claim shape is the writer's own report (P256-FIX-N17-5): the first person, one of
    ``_OWN_SHAPES``, or a line that opens on its verb ("Sent the email to Declan.") unless that verb is
    "set up". A third-person shape ("It has been unassigned.", "It's now running.", "The task is done.")
    is not: after a turn that only read, it says what the read found."""
    if _FIRST_PERSON.match(match.group(0)) or any(match.group(shape) for shape in _OWN_SHAPES):
        return True
    return bool(match.group("opens")) and _verb(sentence, match.group(0), match.end()) != _MENU_VERB


def _claims_in(sentence: str, first_person: bool, read: FrozenSet[str], looked_up: bool = False,
               own_only: bool = False, sent_back: FrozenSet[str] = frozenset()) -> List[str]:
    """The verbs of the sentence's reports of work done ("" for a shape with no verb); with ``own_only``,
    only the writer's own reports (``_own``) and the participles coordinated with them."""
    if _PAST.search(sentence):
        return []
    matches = list(COMPLETED_ACTION.finditer(sentence))
    ends = [found.start() for found in matches[1:]] + [len(sentence)]
    verbs = []
    for match, upto in zip(matches, ends):
        counts = _counts(sentence, match, first_person, read, looked_up, sent_back)
        if not counts or (own_only and not _own(sentence, match)):
            continue
        verbs.append(_verb(sentence, match.group(0), match.end()))
        verbs.extend(_coordinated(sentence, match.end(), upto))
    return verbs[1:] if len(verbs) > 1 and not verbs[0] and _DONE_FIRST.match(sentence) else verbs


def own_lines(lines: Sequence[str]) -> List[bool]:
    """Which of ``lines`` are in the writer's own words: not what it quotes ("> " lines, fenced
    blocks): a draft written for the owner speaks in its writer's voice (FX-007 keeps the families' rule)."""
    own, fenced = [], False
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("```"):
            fenced = not fenced
        own.append(not fenced and not stripped.startswith(("```", ">")))
    if fenced:  # a fence never closed quotes nothing: only the "> " lines are left out
        own = [not line.lstrip().startswith(">") for line in lines]
    return own


def _own_words(text: str) -> str:
    """``text`` without what it quotes (``own_lines``)."""
    lines = text.splitlines()
    return "\n".join(line for line, own in zip(lines, own_lines(lines)) if own)


def without_marks(text: str) -> str:
    """``text`` as the claims are read in it: its markdown marks off ("**Sent**" is "Sent")."""
    return _MARKS.sub("", text)


def _sentences(answer: str) -> List[str]:
    """The sentences of the answer's own words, each as the claims read it (its marks off): split where the
    reply as written splits, marks on, as ``claim_removed`` finds them (P256-FIX-N17-5: "it.**I've sent it.**"
    is two sentences, though "it.I've sent it." would be one)."""
    return [without_marks(sentence) for sentence in SENTENCES.findall(_own_words(answer or ""))]


def claims(answer: str, first_person: bool = False, read: FrozenSet[str] = frozenset(),
           looked_up: bool = False, own_only: bool = False,
           sent_back: FrozenSet[str] = frozenset()) -> List[Tuple[str, str]]:
    """Each report of work done in the writer's own words: (its verb, its sentence); with
    ``first_person``, only its "I've <verb>" claims; ``read``: the numbers the turn's reads named;
    ``looked_up``: the turn looked something up and wrote nothing (N15-1: a stative passive is a finding);
    ``own_only``: only the writer's own reports, not a third-person shape (P256-FIX-N17-5, ``_own``);
    ``sent_back``: the numbers of the reads that show a send-back that went through (P256-FIX-N17-6)."""
    return [(verb, sentence) for sentence in _sentences(answer)
            for verb in _claims_in(sentence, first_person, read, looked_up, own_only, sent_back)]


def numbers_read(reads: Sequence[Receipt]) -> FrozenSet[str]:
    """The numbers the done reads' subjects name ("#0365" is "0365"), P256-FIX-RVW-34."""
    return frozenset(number for r in reads for number in _CARD_NUMBER.findall(str(r.get("subject") or "")))


def claims_work_done(answer: str) -> bool:
    """Whether the answer reports, in the first person or as an outcome, work as done (or, RVW-37, says
    each step waits, the team knows, or ends announcing work now)."""
    return bool(claims(answer) or _said(answer, first_person=False))


def _said(answer: str, first_person: bool, waiting: bool = False) -> List[Tuple[str, Backs]]:
    """P256-FIX-RVW-37: the answer's claims no verb's family reads, each with what backs it (``_said_where``)."""
    return [(label, backs) for label, backs, _sentence in _said_where(answer, first_person, waiting)]


def _said_where(answer: str, first_person: bool, waiting: bool = False) -> List[Tuple[str, Backs, str]]:
    """P256-FIX-RVW-37: the answer's claims no verb's family reads, each with what backs it and its sentence:
    that each step waits (F308) or the team knows (F324), Auto's own (not an agent's run, ``first_person``),
    and the work its last sentence announces now (F261-A: "I will now send …" is "sent", a send's family),
    unless a write of the turn waits for the owner's click (``waiting``: the send waits on its card, RVW-30)."""
    sentences = [found for found in _sentences(answer) if found.strip() and not _PAST.search(found)]
    said = [] if first_person else [(*claim, sentence) for sentence in sentences for claim in kinds.said_in(sentence)]
    last = sentences[-1] if sentences else ""
    verb = next((verb for verb in kinds.promised_now(last) if _of(verb)), None)
    return [*said, (verb, _family(verb, last), last)] if verb and not waiting else said


def promised_unbacked(answer: str, done_writes: Sequence[Receipt], waiting: bool = False) -> Optional[str]:
    """F261-A: the family verb the answer's last sentence announces now ("I will now send …": "sent") when
    no done write of that family backs it and no write waits for the owner's click, else None."""
    promised = [(verb, backs) for verb, backs in _said(answer, True, waiting) if verb not in kinds.OWN_SAID]
    return next((verb for verb, backs in promised if not any(backs(r) for r in done_writes)), None)


def unbacked_claims(answer: str, done_writes: Sequence[Receipt], first_person: bool = False,
                    waiting: bool = False, reads: Sequence[Receipt] = (),
                    kinds_too: bool = True) -> List[Tuple[str, bool]]:
    """The answer's claims no done write backs: (the verb, whether its family is known). A
    claim of a known family needs a done write of that family (a Composio action's by the
    words of its slug); any other one its stem names, or any done write for a claim that says
    only that work happened (P256-FIX-RVW-36). With ``waiting`` (the turn raised a card
    for the owner's click), a claim that reports that ask is backed by it (P256-FIX-RVW-30); a
    has-been or was claim about a number one of the turn's done ``reads`` names is none (RVW-34). RVW-37
    (``kinds_too``): the steps, the team and a promise of work now, too (a customer draft's are its writer's)."""
    return [(verb, known) for verb, known, _sentence in unbacked_where(answer, done_writes, first_person, waiting,
                                                                       reads, kinds_too)]


def unbacked_where(answer: str, done_writes: Sequence[Receipt], first_person: bool = False, waiting: bool = False,
                   reads: Sequence[Receipt] = (), kinds_too: bool = True,
                   raised: Optional[bool] = None, own_only: bool = False,
                   found_sent_back: FrozenSet[str] = frozenset()) -> List[Tuple[str, bool, str]]:
    """``unbacked_claims``, each with the sentence that makes it, as ``claims`` reads it (its marks
    off): P256-FIX-N15-1 takes that sentence out of the reply. A turn that wrote nothing and read
    Auto's own record reports that record: no claim (N15-1). P256-FIX-N17-3 (F439): a claim of the
    ask is backed only by a card this turn ``raised`` (None: as ``waiting``); over a card met again
    from an earlier turn, "I've raised a fresh run card" is unbacked. P256-FIX-N17-5: ``own_only``
    reads only the writer's own reports (the RVW-37 claims count as its own). P256-FIX-N17-6: on a turn
    that wrote nothing and raised no card, a send-back the one card read shows (``found_sent_back``) is found."""
    wrote = bool(done_writes) or waiting
    if not wrote and recalled(reads):
        return []
    raised = waiting if raised is None else raised
    unbacked = []
    looked_up = not wrote and looked_something_up(reads)
    sent_back = frozenset() if wrote else found_sent_back
    for verb, sentence in claims(answer, first_person, numbers_read(reads), looked_up, own_only, sent_back):
        if (raised or waiting) and _asked(verb, sentence):
            if not raised:
                unbacked.append((verb, True, sentence))
            continue
        backs = _family(verb, sentence)
        if not any((backs or _unfamiliar(verb))(r) for r in done_writes):
            unbacked.append((verb, backs is not None, sentence))
    said = _said_where(answer, first_person, waiting) if kinds_too else []
    return [*unbacked, *((label, True, sentence) for label, backs, sentence in said
                         if not any(backs(r) for r in done_writes))]


# P256-FIX-RVW-36: a verb in no family is backed by a done write a word of whose name starts with the
# verb's stem ("rejected" by reject_mission, "stopped" by stop_…, "escalated" by escalate_…) or with one of
# the words its write goes by here; a claim that says only that work happened by any done write.
_GOES_BY: Dict[str, Tuple[str, ...]] = {
    "reassign": ("assign",), "charg": ("pay",), "turn": ("reject", "decline"),
    "put": ("create", "add", "assign", "move", "update"), "mark": ("approve", "update", "move"),
    "draft": ("create", "generate", "write", "save"), "fil": ("create",),
    "kept": ("memory", "remember", "note", "store", "save")}
_DOUBLED = re.compile(r"([bdgmnprt])\1$")       # "stopped" is stop, "planned" plan
_STEM_CHARS = 3


def _verb_stems(verb: str) -> Tuple[str, ...]:
    """What a write's name begins with when it backs ``verb``: its stem ("revoked" is "revok") and the
    words its write goes by (``_GOES_BY``); none for a stem too short to tell ("used")."""
    word = verb.lower()
    stem = _DOUBLED.sub(r"\1", word[:-3] if word.endswith("ied") else word[:-2] if word.endswith("ed") else word)
    return (stem, *_GOES_BY.get(stem, ())) if len(stem) >= _STEM_CHARS else _GOES_BY.get(stem, ())


def _name_words(r: Receipt) -> List[str]:
    """The words of the call's name (a Composio slug's after its toolkit): reject_mission is reject, mission."""
    words = str(r.get("action") or "").lower().removeprefix("platform_").split("_")
    return words[1:] if _composio(r) else words


def _unfamiliar(verb: str) -> Backs:
    """What backs a claim of ``verb``, a verb in no family: any done write when it says only that work
    happened ("Done.", "is now live", "I've made the changes"), else one its stem names (RVW-36)."""
    if verb in SAYS_DONE or verb == _MADE:
        return lambda r: True
    stems = _verb_stems(verb)
    return lambda r: any(word.startswith(stems) for word in _name_words(r) if word)


def _listed(verbs: Sequence[str]) -> str:
    return verbs[0] if len(verbs) == 1 else f"{', '.join(verbs[:-1])} or {verbs[-1]}"


def not_said(named: Sequence[str]) -> str:
    """What the line says was not done: the verbs named, then each RVW-37 claim in its own words."""
    verbs = [verb for verb in named if verb not in kinds.OWN_SAID]
    own = [kinds.OWN_SAID[verb] for verb in named if verb in kinds.OWN_SAID]
    return "; ".join([NAMED_SAID.format(verbs=_listed(verbs))] + own if verbs else own)


def is_not_done_line(line: str) -> bool:
    """Whether a line (or a sentence) is the not-done line (plain or naming its claim)."""
    return line.startswith(NOT_DONE_PREFIX)


def says_not_done(text: str) -> bool:
    """Whether ``text`` carries the not-done line, opening to close ("Just to be clear: … Ask me again if
    you want it done."): where a claim was taken out, the line is in its place (P256-FIX-N15-1). Another
    line that opens the same way (an id that does not exist) is not it."""
    return _NOT_DONE_SAID.search(text or "") is not None


__all__ = ["COMPLETED_ACTION", "FAMILIES", "NOT_DONE_PREFIX", "SAYS_DONE", "SENTENCES", "claims", "claims_work_done",
           "is_not_done_line", "not_said", "numbers_read", "own_lines", "promised_unbacked",
           "says_not_done", "unbacked_claims", "unbacked_where", "without_marks"]
