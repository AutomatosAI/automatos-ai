"""F198 — a redo carries every correction on the ticket, and the draft it corrects.

Night 6 (#1120, rounds 1-4): "each Reject only carries my latest note: round 1
had the voice and no café, round 2 the café and no voice, round 3 the voice and
no café again"; and a later redo wiped a correct total (#1152). A Reject
overwrote the ticket's one review_feedback field, the claim consumed it, and the
rejected draft was wiped, so every redo started over from the brief with only
the newest note.

A Reject now records its note in ``planning_data.owner_corrections`` and the
draft it sends back in ``previous_runs`` (api.board_tasks.reject_task). Both
claim paths (the dispatcher's, the CLI host's ``_ticket_prompt``) fold in
``redo_block``: that draft and every correction, oldest first, and the ask to
correct the draft rather than redo it.

PRD-252 R2: the redo leads with the owner's words. The note that sent this
attempt back opens the block, word for word, before the draft it corrects; it was
the last line of a list under the draft.

F249 (night 7): a Reject's lesson stayed on the ticket it was written on. "Just the
email" went to the Support Agent three times (#0155, #0158, #0171), and "leave off
Perfect!" three times (#0141, #0152, #0161). ``redo_block`` now also carries the
owner's recent corrections to the ticket's agent on its other tickets, newest
first and each once, into every run of that agent's tickets. Both claim paths
read it. The ticket's own corrections stay in its redo part.

F249 (night 7b), partly fixed: the Analyst carried its note, but the Content Creator
slipped on #0199 and the newsletter helper on #0200. Two of the owner's lessons never
reached the agent: the ones written in an Approve note ("Next time put the working on
the card", "next time count"), and every lesson for a mission step or a playbook step,
whose prompts the coordinator and the playbook runner build without this block. An
Approve note that says what to do next time is a lesson now (``agent_lessons``), and
``lessons_block`` gives the same block to the mission's and the playbook's steps
(services/step_lessons.py).

F249 (night 8), still partly open: playbook 102 ignored the owner's standing note on
three runs running (#0440 by Auto, #0441 and #0455 from the board: £21 a kilo for
£19.50, "Hi <full name>", "usually take", "Gerard & the Harbourline Crew"). A run's card
belongs to its first step's agent, so the playbook's notes were only that agent's five
newest lessons, shared with all its other cards, and "Every run of this playbook like
this" did not count as a lesson. A playbook's own standing notes now come from its last
runs' cards (``playbook_lessons``), an Approve note that says how every run should be is
a lesson, and every block of notes says that a note's figures belong to the card it was
written on: #0271 charged card fees on the Rwanda's £10.75 for an £11.25 coffee, and
#0273 answered "12 kg" from the owner's approval of #0265, a different coffee.

Each note goes where it was meant: an agent's lessons come from its own cards, never
from a playbook run's card (playbook 102's prices and sign-off had become the Analyst's
"corrections" on its margin cards); a playbook's notes go to its runs only. A playbook
card's or a mission step's redo no longer carries the agent's lessons in its redo
words, because its steps carry them already. A mission step is told that its text is
the planner's, so the owner's notes win over it (``MISSION_STEP_ASK``).

F315 (night 9): #1849, a general delivery question, re-ran as a letter "Hi Rosa": the
Support Agent's lessons carried #1871's correction "Start 'Hi Rosa,' and sign off …".
A lesson is a rule, never another card's content: a correction that names what is
particular to its own card (a name in that card's title or brief this card doesn't
share) stays with that card (``services/lesson_scope.py``), and every block of lessons
says that a note about another kind of work never changes what this card asks for.

F318 (night 9b): the notes still travelled as the owner's words about the card being
run: "I found the September margin sheet which the owner mentioned in their corrections"
(#0088), "the 'September margin sheet' you mentioned" (#0097), "£2.87 per bag (not per
kg, as you corrected)" (#1977), "mentioned in your corrections" (#1991). Every send-back
note was a lesson, and the block was headed "The owner's corrections to your recent
work". Now only a standing lesson is carried (``services/lesson_scope.is_standing``: a
note the owner said holds in general, or one about the work's form); a note about one
card's facts stays on that card. The block is headed as the owner's rules, and says that
none of it was said about this card, so the answer never credits the owner with it.

P256-FIX-N17-6 (night 17, F445): "Did that one go through?" read #1745 with platform_get_task, saw it
back in Review with an answer, and said "No, it hasn't gone through … no send-back", offering to send it
back again: the read named nothing of the send-back, which lives here (``previous_runs``,
``owner_corrections``), and the redo had blanked its times. On the owner's own chat a read of the card
now carries ``send_back_seen``: the send-backs since the brief was agreed (when, by whom, the notes), the
newest send-back asked for on it and its approval, and one line (``send_back_said``) that says whether it
went through and what the card shows now.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Tuple

# keep_previous_run's reason for a Reject: the run whose draft a redo corrects.
SENT_BACK = "sent back"
# keep_previous_run's reason for Run now (api.board_tasks._start_now).
RUN_NOW = "run now"
# The review_feedback a Reject without a note leaves, so the redo still knows it
# is a redo (and still carries the earlier corrections and the draft).
SENT_BACK_WITHOUT_A_NOTE = "The owner sent it back without a note."
# A ticket sent back more often than this keeps its newest corrections.
MAX_CORRECTIONS_KEPT = 20
# What opens a redo whose owner said what is wrong (PRD-252 R2).
OWNER_WORDS_LEAD = "The owner sent it back with these words:"
# PRD-252 R2 (Discuss): a discussion ends with a brief the owner agreed, which
# "Update ticket and re-queue" writes onto the ticket (api.board_tasks.rebrief_task).
REBRIEFED = "re-briefed in a discussion"
BRIEF_AGREED = ("The owner agreed a new brief in a discussion; it is now this ticket's description. "
                "Work from it.")
# What a re-briefed ticket's next run is told. The drafts and notes before the
# agreed brief are what the discussion settled, so none of them is carried.
AGREED_BRIEF_BLOCK = ("## Redo: the owner agreed a new brief\n"
                      "The owner talked this ticket through and agreed the brief above. It replaces "
                      "the earlier brief, drafts and notes: work from it as written.")
MAX_BRIEF_CHARS = 8000
PREVIOUS_BRIEFS_KEPT = 5
# After this many Rejects the review panel suggests talking it through (Discuss).
DISCUSS_AFTER_REJECTS = 3
# F249: the agent's most recent distinct corrections on its other tickets, read from
# its last tickets that carry any; each is cut to a line's length.
STANDING_KEPT = 5
STANDING_TICKETS_READ = 30
STANDING_NOTE_CHARS = 300
# F318 (night 9b): headed as the owner's rules, not "corrections", which agents quoted back as "as you corrected".
STANDING_HEADING = "## How the owner wants your work done"
STANDING_ASK = ("Rules the owner gave on your other cards, about how work should be done; newest first. Follow each "
                "one here too, unless this brief says otherwise.")
# F318: none of it was said on this card (#0088, #0097, #1977, #1986, #1989, #1991).
NOT_SAID_HERE = ("None of these was said about this card: follow them without mentioning them, and never tell the "
                 "owner they said, noted, asked or corrected anything here (no \"as you corrected\", \"as you noted\", "
                 "\"your corrections\" or \"your previous feedback\").")
# F249 (night 7b): an Approve note that says what to do next time is a lesson too.
# F249 (night 8): and one that says how every run should be: "Every run of this playbook like this",
# "That is how every cafe email should look", "That is how I want it every time". "I like this" is praise.
NEXT_TIME = re.compile(r"\b(?:next time|from now on|in (?:the )?future|going forward|keep doing|always|never|"
                       r"don'?t|do not|no more|stop|every (?:run|time)|that(?:'s|’s| is) how every)\b"
                       r"|(?<!\bi )(?<!\bwe )(?<!\breally )\blike this\b", re.IGNORECASE)
# F249 (night 8): what every block of notes says about the figures in them (#0271, #0273).
FIGURES_STAY = ("Numbers, names and dates in these notes belong to the card they were written on: follow the rule "
                "a note makes, and never copy its figure, name or date into this card unless the note says it holds "
                "for every card (a price on the owner's list).")
# F249 (night 8): a playbook's own standing notes, read from its last runs' cards.
PLAYBOOK_NOTES_KEPT = 8
PLAYBOOK_HEADING = "## Standing notes for this playbook"
# F249 (night 8): a mission step's brief is the planner's words, not the owner's: the Analyst's
# "just the table" broke on six mission steps (#0352.1, #0374.1, #0383.1, #0394.1, …).
MISSION_STEP_ASK = ("Rules the owner gave on your other cards, about how work should be done; newest first. "
                    "This step's text was written by the mission's planner, not the owner: where a "
                    "note and the step's text differ (the layout, what goes before or after the answer, the words), "
                    "follow the note. Only the mission's goal, in the owner's own words, can say otherwise.")
# F315 (night 9): #1849, a question, became a letter because a lesson was about one.
KIND_STAYS = ("A note written on a different kind of work (a reply to a customer, a letter, a post) applies only to "
              "that kind of work: it never changes what this card asks for.")
PLAYBOOK_ASK = ("On earlier runs of this playbook the owner sent the work back with these notes, or said how every "
                "run should be; newest first. Follow each one on this run too, whoever started it, over the step's "
                "own wording where they differ.")


# F309 (night 9): a card with an answer given to another agent runs again with that agent
# (modules/tools/discovery/handlers_board_task_assign.py), and its run is told so, never
# that its draft was sent back: #1859 sat in Review with the Analyst's answer.
GIVEN_WHY = "given to another agent"
GIVEN_TO_YOU = "The owner gave this card to you after another agent had answered it."
GIVEN_BLOCK = ("## This card was given to you\n"
               "The owner gave this card to you after another agent had answered it; that answer is kept in the "
               "card's history. Answer the brief yourself, from the start.")
GIVEN_CORRECTIONS = "The owner's corrections on this card, oldest first. All of them still apply:"

# P256-FIX-N17-6 (F445): what a read of the card on the owner's own chat says of its send-backs.
SENT_BACK_NOTES_SHOWN = 3
SEND_BACK_ASKS_READ = 20
SEND_BACK_ACTIONS = ("platform_update_task_status", "platform_update_task")
NUMBER_MARK = "#"
USER_REF = "user:"
BY_YOU, BY_YOUR_TEAM, BY_AN_AGENT = "you", "a member of your team", "an agent"
ASK_WAITING = "waiting"     # an ask whose card has no click yet (my_actions_clicks.decision_of: None)
ASSIGNED, IN_PROGRESS, FAILED = "assigned", "in_progress", "failed"
ANSWERED = ("review", "done")
STATUS_SAID = {"review": "in Review", "done": "Done", "inbox": "in the Inbox"}
ITS_AGENT = "its agent"
WAITS_FOR_YOU = "A send-back asked for {at} is still waiting for your click."
LAST_SENT_BACK = " The card was last sent back {at}."
ASK_SAID = {"approved": "You approved the send-back asked {at}, but no send-back is on the card after it.",
            "declined": "The send-back asked {at} was declined; nothing changed.",
            "lapsed": "The send-back asked {at} lapsed with no click; nothing changed."}
NEVER_SENT_BACK = "No send-back is on the card."
WENT_THROUGH = "The send-back by {by} {at} went through."
REDO_WAITS = "Its redo waits for {agent}."
REDO_RUNNING = "Its redo is running."
REDO_SHOWN = "The result shown is the redo's, finished {at}."
REDO_FAILED = "The redo failed and left no answer."
DRAFT_KEPT = " The last draft is the one that was sent back."
NOW_STATUS = "It is now {status}."


def with_correction(planning_data: Any, note: str, *, by: str, at: str) -> Dict[str, Any]:
    """``planning_data`` with ``note`` added to the ticket's corrections (rebuilt,
    never mutated in place). Clears any prior room_handoff since the brief was changed."""
    from services.key_work_marks import worded_by_the_actor

    data = {k: v for k, v in (planning_data or {}).items() if k != "room_handoff"} if isinstance(planning_data, dict) else {}
    corrections = list(data.get("owner_corrections") or [])
    corrections.append({"note": note, "by": by, "at": at})
    data["owner_corrections"] = corrections[-MAX_CORRECTIONS_KEPT:]
    return worded_by_the_actor(data, by)  # PRD-300: its next run reads the note (services.key_work_marks)


def with_new_brief(planning_data: Any, old_description: Optional[str], *, by: str, at: str) -> Dict[str, Any]:
    """``planning_data`` with the brief being replaced kept in ``previous_briefs``
    (rebuilt, never mutated in place), so a re-brief loses nothing. Clears any prior room_handoff."""
    from services.key_work_marks import worded_by_the_actor

    data = {k: v for k, v in (planning_data or {}).items() if k != "room_handoff"} if isinstance(planning_data, dict) else {}
    briefs = list(data.get("previous_briefs") or [])
    briefs.append({"description": old_description or "", "by": by, "at": at})
    data["previous_briefs"] = briefs[-PREVIOUS_BRIEFS_KEPT:]
    return worded_by_the_actor(data, by)


def times_sent_back(task: Any) -> int:
    """How many times the owner sent this ticket back with Reject since its brief
    was last agreed in Discuss. From DISCUSS_AFTER_REJECTS on, the review panel
    suggests Discuss (D3)."""
    data = getattr(task, "planning_data", None) or {}
    since = _brief_agreed_at(data)
    return sum(1 for run in data.get("previous_runs") or []
               if isinstance(run, dict) and run.get("why") == SENT_BACK and _after(run.get("at"), since))


def _parsed(at: Any) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(at) if isinstance(at, str) else None
    except ValueError:
        return None


def _after(at: Any, since: Optional[datetime]) -> bool:
    if since is None:
        return True
    when = _parsed(at)
    return when is not None and when > since


def redo_block(task: Any) -> Optional[str]:
    """What a run is told of the owner's corrections. On a redo: the draft that was
    sent back and every correction on the ticket, oldest first. On any run: the
    owner's recent corrections to its agent on its other tickets (F249). None when
    there is neither."""
    parts = [_redo(task), standing_corrections(task)]
    return "\n\n".join(part for part in parts if part) or None


def _redo(task: Any) -> Optional[str]:
    """The redo part: None when this run is not a redo (no review_feedback waiting
    to be consumed)."""
    latest = getattr(task, "review_feedback", None)
    if not latest:
        return None
    if latest == BRIEF_AGREED:
        return AGREED_BRIEF_BLOCK
    data = task.planning_data if isinstance(getattr(task, "planning_data", None), dict) else {}
    since = _brief_agreed_at(data)   # PRD-252 R2: what came before an agreed brief is settled
    notes = _corrections(data, since)
    if latest == GIVEN_TO_YOU:
        return _given_block(notes)
    if latest != SENT_BACK_WITHOUT_A_NOTE and (not notes or notes[-1] != latest):
        notes.append(latest)  # a note set another way (the PATCH, a stop) applies to this run too
    draft = _sent_back_draft(data, since)
    lines = ["## Redo: your last attempt was sent back"]
    if latest != SENT_BACK_WITHOUT_A_NOTE:
        lines += [OWNER_WORDS_LEAD, latest, ""]
    if draft:
        lines += ["Your last attempt:", draft, ""]
    if notes:
        lines.append("Every correction on this ticket, oldest first. All of them still apply:")
        lines += [f"{n}. {note}" for n, note in enumerate(notes, 1)]
    if latest == SENT_BACK_WITHOUT_A_NOTE:
        lines.append("This time it came back without a new note." if notes else SENT_BACK_WITHOUT_A_NOTE)
    lines.append("Start from your last attempt: apply every correction and keep everything else as it was."
                 if draft else "Apply every correction.")
    return "\n".join(lines)


def _given_block(notes: List[str]) -> str:
    """What the run of a card given to a new agent is told (F309): that it is theirs now,
    and the owner's corrections on it, which still hold."""
    lines = [GIVEN_BLOCK]
    if notes:
        lines += [GIVEN_CORRECTIONS, *(f"{n}. {note}" for n, note in enumerate(notes, 1))]
    return "\n".join(lines)


def kept_draft(task: Any) -> Optional[str]:
    """F243: the draft a failed redo leaves on the card's face. A redo starts clean
    (F190: the last run goes on record and off the card), so when it failed (#0171
    and #0174 ran out of credit) the draft the owner had been correcting was only
    in the card's history. While the failed run has no result of its own, this is
    the latest run's that had one."""
    if getattr(task, "status", None) != "failed" or getattr(task, "result", None):
        return None
    data = task.planning_data if isinstance(getattr(task, "planning_data", None), dict) else {}
    for run in reversed(data.get("previous_runs") or []):
        if isinstance(run, dict) and run.get("result"):
            return run["result"]
    return None


def redo_again(task: Any) -> Optional[str]:
    """F294 (night 8, #0273): Run now on a redo that failed before it answered runs
    that redo again, with the owner's words. The claim had consumed the Reject's note
    (``review_feedback``), the redo failed ("Empty response from LLM"), and Run now
    started from the brief alone: "0 kg" again, the reason gone. When the run that Run
    now replaces was a redo that left no answer (and any Run now since failed the same
    way), the newest correction goes back on the card, so the next claim folds in the
    redo block: the draft that was sent back and every correction. Returns it, or None."""
    if getattr(task, "status", None) != "failed" or getattr(task, "result", None) \
            or getattr(task, "review_feedback", None):
        return None
    data = task.planning_data if isinstance(getattr(task, "planning_data", None), dict) else {}
    if not _last_was_a_redo(data):
        return None
    notes = _corrections(data, _brief_agreed_at(data))
    task.review_feedback = notes[-1] if notes else SENT_BACK_WITHOUT_A_NOTE
    return task.review_feedback


def _last_was_a_redo(data: Dict[str, Any]) -> bool:
    """Whether the newest run on record was sent back, past any Run now that failed
    with no answer since."""
    for run in reversed(data.get("previous_runs") or []):
        if not isinstance(run, dict):
            continue
        if run.get("why") == SENT_BACK:
            return True
        if run.get("why") != RUN_NOW or run.get("status") != "failed" or run.get("result"):
            return False
    return False


def _brief_agreed_at(data: Dict[str, Any]) -> Optional[datetime]:
    """When the ticket's brief was last agreed in a discussion; None if never."""
    briefs = [b for b in data.get("previous_briefs") or [] if isinstance(b, dict)]
    return _parsed(briefs[-1].get("at")) if briefs else None


def _corrections(data: Dict[str, Any], since: Optional[datetime] = None) -> List[str]:
    return [c["note"] for c in data.get("owner_corrections") or []
            if isinstance(c, dict) and c.get("note") and _after(c.get("at"), since)]


def owner_corrections(task: Any) -> List[str]:
    """The owner's own corrections on THIS ticket since its brief was agreed, and the note
    waiting to be consumed (P256-FIX-N17-9, F448: the text that may name a card). Never the
    standing rules from other cards, the draft, or a note the platform wrote."""
    data = task.planning_data if isinstance(getattr(task, "planning_data", None), dict) else {}
    notes = _corrections(data, _brief_agreed_at(data))
    latest = getattr(task, "review_feedback", None)
    platform_notes = (SENT_BACK_WITHOUT_A_NOTE, BRIEF_AGREED, GIVEN_TO_YOU)
    if latest and latest not in platform_notes and latest not in notes:
        return [*notes, latest]
    return notes


def _sent_back_draft(data: Dict[str, Any], since: Optional[datetime] = None) -> Optional[str]:
    for run in reversed(data.get("previous_runs") or []):
        if isinstance(run, dict) and run.get("why") == SENT_BACK and _after(run.get("at"), since):
            return run.get("result") or None
    return None


def standing_corrections(task: Any) -> Optional[str]:
    """The owner's notes on this ticket's agent's other tickets, newest first and
    each once: what one Reject taught applies to the agent's next card. None for a
    playbook's card and a mission's step: their redo goes to steps whose prompts
    carry the lessons already (services/step_lessons.py), so they were given twice.

    The claim's record of who wrote them goes on the ticket, replacing the last claim's (``services.lesson_record``):
    the writers of exactly these notes, none for a card given none."""
    from services.lesson_record import with_writers

    block, writers = None, frozenset()
    if not _runs_its_own_lessons(task):
        words = " ".join(str(getattr(task, f, None) or "") for f in ("title", "description", "raw_prompt"))
        block, writers = lessons_block_given(
            _session_of(task), getattr(task, "workspace_id", None), getattr(task, "assigned_agent_id", None),
            but_not=getattr(task, "id", None), for_text=words)
    task.planning_data = with_writers(getattr(task, "planning_data", None), writers)
    return block


def _runs_its_own_lessons(task: Any) -> bool:
    """A playbook run's own card, or a mission's step (not a session's ticket)."""
    from services.run_cancel import MISSION_STEP, is_playbook_card

    return is_playbook_card(task) or getattr(task, "source_type", None) == MISSION_STEP


def lessons_block(db: Any, workspace_id: Any, agent_id: Any, *, but_not: Any = None,
                  besides: Iterable[str] = (), ask: str = STANDING_ASK, for_text: str = "") -> Optional[str]:
    """The block a run of ``agent_id``'s work is given: its lessons, newest first, but
    those already given in ``besides``; None without. ``ask`` says how they weigh
    against the brief (a mission step's is the planner's: MISSION_STEP_ASK).
    ``for_text``: the words of the work being run, which a card's own names must share
    for its notes to come along (F315)."""
    return lessons_block_given(db, workspace_id, agent_id, but_not=but_not, besides=besides, ask=ask,
                               for_text=for_text)[0]


def lessons_block_given(db: Any, workspace_id: Any, agent_id: Any, *, but_not: Any = None,
                        besides: Iterable[str] = (), ask: str = STANDING_ASK,
                        for_text: str = "") -> Tuple[Optional[str], FrozenSet[str]]:
    """``lessons_block``, and who wrote the notes it gives (``Given.writers``)."""
    given = agent_lessons_given(db, workspace_id, agent_id, but_not=but_not, besides=besides, for_text=for_text)
    if not given.notes:
        return None, frozenset()
    return "\n".join([STANDING_HEADING, f"{ask} {NOT_SAID_HERE} {KIND_STAYS} {FIGURES_STAY}",
                       *(f"- {note}" for note in given.notes)]), given.writers


def agent_lessons(db: Any, workspace_id: Any, agent_id: Any, *, but_not: Any = None,
                  besides: Iterable[str] = (), for_text: str = "") -> List[str]:
    """The owner's lessons for an agent from its recent cards (but ``but_not``), newest
    first and each once: the notes they sent its work back with, and the Approve notes
    that say what to do next time (F249). A note in ``besides`` is left for the block
    that already gives it. A playbook run's own card is not the agent's: its notes are
    the playbook's (``playbook_lessons``), given only to that playbook's runs. A note that
    names what is particular to its own card, and not to ``for_text``, is that card's
    (F315: "Start 'Hi Rosa,'" from #1871 turned #1849 into a letter)."""
    return list(agent_lessons_given(db, workspace_id, agent_id, but_not=but_not, besides=besides,
                                    for_text=for_text).notes)


def agent_lessons_given(db: Any, workspace_id: Any, agent_id: Any, *, but_not: Any = None,
                        besides: Iterable[str] = (), for_text: str = "") -> "Given":
    """``agent_lessons``, and who wrote them."""
    if not agent_id or db is None or workspace_id is None:
        return NOTHING_GIVEN
    return _newest_lessons(agent_cards(db, workspace_id, agent_id), but_not, STANDING_KEPT, besides,
                           for_text=for_text or "")


def agent_cards(db: Any, workspace_id: Any, agent_id: Any) -> Any:
    """The query of the cards an agent's lessons are read from: its own, but a playbook run's own card."""
    from sqlalchemy import or_

    from core.models.core import BoardTask
    from services.run_cancel import PLAYBOOK_CARD, PLAYBOOK_STEP_PREFIX

    return db.query(BoardTask.planning_data, BoardTask.runtime_ref, BoardTask.title, BoardTask.description).filter(
        BoardTask.workspace_id == workspace_id, BoardTask.assigned_agent_id == agent_id,
        or_(BoardTask.source_type != PLAYBOOK_CARD, BoardTask.source_id.like(f"{PLAYBOOK_STEP_PREFIX}%")))


def playbook_cards(db: Any, workspace_id: Any, playbook_id: Any) -> Any:
    """The query of the cards a playbook's standing notes are read from: its runs' own cards."""
    from core.models.core import BoardTask
    from services.run_cancel import PLAYBOOK_CARD

    return db.query(BoardTask.planning_data, BoardTask.runtime_ref).filter(
        BoardTask.workspace_id == workspace_id, BoardTask.source_type == PLAYBOOK_CARD,
        BoardTask.planning_data["recipe_id"].astext == str(playbook_id))


def playbook_lessons(db: Any, workspace_id: Any, playbook_id: Any, *, but_not: Any = None) -> List[str]:
    """The owner's standing notes for a playbook from its last runs' cards (but
    ``but_not``), newest first and each once: the notes they sent a run back with, and
    the Approve notes that say how every run should be (F249, night 8). A run's card
    carries its playbook's id (services/board_task_bridge.create_recipe_board_task)."""
    return list(playbook_lessons_given(db, workspace_id, playbook_id, but_not=but_not).notes)


def playbook_lessons_given(db: Any, workspace_id: Any, playbook_id: Any, *, but_not: Any = None) -> "Given":
    """``playbook_lessons``, and who wrote them."""
    if playbook_id is None or db is None or workspace_id is None:
        return NOTHING_GIVEN
    return _newest_lessons(playbook_cards(db, workspace_id, playbook_id), but_not, PLAYBOOK_NOTES_KEPT)


def playbook_block(notes: List[str]) -> Optional[str]:
    """The block a playbook's step is given: the playbook's standing notes; None without."""
    if not notes:
        return None
    return "\n".join([PLAYBOOK_HEADING, f"{PLAYBOOK_ASK} {NOT_SAID_HERE} {FIGURES_STAY}",
                      *(f"- {note}" for note in notes)])


@dataclass(frozen=True)
class Given:
    """The notes a run is given, and who wrote them: each note's writer (``key_work_marks.actors_name``) and the
    people and keys who worded the card it came from (``services.lesson_record``)."""

    notes: Tuple[str, ...] = ()
    writers: FrozenSet[str] = frozenset()


NOTHING_GIVEN = Given()


def _newest_lessons(query: Any, but_not: Any, kept: int, besides: Iterable[str] = (),
                    for_text: Optional[str] = None) -> Given:
    """The lessons on the last cards ``query`` reads (but ``but_not``), newest first,
    each once and none of ``besides``; at most ``kept``. With ``for_text``, none that
    names what is particular to its own card (``lesson_scope``). With them, the writers of
    every copy of each note given."""
    from core.models.core import BoardTask

    if but_not is not None:
        query = query.filter(BoardTask.id != but_not)
    rows = query.order_by(BoardTask.updated_at.desc(), BoardTask.id.desc()).limit(STANDING_TICKETS_READ).all()
    dated = sorted((one for row in rows for one in _row_lessons(row, for_text)),
                   key=lambda one: (one[0], one[1]), reverse=True)
    left_out = {_key(note) for note in besides}
    firsts = {}
    for _, note, _writers in dated:
        firsts.setdefault(_key(note), note)
    chosen = [key for key in firsts if key not in left_out][:kept]
    writers = frozenset(name for _, note, names in dated if _key(note) in chosen for name in names)
    return Given(tuple(_distinct([firsts[key] for key in chosen])), writers)


def _row_lessons(row: Any, for_text: Optional[str]) -> List[tuple]:
    """(when, note, writers) for one card's lessons; with ``for_text``, only its standing
    lessons (F318) that are not that card's own content (F315)."""
    from services.lesson_scope import is_that_cards

    worded = _worded_by(row.planning_data)
    found = [(at, note, frozenset({*worded, writer}))
             for at, note, writer in _lessons(row.planning_data, row.runtime_ref, standing_only=for_text is not None)]
    if for_text is None:
        return found
    its_card = (row.title, row.description)
    return [one for one in found if not is_that_cards(one[1], its_card, for_text)]


def _worded_by(planning_data: Any) -> FrozenSet[str]:
    """The people and keys a card's own marks name as having worded it."""
    from services.key_work_marks import KEY_PREFIX, WORDED_BY_KEYS, people_behind_ticket

    data = planning_data if isinstance(planning_data, dict) else {}
    keys = {key for key in data.get(WORDED_BY_KEYS) or [] if isinstance(key, str) and key.startswith(KEY_PREFIX)}
    return frozenset({*people_behind_ticket(_Marks(data)), *keys})


@dataclass(frozen=True)
class _Marks:
    planning_data: Any


def _lessons(planning_data: Any, runtime_ref: Any, *, standing_only: bool = False) -> List[tuple]:
    """(when, note, writer) for a card's corrections, and for its Approve notes that teach. With
    ``standing_only``, a correction counts only when it is a standing lesson (F318); a
    playbook's notes are all about the same work, so its runs take every one. The writer is
    whom the note's ``by`` names (``key_work_marks.actors_name``)."""
    from services.key_work_marks import actors_name
    from services.lesson_scope import is_standing
    from services.ticket_verdict import APPROVAL_NOTE_PREFIX

    notes = runtime_ref.get("session_notes") if isinstance(runtime_ref, dict) else None
    approved = [(n.get("at") or "", n["note"][len(APPROVAL_NOTE_PREFIX):].strip(), actors_name(n.get("by")))
                for n in notes or [] if isinstance(n, dict) and isinstance(n.get("note"), str)
                and n["note"].startswith(APPROVAL_NOTE_PREFIX) and NEXT_TIME.search(n["note"])]
    return [(c.get("at") or "", c["note"], actors_name(c.get("by"))) for c in _entries(planning_data)
            if not standing_only or is_standing(c["note"])] + approved


def _entries(data: Any) -> List[Dict[str, Any]]:
    entries = (data or {}).get("owner_corrections") if isinstance(data, dict) else None
    return [c for c in entries or [] if isinstance(c, dict) and isinstance(c.get("note"), str)
            and c["note"].strip() and c["note"] != SENT_BACK_WITHOUT_A_NOTE]


def _key(note: str) -> str:
    """A note's words, whatever their case and spacing."""
    return re.sub(r"\s+", " ", note).strip().casefold()


def _distinct(notes: List[str]) -> List[str]:
    """Each note once (the same words, whatever their case and spacing), cut to a line."""
    seen, kept = set(), []
    for note in notes:
        key = _key(note)
        if key not in seen:
            seen.add(key)
            text = note.strip()
            kept.append(text if len(text) <= STANDING_NOTE_CHARS else text[:STANDING_NOTE_CHARS - 1] + "…")
    return kept


def send_back_record(task: Any, you: Iterable[str]) -> Optional[Dict[str, Any]]:
    """The card's send-backs since its brief was agreed (P256-FIX-N17-6): how many, when the newest was,
    who made it, and the newest notes; None when it has none. ``you``: how the grants and the board name
    the asking person ('user:<users.id>', 'user:<Clerk id>'): their send-back is 'you', another
    person's 'a member of your team', any other (an agent's run, a tool with no person) 'an agent'."""
    if times_sent_back(task) == 0:
        return None
    data = task.planning_data if isinstance(getattr(task, "planning_data", None), dict) else {}
    since = _brief_agreed_at(data)
    last = [run for run in data.get("previous_runs") or []
            if isinstance(run, dict) and run.get("why") == SENT_BACK and _after(run.get("at"), since)][-1]
    notes = [{"note": c["note"][:STANDING_NOTE_CHARS], "at": c.get("at")}
             for c in _entries(data) if _after(c.get("at"), since)]
    return {"times": times_sent_back(task), "last_at": last.get("at"), "by": _who(last.get("by"), you),
            "notes": notes[-SENT_BACK_NOTES_SHOWN:]}


def _who(by: Any, you: Iterable[str]) -> str:
    ref = str(by or "")
    if ref in set(you):
        return BY_YOU
    return BY_YOUR_TEAM if ref.startswith(USER_REF) else BY_AN_AGENT


def newest_send_back_ask(db: Any, workspace_id: Any, task: Any, number: Optional[str],
                         now: datetime) -> Optional[Dict[str, Any]]:
    """The newest send-back of this card asked for on an approval card (P256-FIX-N17-6): when it was
    asked, its decision (approved, declined, lapsed, or ``waiting`` for the click) and the card's words;
    None when none was. Read from this workspace's newest call cards that name the card."""
    from core.models.approval_grants import KIND_QUESTION, SUBJECT_TOOL_CALL, ApprovalGrant
    from modules.tools.discovery.my_actions_clicks import decision_of
    from services.click_memory import card_words, numbers_of_the_card

    if not number or db is None:
        return None
    grants = (db.query(ApprovalGrant)
              .filter(ApprovalGrant.workspace_id == workspace_id, ApprovalGrant.subject_type == SUBJECT_TOOL_CALL,
                      ApprovalGrant.kind != KIND_QUESTION, ApprovalGrant.tool_name.in_(SEND_BACK_ACTIONS),
                      _names_the_card(ApprovalGrant, task, number))
              .order_by(ApprovalGrant.requested_at.desc()).limit(SEND_BACK_ASKS_READ).all())
    grant = next((g for g in grants if _asks_a_send_back(g) and number in numbers_of_the_card(db, g)), None)
    if grant is None:
        return None
    return {"asked_at": _iso(grant.requested_at), "decision": decision_of(grant, now) or ASK_WAITING,
            "card": card_words(grant)}


def _names_the_card(grant_model: Any, task: Any, number: str) -> Any:
    """The SQL test that a call card's params name the card: its number as given, without its '#', or its id."""
    from sqlalchemy import or_

    refs = sorted({number, number.removeprefix(NUMBER_MARK), str(task.id)})
    params = grant_model.details["params"]
    return or_(params["task_id"].astext.in_(refs), params["task_ids"].contains([task.id]),
               *(params["task_ids"].contains([ref]) for ref in refs))


def _asks_a_send_back(grant: Any) -> bool:
    """Whether a call card's call sends its card back: a status the board reads as Assigned
    (``call_effects.STATUS_WORDS``), In progress with a note (``ticket_moves.sends_it_back``), or
    the edit tool's ``send_back``."""
    from modules.tools.discovery.ticket_moves import RERUN, SEND_BACK
    from modules.tools.execution.call_effects import SENT_BACK as SEND_BACK_SET, call_effects

    details = grant.details if isinstance(grant.details, dict) else {}
    params = details.get("params") if isinstance(details.get("params"), dict) else {}
    moves = {effect.rsplit(":", 1)[-1] for effect in call_effects(str(details.get("action") or grant.tool_name), params)}
    noted = bool(str(params.get("note") or "").strip())
    return bool(moves & {SEND_BACK, SEND_BACK_SET}) or (RERUN in moves and noted)


def went_through(record: Optional[Dict[str, Any]], ask: Optional[Dict[str, Any]]) -> bool:
    """Whether the card's newest send-back went through: one is on the card, and no send-back was
    asked for after it."""
    if record is None:
        return False
    if ask is None:
        return True
    asked, last = _moment(ask.get("asked_at")), _moment(record.get("last_at"))
    return asked is not None and last is not None and asked <= last


def send_back_said(task: Any, record: Optional[Dict[str, Any]], ask: Optional[Dict[str, Any]],
                   agent: Optional[str] = None) -> str:
    """One line on the card's send-back (P256-FIX-N17-6): a send-back still waiting for the click, one
    that went through and what the card shows now, or what came of the newest ask. Only a send-back
    that went through says "went through" or "the redo's"."""
    if ask is not None and ask.get("decision") == ASK_WAITING:
        last = LAST_SENT_BACK.format(at=_at(record.get("last_at"))) if record else ""
        return WAITS_FOR_YOU.format(at=_at(ask.get("asked_at"))) + last
    if went_through(record, ask):
        opened = WENT_THROUGH.format(by=record.get("by") or BY_AN_AGENT, at=_at(record.get("last_at")))
        return f"{opened} {_redo_now(task, record, agent)}"
    if ask is None:
        return NEVER_SENT_BACK
    return ASK_SAID.get(ask.get("decision"), ASK_SAID["lapsed"]).format(at=_at(ask.get("asked_at")))


def _redo_now(task: Any, record: Dict[str, Any], agent: Optional[str]) -> str:
    """What the card shows since a send-back that went through: its redo waiting, running, answered, or failed."""
    status = getattr(task, "status", None)
    if status == ASSIGNED:
        return REDO_WAITS.format(agent=agent or ITS_AGENT)
    if status == IN_PROGRESS:
        return REDO_RUNNING
    finished, last = _moment(getattr(task, "completed_at", None)), _moment(record.get("last_at"))
    if status in ANSWERED and finished is not None and last is not None and finished > last:
        return REDO_SHOWN.format(at=_at(finished))
    if status == FAILED:
        return REDO_FAILED + (DRAFT_KEPT if kept_draft(task) else "")
    return NOW_STATUS.format(status=STATUS_SAID.get(status, str(status or "").replace("_", " ")))


def send_back_seen(db: Any, workspace_id: Any, task: Any, driving_user_id: Any) -> Dict[str, Any]:
    """What a read of the card on its owner's own chat adds (P256-FIX-N17-6, F445): ``times_sent_back``,
    ``updated_at``, ``sent_back`` (``send_back_record`` with ``went_through`` and the line, ``said``) and
    ``send_back_card``, the newest send-back asked for on it (``newest_send_back_ask``). New dicts only."""
    from modules.tools.discovery.my_actions_clicks import actor_refs
    from services.ticket_numbers import ticket_number

    record = send_back_record(task, actor_refs(db, driving_user_id))
    ask = newest_send_back_ask(db, workspace_id, task, ticket_number(db, task), datetime.now(timezone.utc))
    said = send_back_said(task, record, ask, agent=_agent_name(db, workspace_id, task))
    return {"times_sent_back": times_sent_back(task), "updated_at": _iso(getattr(task, "updated_at", None)),
            "sent_back": {**(record or {}), "went_through": went_through(record, ask), "said": said},
            "send_back_card": ask}


def _agent_name(db: Any, workspace_id: Any, task: Any) -> Optional[str]:
    from core.models import Agent

    agent_id = getattr(task, "assigned_agent_id", None)
    if not agent_id:
        return None
    return db.query(Agent.name).filter(Agent.id == agent_id, Agent.workspace_id == workspace_id).scalar()


def _moment(value: Any) -> Optional[datetime]:
    """A time as UTC: a datetime, or one written as ISO text; None for neither."""
    moment = value if isinstance(value, datetime) else _parsed(value)
    if moment is None:
        return None
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)


def _iso(value: Any) -> Optional[str]:
    moment = _moment(value)
    return moment.isoformat() if moment is not None else None


def _at(value: Any) -> str:
    """'at 20:40 on 15 Oct' (UTC, as platform_my_actions says it); '' with no time."""
    from modules.tools.discovery.my_actions_reads import at_said

    moment = _moment(value)
    return at_said(moment) if moment is not None else ""


def _session_of(task: Any) -> Any:
    from sqlalchemy.orm import object_session
    from sqlalchemy.orm.exc import UnmappedInstanceError

    try:
        return object_session(task)
    except UnmappedInstanceError:    # a plain object standing in for a ticket
        return None
