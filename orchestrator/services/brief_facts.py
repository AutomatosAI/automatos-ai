"""What an agent does when the brief or the owner is wrong (F322 and F323, night 9b).

Night 9b's owner put wrong facts in briefs on purpose. Agents working out figures
mostly pushed back; drafting agents took them on:
- F322: the Inventory Watchdog "confirmed" 30 kg of Guji by giving each box two bags
  of Guji, while quoting the owner's note that says one Guji and one Nariño (#1978
  run 1). The Content Creator's draft was right, and turned wrong on the send-back
  "I said two bags of Guji, is that right?" (#1982 run 2). The newsletter helper
  wrote the owner's wrong fact and made up the rest: "Sidamo region … jasmine,
  peach, and bergamot" (#1986). Support knew delivery on 10 kg isn't free and said
  so only above its draft, which told the café it was (#1981).
- F323: the same Watchdog said "5.6 kg buffer for Christmas" (#1987) and "Kirinyaga
  runs out ~13 October" (#1990) in the same hour, and colleagues gave 4 and 6
  cafés on 14-day terms all night with nobody saying they differed.

``BRIEF_RULES`` rides in ``services.step_lessons.ON_THE_CARD`` after "Where your facts
come from", so a plain card, a mission step and a playbook step all get it. Its last
line points at the team's earlier answers (F305's ``scope: "past_work"``).
"""
from __future__ import annotations

from core.services.prompt_contracts.auto_chat import AUTO_OWN_FACTS_RULE, REFUSED_WRITE_RULE

BRIEF_HEADING = "## When the brief or the owner says otherwise"
BRIEF_RULES = (
    f"{BRIEF_HEADING}\n"
    "Check each fact in the brief (a figure, a product, who gets what, a price, a term) against the owner's "
    "documents and the live system before you use it. If they differ, go by the documents and the system, and say "
    "so at the top of your answer: what the brief says, what the source says, and the source's name. Never take on "
    "a wrong fact quietly, and never bend a sum to fit it.\n"
    "A question from the owner (\"is that right?\", \"didn't I say …?\") is a question: check it and answer it. "
    "Change your work only if the check shows it was wrong.\n"
    "Never make up a fact about the business or its products (an origin, a tasting note, a price, a date): write "
    "only what its documents or its system say, and leave out what they don't.\n"
    "Before you give a figure, search the team's earlier answers for the same thing (search_knowledge with scope "
    "\"past_work\"). If one gives a different figure, say so in your answer, and which is right and why."
)

# F337 (night 10): Auto's counter flyer (PDF 1fc4eef7) said the box posts "October 15th" (the owner's
# note: Monday 5 October; Auto never read it), "green apple" (red), "a hint of jasmine" (not in the
# note); its letter to Quay said "our standard payment terms will change" when only Quay's did. The
# brand kit's rules (consumers/chatbot/brand_turn) give the voice; this gives the facts. AUTO_OWN_FACTS_RULE
# is defined beside Auto's stored prompts (core/services/prompt_contracts/auto_chat.py).

# Auto's half (F322 and F327): "You're right, Lantern Kitchen is a great customer!" (chat
# e95c1b6b; the shop said 82 kg, 28th of 31), and an "account id" and a "lot code" asked
# of the owner (chat a6db3262). Both of Auto's chat prompts carry it: the full path's
# "What I Avoid" (consumers/chatbot/personality.get_anti_patterns) and the short path's
# (consumers/chatbot/atom_prompt). F327: platform_read_document fetched the wrong document
# by id (ca9d92d2); it takes a file name too (FIXER's branch), and Auto is told to pass one.
# PRD-256 US-006 (F108, F132, F266, night 10b): the commonest false claim was a write that was
# refused, on its arguments or by a gate, then reported as done. One rule, in Auto's prompt
# (below) and in the tool loop's nudge after a refused write (modules/tools/execution/nudges).
def auto_owner_rules() -> str:
    """Auto's rules on the owner's facts: the live text of the stored prompt "auto-owner-rules" (PRD-294 §4.2).

    Read each time a prompt is built, so a version made live on the Prompts screen is in the next one. On a
    cache miss the registry reads the database: an ``async`` caller runs this on a worker thread.
    """
    from core.services.prompt_registry import live_prompt

    owner_rules = live_prompt("auto-owner-rules")
    return owner_rules.text


__all__ = ["AUTO_OWN_FACTS_RULE", "BRIEF_HEADING", "BRIEF_RULES", "REFUSED_WRITE_RULE", "auto_owner_rules"]
