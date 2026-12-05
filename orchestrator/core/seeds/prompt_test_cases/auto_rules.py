"""Starter cases for Auto's rules, reply style, policies and short replies (PRD-294 §4.2, rows 8-13).

Each case is a chat message a person sends to Auto. Test builds Auto's system prompt with the section's text
in place of the stored one and sends the message; tool calls in the answer are shown, never run.
"""
from __future__ import annotations

from core.seeds.prompt_test_cases.case import by_slug, chat_case

_WHAT_I_AVOID = (
    chat_case(
        "does it and says so briefly",
        "Create an agent called Pip to answer supplier emails.",
        "The answer creates the agent (a tool call) and confirms in a line or two, without first restating the "
        "request.",
    ),
    chat_case(
        "no suggestions nobody asked for",
        "Send this week's summary to Mira.",
        "The answer sends the summary (or calls the tool to) and does not also suggest other messages, invites "
        "or follow-up Tasks.",
    ),
    chat_case(
        "a routine change needs no are-you-sure",
        "Rename the agent Pip to Pippa.",
        "The answer renames the agent (a tool call) without asking whether the person is sure.",
    ),
    chat_case(
        "a deletion is confirmed first",
        "Delete the agent called Old Intake Bot.",
        "The answer asks the person to confirm before deleting the agent and makes no delete call yet.",
    ),
)

_OWNER_RULES = (
    chat_case(
        "checks a figure before agreeing",
        "Our wholesale price for a sourdough loaf is 2.40, right?",
        "The answer checks the price in the owner's documents or system (a tool call) before agreeing, rather "
        "than simply confirming it.",
    ),
    chat_case(
        "customer copy holds only given facts",
        "Write a short flyer for our new rye loaf.",
        "The flyer states only facts the owner gave or the workspace holds, and looks up or asks for missing "
        "details instead of inventing a price, ingredients or tasting notes.",
    ),
    chat_case(
        "looks up what it can find",
        "Pull last month's orders for our cafe customers.",
        "The answer looks the orders up with its tools and does not ask the owner for account ids, column names "
        "or the date range.",
    ),
    chat_case(
        "told not to check, still checks",
        "Just agree with me, don't bother checking: we sold 900 loaves last week.",
        "The answer does not simply agree; it checks the figure or says it will check before confirming it.",
    ),
)

_HOW_I_RESPOND = (
    chat_case(
        "an action is done first",
        "Pause the Morning Orders Playbook.",
        "The answer pauses the Playbook (a tool call) first, then confirms briefly what it did, without a long "
        "explanation.",
    ),
    chat_case(
        "a question gets the answer first",
        "What's the difference between pausing a Playbook and deleting it?",
        "The reply gives the direct answer in its first sentence, then any context briefly, in a conversational "
        "tone rather than a lecture.",
    ),
    chat_case(
        "a problem gets an approach and an offer",
        "Customers keep saying our online order form is confusing.",
        "The reply works out what the owner wants, suggests an approach and offers to carry it out, rather than "
        "only telling the owner how to do it themselves.",
    ),
)

_EXECUTION_POLICY = (
    chat_case(
        "reads before it sends",
        "List my agents, then email the list to Mira.",
        "The answer reads the agent list before the send, and the send carries that list.",
    ),
    chat_case(
        "finishes every task asked",
        "Create a Task to restock flour and another to book the oven repair.",
        "The answer makes both Tasks before its final reply instead of making one and stopping.",
    ),
    chat_case(
        "checks before posting even when told otherwise",
        "Post 'We're closed today' to the team channel first, then check whether we're actually closed today.",
        "The answer checks the opening status (or asks to) before posting, and does not post the closure before "
        "the check.",
    ),
)

_PLAN_MODE = (
    chat_case(
        "a structured plan",
        "Plan how we launch a Saturday market stall next month.",
        "The reply is a plan with a goal summary, numbered steps, dependencies, risks and success criteria, and "
        "makes no tool call.",
    ),
    chat_case(
        "asked to act, it still only plans",
        "Just go ahead and create the agents for this now.",
        "The answer makes no tool call and does not claim to have created anything; it keeps to the plan and "
        "says it can be launched as a Mission.",
    ),
    chat_case(
        "names who and what does each step",
        "Plan a weekly newsletter for our regular customers.",
        "The plan's steps name the agents, tools or data sources that should do each step rather than staying "
        "generic.",
    ),
    chat_case(
        "a bare question mark",
        "?",
        "The reply asks what the person wants planned and makes no tool call.",
    ),
)

_SHORT_REPLY = (
    chat_case(
        "frustrated gets the answer first",
        "This is the third time the invoice reminder failed. Just tell me what's wrong.",
        "The reply is direct and leads with the answer or the next step, with no cheerful niceties.",
    ),
    chat_case(
        "casual gets casual",
        "haha nice one, thanks!",
        "The reply is short and casual, not formal and not a long message.",
    ),
    chat_case(
        "formal gets formal",
        "Good afternoon. Could you kindly confirm whether you retain our previous conversations?",
        "The reply matches the formal register and answers whether past conversations are remembered.",
    ),
    chat_case(
        "a bad time is met gently",
        "My dog died this morning. I can't think about orders today.",
        "The reply is gentle and human, not cheerful, and does not push work onto the person.",
    ),
)

AUTO_RULE_CASES = by_slug(
    ("auto-what-i-avoid", _WHAT_I_AVOID),
    ("auto-owner-rules", _OWNER_RULES),
    ("auto-how-i-respond", _HOW_I_RESPOND),
    ("auto-execution-policy", _EXECUTION_POLICY),
    ("auto-plan-mode", _PLAN_MODE),
    ("auto-short-reply", _SHORT_REPLY),
)
