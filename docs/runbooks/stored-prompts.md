# Stored prompts: change, make live, roll back (PRD-294)

**For:** a system admin of an Automatos install. **Where:** Settings, Prompts. **How it works:**
[PRD-294 §4.2 to §4.4](../PRDS/PRD-294-PROMPT-CHANGE-CONTROL.md).

The store holds the prompts the product sends to models: Auto's sections, the router, the planner, the
reviewers and judges, the summaries. Each has a contract in code (`orchestrator/core/services/prompt_contracts/`):
what uses it, the names the code fills in, and its default text. A prompt is one text for the whole install.

## Who can change a prompt

A system admin, signed in as a person: a Clerk or session sign-in, a paired phone, or the local edition's
operator. A key (an API key or an SDK key) is refused on every prompts route, whatever its role. Every
change records the person's `users.id`.

## Versions

A version is a **draft**, **live** or **archived**. One version of a prompt is live; the database refuses a
second one.

- **Save** makes a new draft. Saving never makes a version live.
- **Make live** takes a draft. It asks for a reason: one line, at most 200 characters.
- **Roll back** makes any archived version live again, not only the previous one, with a reason.
- **Reset to default** saves the code's own text as a new version and makes it live, with a reason.
- **Delete** removes a draft. Live and archived versions are the prompt's history and stay.
- **Compare** shows two versions side by side, lines added and removed; by default the live version
  against the newest draft.

## What a version must keep

The text is checked when it is saved and again when it is made live:

- It must keep every name the code fills in, written `{name}`. A version that drops one is refused:
  "This version drops {agent_name}. It cannot be made live."
- It must not add a name the code does not fill in: "This version adds {foo}, which the code does not
  fill in."
- Any other brace is text and is sent as written: a JSON example such as `{"agent_id": 1}` is fine.
- A text has a maximum length: four times the longest text the code sends today.

The names a prompt takes are shown as chips under its text.

## The record

Each Make live, Roll back and Reset to default writes:

- a row in the prompt's own history (`system_prompt_changes`): the version made live, the one it replaced,
  the action, the reason, who and when. It is kept as long as the prompt;
- one row in the audit trail (`audit_logs`, actions `prompts:make_live`, `prompts:roll_back`,
  `prompts:reset`), with the prompt's slug, the two version numbers and the reason. Never the text.

The two are written together. If the audit row cannot be written, nothing changes and the version that
was live stays live: the screen says "Nothing was changed: the change could not be recorded. Try again."

## How fast a change applies

The process that served the change sends the new text at once. Every other process reads the store again
within 5 seconds. If the store cannot be read, a call site sends its contract's default text and the
server logs a warning naming the prompt.

## Which version served a call

Each model call's usage row (`llm_usage.prompt_versions`) names the stored prompts the call was built
from, as `{"slug": version}`; `null` means the code's default text was sent because the store had no live
version. A prompt read while a call is being built is booked on the first model call that follows it.
