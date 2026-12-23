/**
 * PRD-307 §4.3 — the words of "Versions and tests", the dialog of one of a workspace's own prompts, and of the button
 * that opens it. What is inside the dialog says the words of Settings → Prompts (`settings/sections/prompts/copy.ts`).
 */

export const VERSIONS_AND_TESTS = 'Versions and tests'
export const TRIGGER_LINE = 'See what changed and who changed it, test new words beside the ones in use, or roll back.'
export const TRIGGER_LINE_READ_ONLY = 'See what changed, who changed it and how its tests went.'
/** The page behind has a change that is not words (another persona picked). */
export const HELD_LINE = 'Save or discard your change to this first.'

export const READ_FAILED = 'These words did not load. Nothing was changed.'

export const CLOSE_TITLE = 'Close with unsaved changes?'
/** Added to the question when the dialog's text started with words typed on the page behind. */
export const TYPED_BEHIND = 'What you typed on the page behind stays there.'
/** In its place once a version went live here: the page then shows that version. */
export const REPLACED_BEHIND = 'The page behind will show the version that went live, in place of what you typed there.'

/** Under the persona's button when the agent has a ready persona: a version of its own takes its place. */
export const PREDEFINED_NOTE = 'A version made live becomes this agent’s own persona. The ready persona stays as it is for other agents.'
/** Under Auto's button while its personality is one Automatos ships. */
export const PRESET_NOTE = 'A version made live becomes Auto’s custom personality.'
/** In a Playbook step's dialog: what its test does not do. */
export const STEP_NOTE =
  'A test asks this step’s agent with these words and what the case gives. A tool call in its answer is shown, not run, and a pre-exec command is skipped.'

export function dialogLine(name: string, note: string | undefined): string {
  return note ? `${name}. ${note}` : name
}
