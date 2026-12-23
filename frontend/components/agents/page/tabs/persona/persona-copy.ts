/** PRD-291 §4.3 — the Persona tab's words. */
import type { PersonaMode } from './persona-model'

export const PERSONA_TITLE = 'Persona'
export const PERSONA_LEAD = 'How the agent speaks and what it puts first. Its Model, Tools and Capabilities stay the same.'
export const PERSONA_PART_LABEL = 'Persona'

export const MODE_LABELS: Readonly<Record<PersonaMode, string>> = {
  none: 'No persona',
  predefined: 'Predefined',
  custom: 'Custom',
}
export const MODE_HINTS: Readonly<Record<PersonaMode, string>> = {
  none: 'Default behaviour.',
  predefined: 'Choose a ready persona.',
  custom: 'Write your own.',
}

export const LOADING = 'Loading the persona'
export const LOAD_FAILED = "This agent's persona did not load, so nothing is shown here and nothing will be saved."

export const FILTER_LABEL = 'Filter by category'
export const ALL_CATEGORIES = 'All'
export const LIST_LOADING = 'Loading personas'
export const LIST_FAILED = 'The personas did not load.'
export const SELECTED = 'Selected'
export const SHOW_PROMPT = 'Show system prompt'
export const HIDE_PROMPT = 'Hide system prompt'
export const PROMPT_LOADING = 'Loading the system prompt…'
export const PROMPT_FAILED = 'The system prompt did not load.'
export const PROMPT_EMPTY = 'This persona has no system prompt.'
export const PREDEFINED_TIP = 'Pick Custom to start your own prompt from the chosen persona.'

export function noPersonasIn(category: string | null): string {
  return category === null ? 'No personas found.' : `No personas found in category "${category}".`
}

/** The card with the personas the agent does not have, closed until it is opened (PRD-315 6.4). */
export const OTHER_PERSONAS_TITLE = 'Other personas'

/** That card's line: how many it holds, or the one picked from it that waits for Save. */
export function otherPersonasSummary(count: number, pickedName: string | null): string {
  if (pickedName !== null) return `${SELECTED}: ${pickedName}`
  return count === 1 ? '1 more to choose from' : `${count} more to choose from`
}

export function temperatureLine(value: number): string {
  return `Temperature: ${value}`
}

export const CUSTOM_LABEL = 'Custom persona prompt'
export const CUSTOM_HINT = 'Written as instructions to the agent. It is added before every task.'
export const CUSTOM_PLACEHOLDER =
  "Describe the agent's personality, communication style, expertise, and behavioral guidelines..."

export function characterCount(count: number): string {
  return count === 1 ? '1 character' : `${count} characters`
}

export function startsFrom(name: string): string {
  return `Starts from the ${name} persona`
}

/** Save's refusals (shown beside the field too). */
export const CUSTOM_NEEDS_PROMPT = 'A custom persona needs a prompt. Write one, or pick No persona.'
export const PREDEFINED_NEEDS_CHOICE = 'Choose a predefined persona, or pick No persona.'

export const READ_NONE = 'No persona. The agent uses its default behaviour.'
export const READ_PROMPT_LABEL = 'System prompt'
