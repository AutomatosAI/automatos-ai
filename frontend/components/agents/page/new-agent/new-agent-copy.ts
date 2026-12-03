/**
 * PRD-290 §4.6 — the words of the New agent form.
 */
import type { RuntimeKind } from '@/components/agents/runtime-section'
import type { RequiredField } from './new-agent-model'

export const NEW_AGENT_TITLE = 'New agent'
export const NEW_AGENT_INTRO =
  'Four fields to start. Persona, Capabilities, Model, Tools, Heartbeat and Activity open as soon as it exists.'

export const CATEGORY_LABEL = 'Category'
export const CATEGORY_HINT = 'Required · choose first'
export const NAME_LABEL = 'Agent name'
export const REQUIRED_HINT = 'Required'
export const DESCRIPTION_LABEL = 'Description'
export const DESCRIPTION_PLACEHOLDER = 'What this agent does, in a sentence or two'
export const TAGS_LABEL = 'Tags'
export const TAGS_PLACEHOLDER = 'Add tags, separated by commas'

export const RUNTIME_LABEL = 'Runtime'
export const RUNTIME_HINT = 'You can change it later on the Model tab.'
export const RUNTIME_WORDS: Readonly<Record<RuntimeKind, string>> = {
  api: 'API model',
  cli: 'CLI session',
}

export const CREATE_AGENT = 'Create agent'
export const CREATING = 'Creating…'
export const CANCEL = 'Cancel'
export const OPENS_ON_GENERAL = 'It opens on General, with every tab available.'
export const PART_LABEL = 'New agent'

export const REQUIRED_MESSAGES: Readonly<Record<RequiredField, string>> = {
  category: 'Choose a category',
  name: 'Agent name is required',
}

export const NOT_CREATED = 'The agent was not created. Try again.'

/** The server's own sentence when it refused the create (a 4xx), else the plain failure. */
export function notCreated(reason: string | null): string {
  return reason ? `The agent was not created: ${reason.replace(/\.+$/, '')}.` : NOT_CREATED
}
