/** PRD-291 §4.3 — the Capabilities tab's words. */
import { MARKETPLACE_PATH } from '@/lib/marketplace/return-after-sign-in'

export const PLUGINS_TITLE = 'Capabilities'
export const PLUGINS_LEAD = 'What the workspace took from the Marketplace. Turn on the ones this agent may use.'
export const SKILLS_TITLE = 'Skills'
export const SKILLS_LEAD = 'The workspace’s skills: written know-how the agent can follow.'

export function pluginCount(count: number): string {
  return `${count} from the Marketplace`
}

export function skillCount(count: number): string {
  return count === 1 ? '1 in the workspace' : `${count} in the workspace`
}

export function assignedCount(count: number): string {
  return `${count} assigned`
}

/** One grouping for the numbers on every machine (the tests read "1,200"), as the Activity tab's. */
const NUMBER_LOCALE = 'en-GB'

export function tokenEstimate(tokens: number): string {
  return `~${tokens.toLocaleString(NUMBER_LOCALE)} tokens`
}

export function pluginMeta(skills: number, commands: number, tokens: number): string {
  return `${skills} skills · ${commands} commands · ${tokenEstimate(tokens)}`
}

export const NO_DESCRIPTION = 'No description available'
export const VERIFIED = 'Verified'

export const ON = 'On'
export const OFF = 'Off'
export const SAVED = 'Saved'
export const NOT_SAVED = 'Not saved. Try again.'

export const LOADING = 'Loading'
export const PLUGINS_FAILED = 'The Capabilities did not load.'
export const SKILLS_FAILED = 'The skills did not load.'

export const EMPTY_PLUGINS_TITLE = 'No Capabilities Available'
export const EMPTY_PLUGINS_TEXT = 'No capabilities are enabled for this workspace yet.'
export const BROWSE_MARKETPLACE = 'Browse Marketplace'
export const EMPTY_SKILLS_TEXT = 'No skills enabled for this workspace yet.'
export const EMPTY_SKILLS_HINT = 'Enable skills in Marketplace > Capabilities > Skills'

export const SAVES_AT_ONCE = 'Switches save at once.'
export const MORE_IN = 'More Capabilities are in the'
export const MARKETPLACE_LINK = 'Marketplace'
export const SKILLS_MANAGED_ON = 'skills are managed on'
export const SKILLS_LINK = 'Skills'

export const MARKETPLACE_HREF = MARKETPLACE_PATH

export const SKILL_FILTER_PLACEHOLDER = 'Filter skills'
export const ON_ONLY_LABEL = 'On only'
export const NO_SKILL_MATCHES = 'No skill matches.'

/** The Skills count while a filter is active. */
export function filteredSkillCount(shown: number, total: number): string {
  return `${shown} of ${total}`
}
