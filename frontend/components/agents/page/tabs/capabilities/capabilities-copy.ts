/** PRD-291 §4.3 — the Capabilities tab's words. */
import { MARKETPLACE_PATH } from '@/lib/marketplace/return-after-sign-in'

export const PLUGINS_TITLE = 'Plugins'
export const PLUGINS_LEAD = 'The plugins the workspace added from the Marketplace. Turn on the ones this agent may use.'
export const SKILLS_TITLE = 'Skills'
export const SKILLS_LEAD = 'The workspace’s skills: written know-how the agent can follow.'

/** What a refused Save names: "The plugin list was not saved: …". */
export const PLUGINS_SAVED_AS = 'The plugin list'
export const SKILLS_SAVED_AS = 'The skill list'

/** Beside a list's title: how many of its rows are on, unsaved presses included. */
export function onOf(on: number, total: number): string {
  return `${on} on of ${total}`
}

/** What is on comes first; the rest is a card, closed until it is asked for (PRD-315 6.4). */
export const NO_PLUGIN_ON = 'This agent has no plugin on.'
export const NO_SKILL_ON = 'This agent has no skill on.'
export const OTHER_PLUGINS_TITLE = 'Other plugins'
export const OTHER_SKILLS_TITLE = 'Other skills'

/** That card's line: how many of its rows are not on, and how many were switched on and wait for Save. */
export function othersSummary(notOn: number, waiting: number): string {
  return waiting === 0 ? `${notOn} not on` : `${notOn} not on, ${waiting} switched on and not saved`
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

export const LOADING = 'Loading'
export const PLUGINS_FAILED = 'The plugins did not load.'
export const SKILLS_FAILED = 'The skills did not load.'

export const EMPTY_PLUGINS_TITLE = 'No Plugins Available'
export const EMPTY_PLUGINS_TEXT = 'No plugins have been added to this workspace yet.'
export const BROWSE_MARKETPLACE = 'Browse Marketplace'
export const EMPTY_SKILLS_TEXT = 'No skills added to this workspace yet.'
export const EMPTY_SKILLS_HINT = 'Add skills in Marketplace > Capabilities > Skills'

export const SWITCHES_WAIT = 'Switches change the agent when you press Save.'
export const MORE_IN = 'More plugins are in the'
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
