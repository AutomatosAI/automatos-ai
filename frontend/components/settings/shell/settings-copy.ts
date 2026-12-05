/**
 * PRD-293 §4.5 — the words of the Settings shell: the list, its search, the switcher and the phone layout.
 */

export const SETTINGS_TITLE = 'Settings'
export const SECTIONS_LABEL = 'Settings sections'
export const SEARCH_LABEL = 'Search settings'
export const VIEW_ONLY = 'View only'
export const SWITCH_SECTION = 'Switch section'
export const BACK_TO_SETTINGS = 'Settings'
export const LOADING_SETTINGS = 'Loading settings…'
/** Why Settings could not be drawn: which sections are the person's is decided from these reads. */
export const WORKSPACE_NOT_READ = 'Your workspace could not be read, so Settings cannot tell which sections are yours.'
export const EDITION_NOT_READ = 'The server did not say what this install offers, so Settings cannot tell which sections are yours.'
export const SEARCH_HINT = 'Enter opens the selected result. Esc clears the search.'
/** D17: one audit place, Command Center › Governance; Credentials links to it. */
export const CREDENTIALS_AUDIT_LINE = 'Changes to credentials are kept in this workspace’s audit log, in Command Center › Governance.'
export const OPEN_AUDIT_LOG = 'Open the audit log'

/** The result headings, by kind of entry. */
export const SEARCH_HEADINGS = { section: 'Sections', setting: 'Settings' } as const

const plural = (count: number, one: string, many: string): string => `${count} ${count === 1 ? one : many}`

/** "1 section, 2 settings"; "No match" when there are none. */
export function searchCount(sections: number, settings: number): string {
  if (sections === 0 && settings === 0) return 'No match'
  const parts = [plural(sections, 'section', 'sections')]
  if (settings > 0) parts.push(plural(settings, 'setting', 'settings'))
  return parts.join(', ')
}

export function nothingFound(query: string): string {
  return `Nothing in your settings matches “${query}”.`
}
