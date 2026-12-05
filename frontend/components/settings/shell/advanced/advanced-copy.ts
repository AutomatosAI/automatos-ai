/**
 * PRD-293 §4.5, D30, US-413 — the words of a section's folded Advanced card.
 */

export const ADVANCED_TITLE = 'Advanced'
export const ADVANCED_LINE = 'Settings most installs never change.'
/** What did not load, as the failed card's heading says it. */
export const ADVANCED_NAME = 'The advanced settings'
export const ADVANCED_LOADING = 'Loading the advanced settings…'
/** §4.10: who can change a row the person may only read. */
export const ADVANCED_WHO_CHANGES = 'Only the operator, as an owner or admin of this workspace, can change it.'

/** "12 settings most installs never change · 2 changed": the closed card's line. */
export function advancedSummary(count: number, changed: number | null): string {
  const settings = `${count} ${count === 1 ? 'setting' : 'settings'} most installs never change`
  return changed ? `${settings} · ${changed} changed` : settings
}

/** How a yes-or-no row's two values read. */
export const BOOLEAN_WORDS: Readonly<Record<string, string>> = { true: 'On', false: 'Off' }
