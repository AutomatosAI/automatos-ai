/**
 * PRD-293 US-408 — the words of Settings → Socials: the workspace's switch, the operator's card for the whole
 * install, who decides, and the install's reset.
 */

// The workspace's card
export const WORKSPACE_CARD_TITLE = 'Socials'
export const WORKSPACE_CARD_LINE =
  'On-brand posts for your channels, each one approved before it goes out. Off hides the Socials tab and its ' +
  'calendar, Auto’s Socials tools and the Socials marketplace package for this workspace; nothing already drafted ' +
  'is deleted.'
export const WORKSPACE_SWITCH_LABEL = 'Socials for this workspace'

/** The switch's line, from its state. */
export function workspaceSwitchHelp(on: boolean): string {
  return on ? 'This workspace drafts, approves and publishes posts.' : 'This workspace does not see Socials.'
}

/** Who can change the workspace's switch, on a row an editor or a viewer reads (§4.10). */
export const ASK_A_MANAGER = 'A workspace owner or admin turns Socials on or off.'

/** What keeps working while the section could not be read. */
export const FAILED_DETAIL = 'Socials stays as it is for this workspace.'

// The operator's card (§4.9)
export const INSTALL_CARD_TITLE = 'Socials for the install'
export const INSTALL_CARD_LINE = 'Only you see this card. What is set here applies to every workspace on this install.'
export const INSTALL_SWITCH_LABEL = 'Socials for this install'
export const INSTALL_SWITCH_HELP =
  'Off hides Socials from every workspace and locks the switch above. On lets each workspace choose.'
export const INSTALL_LOADING = 'Loading the install’s Socials settings…'
export const INSTALL_READ_FAILED = 'The install’s Socials settings did not load. Nothing was changed.'
export const INSTALL_ROW_MISSING =
  'The install’s Socials setting is not in the database yet. Run the pending migrations to add it.'

// The side column
export const WHO_DECIDES_TITLE = 'Who decides'
export const WHO_DECIDES_OPERATOR =
  'You do, as the operator of this install. Workspace owners and admins see the first card only, with the lock ' +
  'and its reason while the install has Socials off.'
export const WHO_DECIDES_WORKSPACE =
  'A workspace owner or admin turns Socials on or off for this workspace, once the operator of this install ' +
  'allows it. On hosted Automatos the operator is Automatos.'

// The install's reset (US-108)
export const RESET_TITLE = 'Reset Socials for the install'
export const RESET_ACTION = 'Reset to defaults'

const plural = (count: number): string => `${count} ${count === 1 ? 'setting goes' : 'settings go'}`

/** The block's line: how many settings a reset changes, or that none would. */
export function resetLine(count: number): string {
  return count === 0
    ? 'Every install setting of Socials is at its default.'
    : `${plural(count)} back to ${count === 1 ? 'its default' : 'their defaults'}. You are asked first.`
}

export function resetIntro(count: number): string {
  return `${plural(count)} back to ${count === 1 ? 'its default' : 'their defaults'}:`
}

export const RESET_CONFIRM_TITLE = 'Reset Socials for the install to its defaults?'
export const RESET_NOTE = 'This takes effect at once, for every workspace on this install, and cannot be undone.'
export const RESET_TICK = 'I understand that these settings go back to their defaults.'
export const RESET_CONFIRM = 'Reset'

/** The install's Socials rows by key, as a person reads them in the reset's list. */
export const INSTALL_ROW_LABELS: Readonly<Record<string, string>> = {
  enabled: INSTALL_SWITCH_LABEL,
  media_actions: 'The media actions Socials may call',
  post_actions: 'The actions that publish a post',
}
