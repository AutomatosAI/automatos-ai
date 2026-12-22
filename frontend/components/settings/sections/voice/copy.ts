/**
 * PRD-293 US-408 — the words of Settings → Voice: the workspace's Auto Live switch, the operator's card for the
 * whole install (its switch, the voice provider's key, agent id and webhook signing key), who decides, this
 * month's minutes, and the install's reset.
 */
import { setWhenLine } from '@/components/settings/parts/parts-copy'

// The workspace's card
export const WORKSPACE_CARD_TITLE = 'Auto Live'
export const WORKSPACE_CARD_LINE = 'A real-time voice call with Auto, back and forth.'
export const WORKSPACE_SWITCH_LABEL = 'Auto Live for this workspace'

/** The switch's line, from its state. */
export function workspaceSwitchHelp(on: boolean): string {
  return on
    ? 'This workspace can start a live call with Auto, from the Live chip under the chat box.'
    : 'This workspace does not see Auto Live: no Live chip, and no voice call button in a theme.'
}

/** Who can change the workspace's switch, on a row an editor or a viewer reads (§4.10). */
export const ASK_A_MANAGER = 'A workspace owner or admin turns Auto Live on or off.'

/** What keeps working while the section could not be read. */
export const FAILED_DETAIL = 'Auto Live stays as it is for this workspace.'

// The operator's card (§4.9)
export const INSTALL_AREA_ID = 'install'
export const INSTALL_CARD_TITLE = 'Auto Live for the install'
export const INSTALL_CARD_LINE = 'Only you see this card. What is set here applies to every workspace on this install.'
export const INSTALL_SWITCH_LABEL = 'Auto Live for this install'
export const INSTALL_SWITCH_HELP =
  'Off locks the switch above for every workspace, refuses every new call and stops the calls in progress. ' +
  'On lets each workspace choose.'
export const NOT_SET_UP = 'Not set up'
export const NOT_SET_UP_LINE = 'No call can start until the key, the agent id and the signing key are all saved.'
export const INSTALL_LOADING = 'Loading the install’s Voice settings…'
export const INSTALL_READ_FAILED = 'The install’s Voice settings did not load. Nothing was changed.'
export const INSTALL_ROW_MISSING =
  'The install’s Voice settings are not in the database yet. Run the pending migrations to add them.'

export const API_KEY_LABEL = 'Voice provider key'
export const API_KEY_HELP = 'The key of the install’s Retell account. The server starts each call with it; it never reaches a browser.'
export const WEBHOOK_SECRET_LABEL = 'Webhook signing key'
export const WEBHOOK_SECRET_HELP =
  'Retell signs the events of each call with this, so Automatos knows they are real. Without it, every event is refused.'
export const SAVE_SECRET = 'Save secret'
export const AGENT_ID_LABEL = 'Agent id'
export const AGENT_ID_HELP = 'The Retell agent Auto Live starts its calls with.'
export const EMPTY_SECRET = 'Type the new value first.'

/** When a value was last set from a screen and by whom, as a line under its help; null when nobody did. */
export function lastSetLine(at: string | null | undefined, by: string | null | undefined): string | null {
  const line = setWhenLine(at, by)
  return line ? `Last set ${line}` : null
}

// The side column
export const WHO_DECIDES_TITLE = 'Who decides'
export const WHO_DECIDES_OPERATOR =
  'You do, as the operator of this install. Workspace owners and admins see the first card only, with the lock ' +
  'and its reason while the install has Auto Live off.'
export const WHO_DECIDES_WORKSPACE =
  'The operator of this install decides whether Auto Live can be used; a workspace owner or admin then turns it ' +
  'on or off for this workspace. On hosted Automatos the operator is Automatos.'

export const MONTH_TITLE = 'This month'

/** The month's minutes against the workspace's cap. */
export function minutesLine(used: number, cap: number): string {
  return `${used} of ${cap} minutes used.`
}

/** The longest a call may last. */
export function longestCallLine(minutes: number): string {
  return `A call lasts at most ${minutes} minutes.`
}

/** The voice the workspace's calls use, where one is chosen. */
export function voiceLine(voiceId: string): string {
  return `Voice: ${voiceId}`
}

// The install's reset (US-108)
export const RESET_TITLE = 'Reset Auto Live for the install'
export const RESET_ACTION = 'Reset to defaults'

const plural = (count: number): string => `${count} ${count === 1 ? 'setting goes' : 'settings go'}`
const backTo = (count: number): string => (count === 1 ? 'its default' : 'their defaults')

/** The block's line: how many settings a reset changes, or that none would. The secrets are never reset. */
export function resetLine(count: number): string {
  return count === 0
    ? 'Every install setting of Auto Live is at its default. A reset never clears a key.'
    : `${plural(count)} back to ${backTo(count)}. You are asked first.`
}

export function resetIntro(count: number): string {
  return `${plural(count)} back to ${backTo(count)}:`
}

export const RESET_CONFIRM_TITLE = 'Reset Auto Live for the install to its defaults?'
export const RESET_NOTE =
  'This takes effect at once, for every workspace on this install, and cannot be undone. The keys stay as they are.'
export const RESET_TICK = 'I understand that these settings go back to their defaults.'
export const RESET_CONFIRM = 'Reset'

/** The install's Voice rows by key, as a person reads them in the reset's list. */
export const INSTALL_ROW_LABELS: Readonly<Record<string, string>> = {
  live_enabled: INSTALL_SWITCH_LABEL,
  retell_agent_id: AGENT_ID_LABEL,
}
