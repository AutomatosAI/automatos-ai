/**
 * PRD-293 US-113 — the words of Settings → Notifications, in one place. The events' and destinations' own labels
 * are the server's (GET /api/notification-preferences/events), never these.
 */
export const NOTIFICATIONS_TITLE = 'Notification preferences'
export const NOTIFICATIONS_INTRO = 'Pick where each event notifies you. Changes save automatically.'
export const SAVING = 'Saving…'
export const ENABLED = 'Enabled'
export const DISABLED = 'Disabled'
export const LOAD_FAILED = 'Failed to load notification preferences:'
export const SAVE_FAILED = 'Failed to save:'
export const UNKNOWN_ERROR = 'unknown error'

/** An event nobody has set a destination for: the dispatcher rings the bell for it. */
export const NOT_SET_LINE = 'Not set: it goes to the bell.'
export const NOT_CONNECTED = '(not connected)'

/** An event raised for the whole workspace: one destination for everyone, set by an owner or admin. */
export const FOR_THE_WORKSPACE = 'For the whole workspace.'
export const MANAGER_CHANGES_IT = 'An owner or admin can change it.'

/** The chosen outside destination has no connected channel: the dispatcher posts the notice in the bell instead. */
export function notDeliveringLine(destinationLabel: string): string {
  return `Not delivering: no ${destinationLabel} channel is connected, so it goes to the bell instead. Connect one in Channels.`
}

export function alsoGoesToLine(labels: readonly string[]): string {
  return `Also goes to: ${labels.join(', ')}.`
}

export const SUGGESTIONS_TITLE = 'Suggestions'
export const PAUSE_LABEL = 'Pause suggestions'
export const PAUSE_LINE =
  'While paused, you get no suggestions and no suggestion notifications. ' +
  "Your daily brief still comes, unless you've switched the digest off."
