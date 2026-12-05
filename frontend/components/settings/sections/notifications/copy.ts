/**
 * PRD-293 US-113, US-403 — the words of Settings → Notifications, in one place. The events', the groups' and the
 * destinations' own labels are the server's (GET /api/notification-preferences/events), never these.
 */

/** After "Nothing was changed." on the failed card: what keeps working meanwhile. */
export const FAILED_DETAIL = 'Notices keep going where they went before.'

/** The event choices' name on the Save bar's refusal: "<label> was not saved: …". */
export const EVENTS_PART_LABEL = 'The list of events'

/** An event nobody has set a destination for: the dispatcher rings the bell for it (D16). */
export const NOT_SET_LINE = 'Not set: it goes to the bell.'
export const NOT_CONNECTED = '(not connected)'

/** An event raised for the whole workspace: one destination for everyone, set by an owner or admin (D36). */
export const FOR_THE_WORKSPACE = 'For the whole workspace'
export const MANAGER_CHANGES_IT = 'An owner or admin can change it.'

/** The chosen outside destination has no connected channel: the dispatcher posts the notice in the bell instead. */
export function notDeliveringLine(destinationLabel: string): string {
  return `Not delivering: no ${destinationLabel} channel is connected, so it goes to the bell instead.`
}

export const CONNECT_IN_CHANNELS = 'Connect one in Channels'

export function alsoGoesToLine(labels: readonly string[]): string {
  return `Also goes to: ${labels.join(', ')}.`
}

/** The picker's and the switch's names for a screen reader. */
export function destinationName(eventLabel: string): string {
  return `${eventLabel} destination`
}

export function switchName(eventLabel: string): string {
  return `${eventLabel} enabled`
}

/** A read-only row's value: where the event goes, and whether it is switched off. */
export function choiceWords(destinationLabel: string, enabled: boolean): string {
  return enabled ? destinationLabel : `${destinationLabel}, switched off`
}

function count(n: number, one: string, many: string): string {
  return `${n} ${n === 1 ? one : many}`
}

/** A closed card's one line, from its events' current state. */
export function groupSummary(total: number, notSet: number, notDelivering: number): string {
  const parts = [count(total, 'event', 'events')]
  if (notSet > 0) parts.push(`${notSet} not set`)
  if (notDelivering > 0) parts.push(`${notDelivering} not delivering`)
  return parts.join(', ')
}

/** The side column: where a notice can go in this workspace. */
export const DESTINATIONS_TITLE = 'Where notices can go'
export const DESTINATIONS_LINE =
  'Telegram, Slack and webhook deliver only through a channel this workspace has connected.'
export const CONNECTED = 'Connected'
export const NOT_CONNECTED_WORD = 'Not connected'
export const OPEN_CHANNELS = 'Open Channels'

export const SUGGESTIONS_TITLE = 'Suggestions'
export const SUGGESTIONS_LINE = 'Your own choice. It saves as soon as you switch it.'
export const PAUSE_LABEL = 'Pause suggestions'
export const PAUSE_LINE =
  'While paused, you get no suggestions and no suggestion notifications. ' +
  "Your daily brief still comes, unless you've switched the digest off."
export const PAUSE_LOADING = 'Loading…'
