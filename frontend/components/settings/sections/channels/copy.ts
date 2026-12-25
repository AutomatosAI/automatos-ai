/**
 * PRD-293 US-407 — the words of Settings → Channels: the list (connected, available, no longer available), a
 * channel opened in place, a platform's connect form, and the side column's facts.
 */
import type { ChannelMode, ChannelState } from '@/components/settings/channels/channel-types'

/** The query parameter a channel, or a platform to connect, is opened in place under. */
export const OPEN_PARAM = 'open'
/** The Available card's anchor, which the head's "Connect a channel" points at. */
export const AVAILABLE_ANCHOR = 'available'

/** What keeps working while the lists could not be read. */
export const FAILED_DETAIL = 'This is a failed load, not an empty list. Your channels are unchanged and still working.'

// ===== The list =====
export const CONNECTED_TITLE = 'Connected'
export const CONNECTED_LINE = 'Channels on this workspace, and whether each works now.'
export const NOTHING_CONNECTED = 'Nothing is connected yet.'
export const NOTHING_CONNECTED_HINT =
  'Until a channel is connected, people can only reach Auto in this app, and Auto has nowhere to send its questions.'
export const AVAILABLE_TITLE = 'Available'
export const AVAILABLE_LINE = 'Platforms that can be connected on this workspace.'
export const ALL_CONNECTED = 'Every platform this install can connect has a channel here.'
export const NO_PLATFORMS = 'This install offers no platform to connect.'
export const UNAVAILABLE_TITLE = 'No longer available'
export const UNAVAILABLE_LINE = 'Channels on platforms this install can no longer connect.'
export const NO_LONGER_AVAILABLE_TEXT =
  'No longer available: this platform can no longer be connected. The channel is kept until you remove it.'
/** The channel or platform an address names is not on this workspace. */
export const NOT_FOUND = 'That channel is not on this workspace.'

export function connectedAs(account: string): string {
  return `Connected as ${account}`
}

export const STATE_WORDS: Readonly<Record<ChannelState, string>> = {
  connected: 'Connected',
  not_connected: 'Not connected',
  error: 'Error',
}

// ===== Actions =====
export const CONNECT_A_CHANNEL = 'Connect a channel'
export const CONNECT = 'Connect'
export const CONNECTING = 'Connecting…'
export const START = 'Start'
export const TEST = 'Test'
export const DISCONNECT = 'Disconnect'
export const REMOVE = 'Remove'
export const COPY = 'Copy'
export const COPIED = 'Webhook URL copied'

export function disconnectTitle(name: string): string {
  return `Disconnect ${name}?`
}
export const DISCONNECT_BODY = 'Its stored settings are deleted. To use it again, connect it again.'
export function removeTitle(name: string): string {
  return `Remove ${name}?`
}
export const REMOVE_BODY = 'Its stored settings are deleted. This cannot be undone.'

// ===== What connect, Start and Test say (toasts) =====
export const VERIFY_FAILED = 'verify failed'
export function connectedToast(name: string, who: string | null): string {
  return who ? `${name} connected — ${who}` : `${name} connected`
}
export const STARTED = 'Channel started'
export const START_FAILED = 'The channel could not be started'
export const TEST_OK = 'Connection successful'
export const TEST_FAILED_FALLBACK = 'Test failed'
export const UNKNOWN_ERROR = 'Unknown error'

// ===== A channel or a platform opened in place =====
export const BACK_TO_LIST = 'Channels'
export const OPEN_LINE = 'Connected to this workspace.'
export const CONNECT_LINE = 'Not connected yet. Fill in what the platform gave you, then connect.'
/** Where Add to Slack is offered above the form (PRD-314). */
export const NOT_CONNECTED_LINE = 'Not connected yet.'
export const CONNECTION_TITLE = 'Connection'
export function connectionLine(name: string): string {
  return `How Automatos reaches ${name}.`
}
export const SECRET_HELP = 'Saved when the channel was connected. It is never shown again.'
export const MODE_LABEL = 'Connection mode'
export const WEBHOOK_URL_LABEL = 'Webhook URL'
export function webhookUrlHelp(name: string): string {
  return `${name} sends messages here. Set by Automatos; copy it if the platform asks for it.`
}
export const LAST_ERROR_LABEL = 'Last error'
export const OPTIONAL_HELP = 'Optional.'
export const REQUIRED = 'Required'
export function requiredMessage(labels: readonly string[]): string {
  return labels.length === 1 ? `${labels[0]} is required` : `Missing required fields: ${labels.join(', ')}`
}
export function publicUrlNote(name: string): string {
  return `Inbound messages for ${name} need a public URL for this orchestrator — put a tunnel in front of it on a local install. Outbound delivery works without one.`
}
export const SETUP_GUIDE_TITLE = 'Setup guide'
export function setupGuideLine(name: string): string {
  return `Where ${name} gives you what the form asks for.`
}
export const SETUP_GUIDE_LINK = 'Open the setup guide'

export const MODE_COPY: Readonly<Record<ChannelMode, { label: string; hint: string }>> = {
  webhook: {
    label: 'Webhook',
    hint: 'The platform sends each incoming message to this orchestrator. No long-running process.',
  },
  polling: {
    label: 'Polling',
    hint: "This orchestrator fetches incoming messages itself, so no public URL is needed. It replaces the platform's webhook.",
  },
}
export const RECOMMENDED = '(recommended)'

// ===== The side column =====
export const FACTS_TITLE = 'Facts'
export const CONNECTED_AS_LABEL = 'Connected as'
export const CONNECTED_AT_LABEL = 'Connected'
export const LAST_MESSAGE_LABEL = 'Last message'
export const MESSAGES_LABEL = 'Messages'
export const NONE_YET = 'None yet'
export const NOT_NAMED = 'Not named by the platform'
export const INCOMING_LABEL = 'Incoming messages'
/** What happens to a message that comes in on the channel (its trigger mode). */
export const TRIGGER_WORDS: Readonly<Record<string, string>> = {
  strict: 'Held for approval',
  communication_only: 'Conversation answered; requests held for approval',
  allow_all: 'All passed on',
}

export const LAST_TEST_TITLE = 'Last test'
export const TEST_PASSED = 'Passed'
export const TEST_FAILED = 'Failed'
export const NO_TEST_YET = 'No channel has been tested yet.'
export const NOT_TESTED = 'Not tested yet.'
export function lastTestLine(ok: boolean, when: string, platform?: string): string {
  const what = ok ? 'The connection was checked.' : 'The check failed.'
  return platform ? `${platform}, ${when}. ${what}` : `${when}. ${what}`
}

export const USED_BY_TITLE = 'Used by'
export const AUTO_QUESTIONS = 'Auto’s questions'
export const NOTIFICATIONS = 'Notifications'
export const DEFAULT_AGENT = 'Default agent'
export const NO_CHANNEL = 'No channel'
export const NOTHING_USES = 'Nothing uses it yet.'
export const SENT_HERE = 'Sent here'
export function eventsWord(count: number): string {
  return `${count} ${count === 1 ? 'event' : 'events'}`
}
export const OPEN_AUTO = 'Open Auto'
export const OPEN_NOTIFICATIONS = 'Open Notifications'
