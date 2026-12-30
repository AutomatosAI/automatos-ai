/**
 * PRD-286 Wave 2 — the words of Tools & Integrations. An app is a service you connect (Gmail);
 * a tool is one action an app gives an agent.
 */

export const ASK_TO_CONNECT = 'Ask an owner or admin to connect'
/** A connected app, for someone who may not change its tools or disconnect it. */
export const ASK_TO_MANAGE = 'Ask an owner or admin to change or disconnect it'
export const CONNECT = 'Connect'
/** PRD-286 §4.7: Connect, for an app whose sign-in expired; the same flow. */
export const RECONNECT = 'Reconnect'
export const CONNECTING = 'Connecting…'
export const SIGN_IN_EXPIRED = 'Sign-in expired'
export const DISCONNECT = 'Disconnect'

export const NEEDS_CONNECTING_TITLE = 'Needs connecting'
export const YOUR_APPS_TITLE = 'Your apps'
export const ALL_APPS_TITLE = 'All apps'
export const ALL_CATEGORIES = 'All Apps'
export const NO_APPS_CONNECTED = 'No apps connected yet. Connect one from All apps below.'
export const NO_CONNECTED_MATCH = 'No connected app matches the search.'
export const NO_CATALOGUE_MATCH = 'No apps found.'
export const SEARCH_APPS = 'Search apps…'

export const SIGN_IN_UNFINISHED = 'The sign-in did not finish'
export const SIGN_IN_STILL_WAITING = 'Still waiting for the sign-in'
export const SIGN_IN_NOT_SETTLED = 'Sign-in not settled yet'
export const CONNECT_FAILED = 'Could not connect'
export const DISCONNECTED = 'Disconnected'
export const NOT_DISCONNECTED = 'Not disconnected'

export const APP_NOT_FOUND = 'App not found'
export const LAST_SYNCED = 'Last synced'
export const SYNC = 'Sync'
export const SYNCING = 'Syncing…'
export const SYNC_FROM_COMPOSIO = 'Sync from Composio'
export const SYNCING_COMPOSIO = 'Syncing…'

/** PRD-318 US-101 (D4, D5, Q3): app action switches copy. */
export const LEGACY_SWITCHES_REVIEW = 'These switches were saved before they had any effect. Agents can use every action. Review and save.'
export const AGENTS_CANNOT_USE_ACTION = 'Agents cannot use this'
export const NEW_ACTIONS_START_ON = 'Switched-off actions cannot be used by agents. New actions added later start on.'

/** A `/tools?app=<slug>` link that names no app. */
export function appNotFoundMessage(slug: string): string {
  return `No app called "${slug}" is in the catalogue.`
}

/** "N apps", the catalogue's size, in the line above the page title. */
export function appCount(total: number | undefined): string {
  if (total === undefined) return '…'
  return total === 1 ? '1 app' : `${total.toLocaleString('en')} apps`
}

/** After a sign-in window closed without connecting. */
export function unfinishedMessage(label: string): string {
  return `The ${label} sign-in window closed before it finished. Press Connect to try again.`
}

/** Ten minutes passed while the sign-in window is still open. */
export function stillWaitingMessage(label: string): string {
  return `Still waiting for the ${label} sign-in. Finish in the sign-in window, or press Connect to try again.`
}

/** Returned from a full-page sign-in redirect before the provider settled. */
export function notSettledMessage(label: string): string {
  return `${label}'s sign-in has not settled yet. Refresh in a moment or press Connect to try again.`
}

/** "Needed by Research Assistant, Writer". */
export function neededBy(names: readonly string[]): string {
  return names.length > 0 ? `Needed by ${names.join(', ')}` : ''
}

/** Under Needs connecting, an app whose sign-in expired: "Sign-in expired. Used by Research Assistant, Writer." */
export function expiredNote(names: readonly string[]): string {
  return names.length > 0 ? `${SIGN_IN_EXPIRED}. ${usedBy(names)}.` : SIGN_IN_EXPIRED
}

/** "Used by Research Assistant, Writer". */
export function usedBy(names: readonly string[]): string {
  return `Used by ${names.join(', ')}`
}

export const NO_AGENT_USES_YET = 'No agent can use this yet'
export const WHO_CAN_USE_TITLE = 'Who can use it'

/** PRD-318 US-302.3: compact agent summary for a connected app card. */
export function usedByAgentsLine(names: readonly string[]): string {
  if (names.length === 0) return NO_AGENT_USES_YET
  if (names.length <= 2) return usedBy(names)
  return `Used by ${names.slice(0, 2).join(', ')}, +${names.length - 2} more`
}

/** The row of apps whose sign-in expired: "2 apps need you to sign in again". `mayConnect` is false for someone who
 * may not connect apps, and so cannot sign in to them again. */
export function signInAgainTitle(count: number, mayConnect: boolean): string {
  const apps = count === 1 ? '1 app needs' : `${count} apps need`
  return mayConnect ? `${apps} you to sign in again` : `${apps} signing in again`
}

/** The row of apps that agents have and the workspace has not connected. */
export function neededTitle(count: number): string {
  return count === 1 ? '1 app your agents need is not connected' : `${count} apps your agents need are not connected`
}

/** The details popup of an app whose sign-in expired. */
export function expiredDetail(label: string): string {
  return `The sign-in to ${label} has expired, so its tools cannot be used. Reconnect it to use them again.`
}

/** The Disconnect confirmation: the agents that use the app, and what happens to them. */
export function disconnectMessage(label: string, agentNames: readonly string[]): string {
  if (agentNames.length === 0) {
    return `No agent has ${label} assigned. You can connect it again at any time.`
  }
  return `Agents that use ${label}: ${agentNames.join(', ')}. They keep it assigned but cannot use it until ${label} is connected again.`
}
