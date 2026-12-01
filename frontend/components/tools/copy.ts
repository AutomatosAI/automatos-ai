/**
 * PRD-286 Wave 2 — the words of Tools & Integrations. An app is a service you connect (Gmail);
 * a tool is one action an app gives an agent.
 */

export const ASK_TO_CONNECT = 'Ask an owner or admin to connect'
/** A connected app, for someone who may not change its tools or disconnect it. */
export const ASK_TO_MANAGE = 'Ask an owner or admin to change or disconnect it'
export const CONNECT = 'Connect'
export const CONNECTING = 'Connecting…'
export const DISCONNECT = 'Disconnect'

export const NEEDS_CONNECTING_TITLE = 'Needs connecting'
export const YOUR_APPS_TITLE = 'Your apps'
export const ALL_APPS_TITLE = 'All apps'
export const ALL_CATEGORIES = 'All Apps'
export const NO_APPS_CONNECTED = 'No apps connected yet. Connect one from All apps below.'
export const NO_CONNECTED_MATCH = 'No connected app matches the search.'
export const NO_CATALOGUE_MATCH = 'No apps found.'
export const LOAD_MORE = 'Load more'
export const SEARCH_APPS = 'Search apps…'

export const SIGN_IN_UNFINISHED = 'The sign-in did not finish'
export const CONNECT_FAILED = 'Could not connect'
export const DISCONNECTED = 'Disconnected'
export const NOT_DISCONNECTED = 'Not disconnected'

export const APP_NOT_FOUND = 'App not found'
export const LAST_SYNCED = 'Last synced'
export const SYNC = 'Sync'
export const SYNCING = 'Syncing…'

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

/** "Needed by Research Assistant, Writer". */
export function neededBy(names: readonly string[]): string {
  return names.length > 0 ? `Needed by ${names.join(', ')}` : ''
}

/** The Disconnect confirmation: the agents that use the app, and what happens to them. */
export function disconnectMessage(label: string, agentNames: readonly string[]): string {
  if (agentNames.length === 0) {
    return `No agent has ${label} assigned. You can connect it again at any time.`
  }
  return `Agents that use ${label}: ${agentNames.join(', ')}. They keep it assigned but cannot use it until ${label} is connected again.`
}
