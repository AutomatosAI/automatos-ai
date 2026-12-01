/**
 * PRD-286 Wave 3 — the words of the agent Tools tab. An app is a service the workspace connects;
 * a connection belongs to the workspace, not to one agent.
 */
export const SEARCH_PLACEHOLDER = 'Search apps to connect'
export const SEARCH_HINT = 'Type two letters or more to find an app to connect.'
export const NOT_CONNECTED = 'Not connected'
export const NO_MATCHES = 'No app that is not connected matches that.'
export const SEARCHING = 'Searching…'
export const SEARCH_FAILED = 'The search did not work. Try again.'
export const NO_APPS_CONNECTED =
  'No apps are connected yet. Search above to connect one. Apps are managed on Tools & Integrations.'

export function nowConnected(label: string): string {
  return `${label} is now connected for the whole workspace, and ticked for this agent.`
}

export function didNotFinish(label: string): string {
  return `${label} did not finish connecting. Try again.`
}

export function popUpsBlocked(label: string): string {
  return `Your browser blocked the sign-in window for ${label}. Allow pop-ups for this site, then press Connect again.`
}
