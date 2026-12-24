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

/** Above the apps: how many are ticked, unsaved ticks included, of how many the tab lists. */
export function onOf(ticked: number, total: number): string {
  return `${ticked} on of ${total}`
}

/** The agent's apps come first; the rest is a card, closed until it is asked for (PRD-315 6.4). */
export const NO_APP_TICKED = 'This agent has no app on.'
export const EVERY_APP_STATUS = 'This agent can use every connected app.'
export const EVERY_APP_LABEL = 'Every connected app'
export const EVERY_APP_HELP = 'This agent can use every app connected to the workspace, including new ones connected later.'
export const SELECTED_APPS_LABEL = 'Only the apps ticked here'
export const SELECTED_APPS_HELP = 'Limit this agent to the apps you tick below.'
export const NARROW_ACCESS_WARNING =
  'Ticking specific apps removes this agent’s access to all other connected apps when you save.'
export const OTHER_APPS_TITLE = 'Other connected apps'

/** That card's line: how many of its apps are not ticked, and how many were ticked and wait for Save. */
export function otherAppsSummary(notOn: number, waiting: number): string {
  return waiting === 0 ? `${notOn} not on` : `${notOn} not on, ${waiting} ticked and not saved`
}

export function nowConnected(label: string): string {
  return `${label} is now connected for the whole workspace, and ticked for this agent.`
}

export function didNotFinish(label: string): string {
  return `${label} did not finish connecting. Try again.`
}

export function popUpsBlocked(label: string): string {
  return `Your browser blocked the sign-in window for ${label}. Allow pop-ups for this site, then press Connect again.`
}

export function stillWaiting(label: string): string {
  return `Still waiting for the ${label} sign-in. Finish in the sign-in window, or press Connect to try again.`
}
