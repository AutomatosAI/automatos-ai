/** PRD-291 §4.3 & PRD-297 §5.1 — the Tools tab's words. */
export const TOOLS_TITLE = 'Tool Assignment'
export const TOOLS_HINT = 'Select the apps this agent can use'

/** A closed card's line: how many are on of how many, and which (PRD-315 6.4). */
export function onOfNamed(names: readonly string[], total: number): string {
  const count = `${names.length} on of ${total}`
  return names.length === 0 ? count : `${count}: ${names.join(', ')}`
}

export const MODULES_TITLE = 'Modules'
export const MODULES_HINT = 'Choose which active modules this agent can work with (create and change records as the person who asks).'
export const MODULES_EMPTY = 'No modules are switched on in this workspace.'
export const MODULES_LOADING = 'Loading modules…'
export const MODULES_LOAD_ERROR = 'Could not load workspace modules.'
export const MODULES_AUTO_NOTE = 'Auto already works with every active module in this workspace.'
export const MODULES_OFF_BADGE = 'Switched off'
export const MODULES_UNAVAILABLE_BADGE = 'Unavailable'
export const MODULES_LIMIT = 10
export const modulesLimitNote = (limit: number = MODULES_LIMIT) =>
  `An agent can work with at most ${limit} modules.`
export const MODULES_LIMIT_NOTE = modulesLimitNote(MODULES_LIMIT)

/** PRD-311 Wave 1 — Telemetry Datasources section on the Tools tab. */
export const TELEMETRY_DS_TITLE = 'Telemetry Datasources'
export const TELEMETRY_DS_HINT = 'Choose which workspace Prometheus and Loki datasources this agent can query or use in dashboards.'
export const TELEMETRY_DS_EMPTY = 'No enabled telemetry datasources in this workspace. Connect one on the Tools page.'
export const TELEMETRY_DS_LOADING = 'Loading telemetry datasources…'
export const TELEMETRY_DS_LOAD_ERROR = 'Could not load workspace telemetry datasources.'
export const TELEMETRY_DS_AUTO_NOTE = 'Auto already works with every enabled telemetry datasource in this workspace.'
export const TELEMETRY_DS_MANAGE_NOTE = 'Only workspace owners and admins can grant new telemetry datasources; editors can remove existing grants.'
export const TELEMETRY_DS_DISABLED_BADGE = 'Disabled'
export const TELEMETRY_DS_UNAVAILABLE_BADGE = 'Removed'
export const TELEMETRY_DS_LIMIT = 10
export const telemetryDsLimitNote = (limit: number = TELEMETRY_DS_LIMIT) =>
  `An agent can access at most ${limit} telemetry datasources.`
