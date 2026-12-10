/** PRD-291 §4.3 & PRD-297 §5.1 — the Tools tab's words. */
export const TOOLS_TITLE = 'Tool Assignment'
export const TOOLS_HINT = 'Select the apps this agent can use'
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
