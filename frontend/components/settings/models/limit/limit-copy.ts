/**
 * PRD-287 §4.5 item 5 — the words of the limit's section and its dialogs. Where a route answers a
 * sentence (a refusal's `detail`, the preview's `no_move_reason`), the screens show the route's own.
 */

// The section
export const LIMIT_TITLE = 'Limit this workspace to chosen models'
export const LIMIT_DESCRIPTION =
  'On, agents and Auto can use only the models on this workspace’s list, and an agent on any other model stops until it is moved. Off, any model this workspace can run can be chosen.'
export const LIMIT_ON = 'On'
export const LIMIT_OFF = 'Off'
export const LIMIT_STATE_LABEL = 'Limit'
export const LOADING_LIMIT = 'Loading the limit…'
export const LIMIT_READ_FAILED = 'Whether this workspace is limited could not be read.'

// The list
export const LIST_TITLE = 'Chosen models'
export const LIST_EMPTY = 'No model is on the list, so no agent can run. Add models to the list.'
export const ADD_MODELS = 'Add models'
export const REMOVE = 'Remove'

export function removeFromList(name: string, provider: string): string {
  return `Remove ${name} on ${provider} from the list`
}

// The change dialog
export const SWITCH_ON_TITLE = 'Limit this workspace to chosen models?'
export const SWITCH_ON_TEXT =
  'From now on agents and Auto can use only the models on the list. An agent on any other model stops until it is moved.'
export const SWITCH_OFF_TITLE = 'Switch the limit off?'
export const SWITCH_OFF_TEXT =
  'Agents and Auto can then use any model this workspace can run. The list is kept, so switching the limit on again brings it back.'
export const REMOVE_TEXT = 'Agents and Auto can no longer use it while the limit is on.'
export const WOULD_STOP = 'These agents would stop'
export const NONE_WOULD_STOP = 'No agent would stop.'
export const STAY_STOPPED = 'Left unticked, they keep their models and stop until each is moved.'
export const LIST_STARTS_WITH = 'The list starts as the models this workspace had already added:'
export const LIST_STARTS_EMPTY =
  'This workspace had not added any model, so the list starts empty: no agent can run until models are added.'
export const SWITCH_ON_CONFIRM = 'Switch the limit on'
export const SWITCH_OFF_CONFIRM = 'Switch the limit off'
export const REMOVE_CONFIRM = 'Take it off the list'
export const CANCEL = 'Cancel'

export function removeTitle(name: string): string {
  return `Take ${name} off the list?`
}

export function modelOn(modelId: string, provider: string): string {
  return `${modelId} on ${provider}`
}

export function moveToDefault(modelId: string, provider: string): string {
  return `Move them to the workspace’s default, ${modelOn(modelId, provider)}`
}

// Results
export const SWITCHED_ON = 'This workspace is now limited to chosen models.'
export const SWITCHED_OFF = 'The limit is off.'
export const TAKEN_OFF = 'Taken off the list.'
export const ADDED = 'Added to the list.'

export function movedAgents(count: number): string {
  return `${count} ${count === 1 ? 'agent was' : 'agents were'} moved to the workspace’s default.`
}

// Add models
export const ADD_TITLE = 'Add models to the list'
export const ADD_DESCRIPTION = 'Tick the models agents and Auto may use. The models already on the list are not shown.'
export const ADD_PICKER_LABEL = 'Models to add to the list'

export function addChosen(count: number): string {
  if (count === 0) return 'Add'
  return `Add ${count} ${count === 1 ? 'model' : 'models'}`
}
