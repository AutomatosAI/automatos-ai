/**
 * PRD-287 §4.4 — the words of the model popup, the closed field and the several-at-once form.
 *
 * Where the server sends a sentence (a reason's or a note's `message`), the screens show the
 * server's sentence; this file holds the labels, and the words for the states the server sends no
 * sentence for (a retired model, a refused key, the install's choice).
 */

/** Who pays a call, in PRD-287 R5's words. An unknown word shows nothing. */
export const WHO_PAYS_LABELS: Readonly<Record<string, string>> = {
  own_key: 'Your key',
  credits: 'Paid with credits',
  install_key: "Install's key",
  free: 'Free',
  own_server: 'Your server',
}

export function whoPaysLabel(whoPays: string | null | undefined): string | null {
  return whoPays ? WHO_PAYS_LABELS[whoPays] ?? null : null
}

// The closed field
export const CHOOSE_A_MODEL = 'Choose a model'
export const CHECKING_MODEL = 'Checking this model…'
export const COULD_NOT_CHECK = 'Could not check this model just now.'
export const FOLLOWS_INSTALL_DEFAULT = "Follows this install's default model."
export const SET_BY_INSTALL = 'Set by this install. It cannot be changed here.'
export const RETIRED = 'This model is no longer offered. Choose another one.'
export const OUTSIDE_LOCK = 'This install runs only the models its operator chose, and this is not one of them.'
/** The state's name when the server's reason is `outside_limit`; the server's sentence follows it. */
export const OUTSIDE_LIMIT = 'Outside the limit'
/** The state's name when the provider refused the key the model runs on; the sentence follows it. */
export const KEY_REFUSED_STATE = 'Key refused'
/** The state's name when the catalogue no longer lists the model; RETIRED follows it. */
export const RETIRED_STATE = 'Retired'
export const CANNOT_RUN = 'Cannot run'

export function servedBy(label: string): string {
  return `through ${label}`
}

export function keyRefused(label: string): string {
  return `The key saved for ${label} was refused by the provider, so this model cannot run.`
}

/** R6, in the words of the server's read of agents that cannot run: "running through OpenRouter (no OpenAI key)". */
export function runningThrough(servedByLabel: string, ownLabel: string): string {
  return `Running through ${servedByLabel} (no ${ownLabel} key).`
}

// The popup
export const POPUP_TITLE = 'Choose a model'
export const POPUP_DESCRIPTIONS: Readonly<Record<string, string>> = {
  auto: 'The model Auto runs on.',
  agent: 'The model this agent runs on.',
  list: 'Every model this workspace can see.',
}
export const SEARCH_MODELS = 'Search models'
export const LOADING_MODELS = 'Loading models…'
export const MODELS_FAILED = 'The models could not be loaded.'
export const NO_MODELS = 'No model matches that. Try another name or fewer filters.'
export const SUGGESTED = 'Suggested'
export const CURRENT = 'In use'
export const DETAILS = 'Details'
export const BACK_TO_LIST = 'Back to the list'
export const CHOOSE_THIS_MODEL = 'Choose this model'
export const TICK_THIS_MODEL = 'Add this model to the list'
export const UNTICK_THIS_MODEL = 'Remove this model from the list'

export function modelCount(loaded: number, total: number): string {
  const noun = total === 1 ? 'model' : 'models'
  return loaded < total ? `Showing ${loaded} of ${total} ${noun}` : `${total} ${noun}`
}

export function showMore(count: number): string {
  return `Show ${count} more`
}

// Provider groups
export const ADD_A_KEY = 'Add a key'
export const ASK_FOR_A_KEY = 'Ask an owner or admin to add a key'
export const NO_WORKING_KEY = 'No working key'

export function keyWouldAdd(count: number): string {
  if (count <= 0) return 'A key would let this workspace use its models.'
  return `A key would add ${count} ${count === 1 ? 'model' : 'models'}.`
}

export function groupKeyRefused(label: string): string {
  return `The key saved for ${label} was refused by the provider. An owner or admin can replace it.`
}

export function groupModelCount(count: number): string {
  return `${count} ${count === 1 ? 'model' : 'models'}`
}

export function notLoadedYet(count: number, label: string): string {
  return `Load more: ${count} more ${label} ${count === 1 ? 'model' : 'models'} not shown yet`
}

export function addKeyFor(label: string): string {
  return `Add a key for ${label}`
}

// Filters
export const FILTERS_LABEL = 'Filters'
export const ACCEPTS_LABEL = 'Accepts'
export const CAN_LABEL = 'Can'
export const WHO_PAYS_LABEL = 'Who pays'
export const CAN_RUN_NOW = 'Only models that can run now'
export const ACCEPTS_OPTIONS: ReadonlyArray<readonly [string, string]> = [
  ['image', 'Images'], ['file', 'Files'], ['audio', 'Audio'], ['video', 'Video'],
]
export const CAN_OPTIONS: ReadonlyArray<readonly [string, string]> = [
  ['tools', 'Tool calling'], ['vision', 'Vision'], ['json', 'JSON output'], ['reasoning', 'Reasoning'],
]

// The footer
export const SHOW_NO_TOOLS = 'Show models without tool calling'
export const INSTALL_LOCKED = 'This install runs only the models its operator chose.'
export const WORKSPACE_LIMITED = 'This workspace is limited to chosen models.'
export const CHANGE_THE_LIST = 'Change the list'

// Details (facts only, D7)
export const FACT_MAKER = 'Made by'
export const FACT_SERVED_BY = 'Served by'
export const FACT_WHO_PAYS = 'Who pays'
export const FACT_ACCEPTS = 'Accepts'
export const FACT_CAN = 'Can do'
export const FACT_SIZE = 'Size'
export const FACT_PRICE = 'Price'
export const NOT_PUBLISHED = 'Not published'
export const NOT_KNOWN = 'Not known'
export const NOT_CALLABLE_NOW = 'Not callable now'
export const NOTHING_LISTED = 'Nothing listed'
export const FREE = 'Free'

// The several-at-once form
export function upTo(max: number): string {
  return `Choose up to ${max}.`
}

export function chosenCount(count: number, max: number | null): string {
  return max ? `${count} of ${max} chosen` : `${count} chosen`
}

// An allowed-model list on a screen (D15: a lean agent's, a server key's)
export const CHOOSE_MODELS = 'Choose models'
export const DONE_CHOOSING = 'Done'

export function routeText(modelId: string, provider: string): string {
  return `${modelId} on ${provider}`
}
