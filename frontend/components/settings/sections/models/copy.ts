/**
 * PRD-293 US-405 — the words of Settings → Models. Where the server sends a sentence (a refusal, a lock's
 * reason, a provider's words on a key), the section shows the server's; this file holds the rest. The words the
 * limit, the deployments and the follow-up after a key already own stay in their own copy files.
 */

/** After "Models did not load. Nothing was changed.": what keeps working meanwhile. */
export const FAILED_DETAIL = 'The keys already saved, and the model Auto runs on, keep working as they are.'

/** Who may change a workspace row; said on every row a reader sees (§4.10). */
export const MANAGERS_ONLY = 'Only an owner or admin can change it.'

// The providers, in their two groups (PRD-315 1.2)
export const YOUR_PROVIDERS = 'Your providers'
export const ADD_A_PROVIDER = 'Add a provider'
export const ADD_A_PROVIDER_LINE = 'Open a provider to add its key. Once the key works and you close the card, it moves up to Your providers.'
/** The same card where the person cannot add a key: a reader, or an install that keeps keys to itself. */
export const OTHER_PROVIDERS = 'Other providers'
export const OTHER_PROVIDERS_LINE = 'This workspace has no key for these. An owner or admin can add one.'
export const NO_PROVIDER_YET = 'No provider works for this workspace yet.'
export const ADD_ONE_BELOW = 'Add a key to one below.'
/** How many providers the closed card names before it counts the rest. */
const PROVIDERS_NAMED = 3

/** "OpenAI, Anthropic, Groq and 6 more". */
export function providersLine(labels: readonly string[]): string {
  const named = labels.slice(0, PROVIDERS_NAMED).join(', ')
  const rest = labels.length - PROVIDERS_NAMED
  return rest > 0 ? `${named} and ${rest} more` : named
}

// A provider's card
export const API_KEY_LABEL = 'API key'
export const API_KEY_HELP = 'Automatos never shows a saved key, not even in part.'
/** Under an install key: who loses the provider when it is removed (the old platform keys card said so). */
export const INSTALL_KEY_REMOVE_HELP =
  'Removing it takes this provider away from every workspace that has no key of its own for it.'
export const KEY_OPTIONAL_HELP = 'Optional here: a server that needs no key is saved with its address alone.'
export const EMPTY_KEY = 'Type the key first: an empty key is never saved.'
export const OWN_KEY_LABEL = 'Use my key'
export const OWN_KEY_HELP = 'On, this workspace’s calls to this provider go out on its own key.'
export const SAVE_A_KEY_FIRST = 'Save a key first, then switch it on.'
export const KEY_CHECK_LABEL = 'Key check'
export const KEY_CHECK_HELP = 'Asks the provider whether the saved key works.'
export const TEST_KEY = 'Test key'
export const TESTING_KEY = 'Testing…'
export const KEY_WORKS_NOW = 'The key works.'
export const KEY_TEST_FAILED = 'The key did not pass its check.'
export const KEY_INACTIVE = 'Inactive: it failed its check and is not used.'
export const NO_KEY_STATE = 'No key saved'
export const KEY_STATE_WORDS: Readonly<Record<string, string>> = {
  works: 'Key works',
  refused: 'Key refused',
  not_checked: 'Key not checked yet',
}
/** A key (or your own server's address, saved alone) is saved, and the provider's calls do not go out on it. */
export const KEY_SAVED_NOT_USED = 'Key saved, not in use'
export const ADDRESS_SAVED_NOT_USED = 'Address saved, not in use'
/** The same while it is not known whether they are in use. */
export const KEY_SAVED = 'Key saved'
export const ADDRESS_SAVED = 'Address saved'
export const WORKSPACE_ID_LABEL = 'Workspace ID'
export const WORKSPACE_ID_HELP = 'The workspace an organization-level key bills.'
export const SAVED_WITH_THE_KEY = 'Sent with the key when it is saved.'
export const SAVE_ADDRESS = 'Save address'
export const SERVER_MODELS_LABEL = 'Models on your server'
export const SERVER_MODELS_HELP = 'The models your own model server runs, named for this workspace.'
export const SERVER_MODELS_READ = 'Named by an owner or admin'
export const LOCKED_KEY_LABEL = 'Saved key'
export const LOCKED_KEY_HELP = 'A key saved before the rule above still counts as saved. It can be removed.'

/** Which key a provider's calls go out on now. */
export const USING_WORDS = {
  own: 'Using: your key',
  install: 'Using: the install’s key',
  managed: 'Managed by install policy (workload identity)',
  managedOwnServer: 'Managed by install policy (the install’s own key)',
  none: 'No key available',
} as const

export function keySavedButFailed(message: string): string {
  return `The key was saved but did not pass its check, so it is not used: ${message}`
}

export function newKeyRefused(message: string): string {
  return `The new key did not work, so the old key stays: ${message}`
}

/** Save address, with a key saved and none typed: a saved key is never sent to an address it was not saved with. */
export const ADDRESS_NEEDS_THE_KEY =
  'This address has a saved key. To change the address, choose Replace, type the key again and save both. For a server that needs no key, remove the saved key first.'

/** Your own server's address saved with no key, when its check failed: no key was sent, so none is blamed. */
export function addressSavedButFailed(message: string): string {
  return `The address was saved with no key but did not pass its check, so it is not used: ${message}`
}

export function newAddressRefused(message: string): string {
  return `The address was sent with no key and did not work, so nothing was changed: ${message}`
}

export function addressLine(label: string, address: string): string {
  return `${label}: ${address}`
}

export function regionLine(region: string): string {
  return `Region: ${region}`
}

// The default model
export const DEFAULT_TITLE = 'Default model'
export const DEFAULT_DESCRIPTION =
  'The model Auto runs on in this workspace. A new agent starts on it too. It is the same setting as the model in Auto’s settings.'
export const DEFAULT_LABEL = 'Model Auto runs on'
export const DEFAULT_FAILED = 'The default model could not be read.'
export const LOADING_DEFAULT = 'Loading the default model…'
export const FOLLOWS_DEFAULT = 'Follows this install’s default'

// The side column
export const AUTO_MODEL_TITLE = 'Auto’s model'

/** A link to the card that changes a value: "Change in System model". */
export function changeIn(card: string): string {
  return `Change in ${card}`
}

export const USABLE_TITLE = 'Models you can use'
export const SUMMARY_FAILED = 'How many models this workspace can use could not be read.'
export const LIST_NEVER_UPDATED = 'The list has not been updated on this install yet.'

function plural(count: number, noun: string): string {
  return `${count} ${count === 1 ? noun : `${noun}s`}`
}

/** "513 models from 4 providers": the closed line of All models. */
export function modelsFromProviders(models: number, providers: number): string {
  return `${plural(models, 'model')} from ${plural(providers, 'provider')}`
}

export function usableSummary(models: number, providers: number): string {
  return `${modelsFromProviders(models, providers)} this workspace can use`
}

/** "On, 6 models": the closed line of the limit while it is on. */
export function limitOnLine(models: number): string {
  return `On, ${plural(models, 'model')}`
}

export function listUpdatedAt(when: string): string {
  return `List last updated ${when}`
}

// The operator's cards, "For the whole install"
export const INSTALL_GROUP_LINE = 'What every workspace on this install starts from. Only people who run the install see these.'
export const INSTALL_AREA_LABELS = {
  orchestrator_llm: 'Platform default for Auto',
  system_llm: 'System model',
  embeddings: 'Embeddings',
  reranking: 'Reranking',
} as const
export const TIER_DESCRIPTIONS = {
  orchestrator_llm:
    'The model every Auto runs on until its workspace picks its own, and the model a new agent gets when none is picked. Saving it moves every Auto still on it.',
  system_llm: 'One model for the platform’s background work: codegraph, RAG, planners, verifiers, memory.',
  embeddings: 'The vector model used by RAG, memory and semantic search.',
} as const
/** Under the platform default: it is not this workspace's own setting, which has its own card (PRD-315 1.5). */
export const NOT_THE_DEFAULT_MODEL = 'It is not this workspace’s own model. That one is'
export const INSTALL_LOADING = 'Loading the install’s model settings…'
export const INSTALL_ROWS_FAILED = 'The install’s model settings did not load. Nothing was changed.'
export const INSTALL_ROW_MISSING = 'This setting has no row on this install yet. Run the settings seed to add it.'
export const INSTALL_CARD_TITLE = 'Models for the whole install'
export const TIER_MODEL_LABEL = 'Model'

// The closed lines of the install's cards (PRD-315 1.1)
export function autoStartsOn(model: string): string {
  return `Auto starts on ${model}`
}

export function installKeysLine(set: number, all: number): string {
  return `${set} of ${all} provider keys set`
}

export function keysSetLine(set: number, all: number): string {
  return `${set} of ${all} set`
}

export function temperatureLine(value: string): string {
  return `Temperature ${value}`
}

export function vectorSizeLine(value: string): string {
  return `Vector size ${value}`
}

export function deploymentsNamedLine(count: number): string {
  return count === 0 ? 'None named yet' : `${count} named`
}

export function autoModelsMoved(count: number): string {
  return `Platform default for Auto saved; ${count} Auto agent${count === 1 ? '' : 's'} moved to it.`
}

// Reranking (US-111)
export const RERANK_DESCRIPTION = 'Orders search results by how well they answer the question, through Cohere.'
export const RERANK_HELP = 'Read on the next search; nothing restarts.'
export const COHERE_KEY_LABEL = 'Cohere key'
export const COHERE_KEY_HELP = 'The install’s Cohere key, used for reranking on the next call. Nothing restarts.'
export const COHERE_KEY_FAILED = 'Whether the install holds a Cohere key could not be read.'
export const COHERE_KEY_SET = 'Cohere key set'
export const COHERE_KEY_NOT_SET = 'No Cohere key'

// The install's provider keys
export const INSTALL_KEYS_TITLE = 'This install’s provider keys'
export const INSTALL_KEYS_DESCRIPTION =
  'Shared keys every workspace uses when it has no key of its own switched on. Cohere’s is under Reranking.'
export const INSTALL_KEYS_FAILED = 'The install’s provider keys could not be read.'

// Model lists
export const MODEL_LISTS_TITLE = 'Model lists'
export const MODEL_LISTS_DESCRIPTION = 'Each provider’s list of models, as the model popup shows it.'
export const ALL_LISTS_LABEL = 'Every provider’s list'
export const UPDATE_LIST = 'Update list'
export const UPDATING_LIST = 'Updating…'
export const NO_LIST_TO_UPDATE = 'No provider here has a list to update.'

export function updateListFor(label: string): string {
  return `Update the list for ${label}`
}

// The reset at the foot of the side column (operator)
export const RESET_TITLE = 'Reset the install’s model settings'
export const RESET_ACTION = 'Reset'
export const RESET_CONFIRM_TITLE = 'Reset the install’s model settings to their defaults?'
export const RESET_NOTE = 'This takes effect at once and cannot be undone. Keys are not touched.'
export const RESET_TICK = 'I understand that these settings go back to their defaults.'
export const RESET_CONFIRM = 'Reset'

export function resetLine(count: number): string {
  return count === 0 ? 'Every setting here is at its default.' : `${plural(count, 'setting')} would go back to the default.`
}

export function resetIntro(count: number): string {
  return `${plural(count, 'setting')} go${count === 1 ? 'es' : ''} back to the default:`
}
