/**
 * PRD-287 §4.5 — the words of Settings → Models. Where the server sends a sentence (a refusal, a
 * provider's reason), the screens show the server's sentence; this file holds the labels and the
 * words for what the server sends no sentence for.
 */

// The header
export const MODELS_TITLE = 'Models'
export const MODELS_DESCRIPTION =
  'The models this workspace can use, the model Auto runs on, and the keys that open each provider.'
export const UPDATE_LIST = 'Update list'
export const UPDATING_LIST = 'Updating…'
export const LIST_NEVER_UPDATED = 'The list has not been updated on this install yet.'
export const SUMMARY_FAILED = 'How many models this workspace can use could not be read.'

function plural(count: number, noun: string): string {
  return `${count} ${count === 1 ? noun : `${noun}s`}`
}

export function usableSummary(models: number, providers: number): string {
  return `${plural(models, 'model')} from ${plural(providers, 'provider')} this workspace can use`
}

export function listUpdatedAt(when: string): string {
  return `List last updated ${when}`
}

export function listUpdated(count: number): string {
  return count === 1 ? 'The list was updated.' : `The lists of ${count} providers were updated.`
}

export function listNotUpdated(failures: readonly string[]): string {
  return `Some lists could not be updated. ${failures.join(' ')}`
}

export function updateListFor(label: string): string {
  return `Update the list for ${label}`
}

// The default model
export const DEFAULT_TITLE = 'Default model'
export const DEFAULT_DESCRIPTION =
  'The model Auto runs on in this workspace. A new agent starts on it too. It is the same setting as the model in Auto’s settings.'
export const DEFAULT_LABEL = 'Default model'
export const RESET_TO_INSTALL = 'Reset to this install’s default'
export const DEFAULT_SAVED = 'Default model saved'
export const DEFAULT_RESET = 'Default model reset to this install’s default'
export const DEFAULT_FAILED = 'The default model could not be read.'
export const LOADING_DEFAULT = 'Loading the default model…'
export const MANAGERS_ONLY = 'Only an owner or admin can change it.'

// Providers
export const PROVIDERS_TITLE = 'Providers'
export const PROVIDERS_DESCRIPTION =
  'One block for each provider: its key, who pays, and how many of its models this workspace can use. Use my key decides whether calls go out on your key.'
export const KEYS_KEPT_BY_INSTALL =
  'This install keeps the model keys to itself: its administrator sets them, and a workspace adds none.'
export const ADD_KEY = 'Add key'
export const REPLACE = 'Replace'
export const ASK_FOR_A_KEY = 'Ask an owner or admin to add a key.'
export const KEY_STATE_WORDS: Readonly<Record<string, string>> = {
  works: 'Key works',
  refused: 'Key refused by the provider',
  not_checked: 'Key not checked yet',
}

export function addKeyFor(label: string): string {
  return `Add a key for ${label}`
}

export function replaceKeyFor(label: string): string {
  return `Replace the key for ${label}`
}

// Replace
export const REPLACE_DESCRIPTION =
  'The new key is checked first. The old key is deleted only once the new one works; if it does not, the old key stays.'
export const REPLACE_SUBMIT = 'Replace key'
export const KEY_REPLACED = 'Key replaced'

export function newKeyRefused(message: string): string {
  return `The new key did not work, so the old key stays: ${message}`
}

export function oldKeyNotRemoved(message: string): string {
  return `The new key works and is saved, but the old key could not be deleted: ${message}`
}

export function failedKeyNotRemoved(message: string): string {
  return `The new key did not work and the old key stays, but the new key could not be deleted: ${message}`
}

export const NEW_KEY_NOT_CHECKED = 'The new key could not be checked.'

// The region the install's Bedrock calls go to
export function bedrockRegion(region: string): string {
  return `Region: ${region}`
}

// Address of a key (Azure's endpoint, your own model server's address)
export function keyAddress(label: string, address: string): string {
  return `${label}: ${address}`
}

// All models
export const ALL_MODELS_TITLE = 'All models'
export const ALL_MODELS_DESCRIPTION = 'Every model this workspace can see, the same rows as the model popup, to read and search.'
export const LINKED_MODEL_MISSING = 'The model that link names is not in this install’s list.'
